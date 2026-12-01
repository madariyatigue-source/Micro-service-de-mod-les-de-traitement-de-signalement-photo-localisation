"""Expiration Dev2 : MongoDB réel, dates fixes et pannes injectées."""
from datetime import datetime, timedelta, timezone
from threading import Event
from unittest.mock import Mock

import pytest

from app.workers import expiration_worker as mod
from app.workers.listeners.validation_metier_listener import ValidationMetierListener
from tests.test_orchestrateur import add, collections, process
from tests.test_validation_metier_listener import add as add_pipeline

START = datetime(2026, 11, 29, 12, tzinfo=timezone.utc)
DEADLINE = START + timedelta(hours=24)


@pytest.fixture
def worker(mdb, monkeypatch):
    obj = mod.ExpirationWorker()
    monkeypatch.setattr(obj, '_maintenant', lambda: DEADLINE)
    return obj


def waiting(db, sid='s1', user='u1', date=START, **extra):
    add(db, sid, user, date, **extra)
    decision, = process(date)
    return decision.zone_id


def snapshot(db):
    return [list(c.find({}).sort('_id', 1)) for c in collections(db)]


def assert_expired(db, sid, zone_id):
    sigs, decisions, zones, outbox = collections(db)
    signal = sigs.find_one({'_id': sid})
    decision = decisions.find_one({'signalement_id': sid})
    zone = zones.find_one({'_id': zone_id})
    assert signal['statut_pipeline'] == 'rejete'
    assert signal['statut'] == 'REJETE'
    assert signal['green_token_attribue'] is False
    assert decision['statut'] == 'pre_valide'
    assert decision['waste_score'] == .91
    assert decision['model_version'] == 'test-dev1'
    assert decision['statut_metier'] == 'non_valide'
    assert decision['raison_metier'].lower() == 'seul_depuis_24h'
    assert decision['tokens'] == 0
    assert zone['statut'] == 'faible_confiance'
    assert zone['nb_valides'] == 0
    assert outbox.find_one({'_id': f'green_tokens:{sid}'}) is None


def test_file_vide(worker):
    assert worker.poll_once() == 0


@pytest.mark.parametrize('seconds,expected', [(-1, 0), (0, 1), (1, 1)])
def test_frontiere(mdb, worker, seconds, expected):
    zid = waiting(mdb)
    before = snapshot(mdb)
    assert worker.poll_once(DEADLINE + timedelta(seconds=seconds)) == expected
    if expected:
        assert_expired(mdb, 's1', zid)
        after = snapshot(mdb)
        assert worker.poll_once(DEADLINE + timedelta(hours=2)) == 0
        assert snapshot(mdb) == after
    else:
        assert snapshot(mdb) == before


@pytest.mark.parametrize('status', ['nouveau', 'en_cours_dev1', 'pre_valide', 'en_cours_dev2', None])
def test_arrivee_anterieure_bloque(mdb, worker, status):
    waiting(mdb)
    add_pipeline(mdb, 's2', date=DEADLINE-timedelta(seconds=1), status=status)
    before = snapshot(mdb)
    assert worker.poll_once() == 0
    assert snapshot(mdb) == before


@pytest.mark.parametrize('seconds', [0, 1])
def test_arrivee_a_echeance_ou_apres(mdb, worker, seconds):
    zid = waiting(mdb)
    add_pipeline(mdb, 's2', date=DEADLINE+timedelta(seconds=seconds), status='nouveau')
    assert worker.poll_once(DEADLINE+timedelta(seconds=2)) == 1
    assert_expired(mdb, 's1', zid)
    assert collections(mdb)[0].find_one({'_id': 's2'})['statut_pipeline'] == 'nouveau'


def test_arrivees_terminees_ne_bloquent_pas(mdb, worker):
    zid = waiting(mdb)
    for i, status in enumerate(['valide', 'rejete', 'en_attente', 'erreur', 'erreur_dev2']):
        add_pipeline(mdb, f'old{i}', date=START, status=status)
    assert worker.poll_once() == 1
    assert_expired(mdb, 's1', zid)


def test_confirmation_retardee(mdb, worker, monkeypatch):
    zid = waiting(mdb)
    add(mdb, 's2', 'u2', DEADLINE-timedelta(minutes=1))
    assert worker.poll_once() == 0
    listener = ValidationMetierListener()
    monkeypatch.setattr(listener, "_maintenant", lambda: DEADLINE)
    assert listener.poll_once() == 1
    assert worker.poll_once() == 0
    _, decisions, zones, outbox = collections(mdb)
    assert zones.find_one({'_id': zid})['statut'] == 'confirmee'
    assert decisions.count_documents({'statut_metier': 'valide'}) == 2
    assert outbox.count_documents({}) == 2


def test_rechargement_zone_absente(mdb, worker):
    assert worker._expirer_zone('absente', DEADLINE) == []


def test_rechargement_zone_non_expiree(mdb, worker):
    zid = waiting(mdb)
    assert worker._expirer_zone(zid, DEADLINE-timedelta(seconds=1)) == []


def test_rollback_et_reprise(mdb, worker, monkeypatch):
    zid = waiting(mdb)
    before = snapshot(mdb)
    original = mod.persister_resultats
    def panne(*args, **kwargs):
        original(*args, **kwargs)
        raise RuntimeError('panne apres persistance')
    with monkeypatch.context() as patch:
        patch.setattr(mod, 'persister_resultats', panne)
        assert worker.poll_once() == 0
    assert snapshot(mdb) == before
    assert worker.poll_once() == 1
    assert_expired(mdb, 's1', zid)


def test_zone_incoherente_ne_bloque_pas_autres(mdb, worker):
    bad = waiting(mdb, 's1', 'u1')
    good = waiting(mdb, 's2', 'u2', START+timedelta(seconds=1), latitude=3.858)
    sigs, _, zones, _ = collections(mdb)
    sigs.delete_one({'_id': 's1'})
    assert worker.poll_once(DEADLINE+timedelta(seconds=1)) == 1
    assert zones.find_one({'_id': bad})['statut'] == 'en_attente'
    assert_expired(mdb, 's2', good)


def test_arret_avant_cycle(mdb, worker):
    waiting(mdb)
    before = snapshot(mdb)
    stop = Event()
    stop.set()
    assert worker.poll_once(stop=stop) == 0
    assert snapshot(mdb) == before


@pytest.mark.parametrize('error', [False, True])
def test_boucle_reprise_et_arret(worker, monkeypatch, error):
    stop = Event()
    poll = Mock(side_effect=[RuntimeError('panne'), 0] if error else [0, 0])
    monkeypatch.setattr(worker, 'poll_once', poll)
    waits = []
    def wait(interval):
        waits.append(interval)
        if len(waits) == 2:
            stop.set()
    monkeypatch.setattr(stop, 'wait', wait)
    worker.run_forever(stop)
    assert poll.call_count == 2
    assert waits == [worker.settings.DEV2_EXPIRATION_INTERVAL_SECONDS]*2
