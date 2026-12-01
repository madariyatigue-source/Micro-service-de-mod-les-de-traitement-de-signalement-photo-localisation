"""Tests du listener Dev2 : MongoDB réel et horloge déterministe."""
from datetime import datetime, timedelta, timezone
from threading import Event
from unittest.mock import Mock

import pytest

from app.workers.listeners import validation_metier_listener as mod
from app.repositories import signalements as repo
from app.config import get_settings
from tests.conftest import sig_doc

NOW = datetime(2026, 11, 30, 12, tzinfo=timezone.utc)


def add(db, sid, user=None, date=NOW, status='pre_valide'):
    s = get_settings()
    doc = sig_doc(sid=sid, user=user or sid, created=date)
    if status is None:
        doc.pop('statut_pipeline', None)
    else:
        doc['statut_pipeline'] = status
    db[s.COL_SIGNALEMENTS].insert_one(doc)
    if status == 'pre_valide':
        db[s.COL_DECISIONS].insert_one({'signalement_id': sid, 'statut': 'pre_valide', 'waste_score': .91, 'model_version': 'test-dev1'})


@pytest.fixture
def listener(mdb, monkeypatch):
    obj = mod.ValidationMetierListener()
    monkeypatch.setattr(obj, '_maintenant', lambda: NOW)
    return obj


def state(db, sid):
    return db[get_settings().COL_SIGNALEMENTS].find_one({'_id': sid})


def test_file_vide(listener):
    assert listener.poll_once() == 0


@pytest.mark.parametrize('limit', [0, -1, True, 1.5, '2'])
def test_limite_invalide(listener, limit):
    with pytest.raises(ValueError):
        listener.poll_once(limit)


@pytest.mark.parametrize('status', ['nouveau', 'en_cours_dev1', 'en_cours_dev2', None])
def test_fifo_bloque_par_ancien(mdb, listener, status):
    add(mdb, 'a', date=NOW-timedelta(minutes=1), status=status)
    add(mdb, 'b')
    assert listener.poll_once() == 0
    assert state(mdb, 'b')['statut_pipeline'] == 'pre_valide'
    assert 'dev2_attempts' not in state(mdb, 'b')


def test_fifo_limite_et_departage(mdb, listener):
    add(mdb, 'b')
    add(mdb, 'a')
    add(mdb, 'c', date=NOW-timedelta(minutes=1))
    assert listener.poll_once(limit=1) == 1
    assert state(mdb, 'c')['statut_pipeline'] == 'en_attente'
    assert state(mdb, 'a')['statut_pipeline'] == 'pre_valide'
    assert listener.poll_once(limit=1) == 1
    assert state(mdb, 'a')['statut_pipeline'] == 'valide'
    assert state(mdb, 'b')['statut_pipeline'] == 'pre_valide'
    assert listener.poll_once() == 1
    assert state(mdb, 'b')['statut_pipeline'] == 'valide'
    assert listener.poll_once() == 0


def test_compte_arrivees_pas_decisions(mdb, listener):
    add(mdb, 'a')
    add(mdb, 'b')
    assert listener.poll_once(limit=2) == 2
    assert mdb[get_settings().COL_OUTBOX].count_documents({}) == 2


def test_ignore_futur_et_termines(mdb, listener):
    for i, status in enumerate(['valide', 'rejete', 'en_attente', 'erreur_dev2', 'erreur']):
        add(mdb, f'old{i}', date=NOW-timedelta(hours=1), status=status)
    add(mdb, 'future', date=NOW+timedelta(seconds=1))
    assert listener.poll_once() == 0
    add(mdb, 'ready')
    assert listener.poll_once() == 1
    assert state(mdb, 'future')['statut_pipeline'] == 'pre_valide'


def test_reprise_reservation_expiree(mdb, listener):
    add(mdb, 'a', date=NOW-timedelta(hours=1))
    reserved = repo.reserver_signalement(NOW-timedelta(minutes=11))
    assert reserved['_id'] == 'a'
    assert listener.poll_once() == 1
    doc = state(mdb, 'a')
    assert doc['statut_pipeline'] == 'en_attente'
    assert doc['dev2_attempts'] == 2
    assert 'dev2_claim_id' not in doc


def test_reservation_recente_bloque_fifo(mdb, listener):
    add(mdb, 'a', date=NOW-timedelta(hours=1))
    repo.reserver_signalement(NOW-timedelta(minutes=1))
    add(mdb, 'b')
    assert listener.poll_once() == 0
    assert state(mdb, 'a')['statut_pipeline'] == 'en_cours_dev2'
    assert state(mdb, 'b')['statut_pipeline'] == 'pre_valide'


def test_erreur_arrete_lot(mdb, listener, monkeypatch):
    add(mdb, 'a')
    add(mdb, 'b')
    original = mod.traiter_prochain_signalement
    fake = Mock(side_effect=RuntimeError('panne injectee'))
    monkeypatch.setattr(mod, 'traiter_prochain_signalement', fake)
    assert listener.poll_once(limit=5) == 0
    fake.assert_called_once_with(maintenant=NOW)
    assert state(mdb, 'b')['statut_pipeline'] == 'pre_valide'
    monkeypatch.setattr(mod, 'traiter_prochain_signalement', original)
    assert listener.poll_once(limit=5) == 2


def test_aucune_reservation_arrete_lot(mdb, listener, monkeypatch):
    add(mdb, 'a')
    fake = Mock(return_value=None)
    monkeypatch.setattr(mod, 'traiter_prochain_signalement', fake)
    assert listener.poll_once(limit=5) == 0
    fake.assert_called_once()


@pytest.mark.parametrize('error', [False, True])
def test_boucle_attend_et_arrete(listener, monkeypatch, error):
    stop = Event()
    poll = Mock(side_effect=RuntimeError('panne')) if error else Mock(return_value=0)
    monkeypatch.setattr(listener, 'poll_once', poll)
    wait = Mock(side_effect=lambda interval: stop.set())
    monkeypatch.setattr(stop, 'wait', wait)
    listener.run_forever(stop)
    poll.assert_called_once_with()
    wait.assert_called_once_with(listener.settings.DEV2_POLL_SECONDS)


def test_boucle_arret_preexistant(listener, monkeypatch):
    stop = Event()
    stop.set()
    poll = Mock()
    monkeypatch.setattr(listener, 'poll_once', poll)
    listener.run_forever(stop)
    poll.assert_not_called()
