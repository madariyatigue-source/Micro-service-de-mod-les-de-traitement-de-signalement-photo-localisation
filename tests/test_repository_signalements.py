"""Tests d'intégration du repository Dev2 sur MongoDB local."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from threading import Barrier

import pytest
from bson import ObjectId

from app.config import get_settings
from app.models.decision import Decision
from app.models.signalement_metier import StatutSignalement as S
from app.models.zone import StatutZone as Z
from app.repositories import signalements as repo
from tests.conftest import sig_doc

NOW = datetime(2026, 11, 30, 12)


def add(db, sid='s1', date=NOW, pipeline='pre_valide', **extra):
    doc = sig_doc(sid=sid, created=date)
    doc.update(statut_pipeline=pipeline, **extra)
    db[get_settings().COL_SIGNALEMENTS].insert_one(doc)
    db[get_settings().COL_DECISIONS].insert_one({'signalement_id': str(sid), 'statut': 'pre_valide', 'waste_score': .9})
    return doc


def read(db, sid='s1'):
    return db[get_settings().COL_SIGNALEMENTS].find_one({'_id': sid})


def decision(sid='s1', statut=S.VALIDE):
    return Decision(str(sid), statut, 'doublon_utilisateur' if statut == S.NON_VALIDE else None,
                    10 if statut == S.VALIDE else 0, 'z1', Z.CONFIRMEE if statut == S.VALIDE else Z.EN_ATTENTE)


def test_reservation_vide(mdb):
    assert repo.reserver_signalement(NOW) is None


def test_reservation_fifo_et_eligibilite(mdb):
    add(mdb, 'b', NOW-timedelta(seconds=1))
    add(mdb, 'a', NOW-timedelta(seconds=1))
    add(mdb, 'future', NOW+timedelta(seconds=1))
    add(mdb, 'nouveau', NOW-timedelta(days=1), 'nouveau')
    add(mdb, 'rejete', NOW-timedelta(days=1), 'rejete')
    a = repo.reserver_signalement(NOW)
    b = repo.reserver_signalement(NOW)
    assert [a['_id'], b['_id']] == ['a', 'b']
    assert a['dev2_attempts'] == 1
    assert a['dev2_claimed_at'] == NOW
    assert a['statut_pipeline'] == 'en_cours_dev2'
    assert a['dev2_claim_id'] != b['dev2_claim_id']
    assert repo.reserver_signalement(NOW) is None


def test_reservation_concurrente(mdb):
    add(mdb)
    barrier = Barrier(2)
    def claim():
        barrier.wait(timeout=10)
        return repo.reserver_signalement(NOW)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(claim) for _ in range(2)]
        results = [f.result(timeout=20) for f in futures]
    assert sum(r is not None for r in results) == 1
    assert read(mdb)['dev2_attempts'] == 1


@pytest.mark.parametrize('sid', ['s1', ObjectId('507f1f77bcf86cd799439011')])
def test_chargement_reserve(mdb, sid):
    add(mdb, sid)
    claim = repo.reserver_signalement(NOW)
    sig = repo.recuperer_signalement_reserve(str(sid), claim['dev2_claim_id'])
    assert sig.id == str(sid)
    assert sig.statut == S.EN_ATTENTE
    assert sig.tokens == 0
    assert sig.zone_id is None
    with pytest.raises(repo.ReservationPerdue):
        repo.recuperer_signalement_reserve(str(sid), 'wrong')


@pytest.mark.parametrize('missing', [True, False])
def test_prevalidation_obligatoire(mdb, missing):
    add(mdb)
    claim = repo.reserver_signalement(NOW)
    col = mdb[get_settings().COL_DECISIONS]
    if missing:
        col.delete_one({'signalement_id': 's1'})
    else:
        col.update_one({'signalement_id': 's1'}, {'$set': {'statut': 'rejete'}})
    with pytest.raises(ValueError):
        repo.recuperer_signalement_reserve('s1', claim['dev2_claim_id'])


def test_identifiant_ambigu(mdb):
    oid = ObjectId('507f1f77bcf86cd799439011')
    add(mdb, oid)
    mdb[get_settings().COL_SIGNALEMENTS].insert_one(sig_doc(sid=str(oid)))
    claim = repo.reserver_signalement(NOW)
    with pytest.raises(ValueError, match='ambigu'):
        repo.recuperer_signalement_reserve(str(oid), claim['dev2_claim_id'])


def test_attente_tri_et_filtre(mdb):
    for sid, date, zone in [('b', NOW, 'z1'), ('a', NOW, 'z1'), ('c', NOW-timedelta(seconds=1), 'z1'), ('d', NOW, 'z2')]:
        add(mdb, sid, date, 'en_attente')
        mdb[get_settings().COL_DECISIONS].update_one({'signalement_id': sid}, {'$set': {'zone_id': zone, 'statut_metier': 'en_attente'}})
    assert [s.id for s in repo.recuperer_en_attente('z1')] == ['c', 'a', 'b']
    assert repo.recuperer_en_attente('absente') == []


@pytest.mark.parametrize('statut,pipeline,mobile', [(S.EN_ATTENTE,'en_attente','EN_TRAITEMENT'),(S.VALIDE,'valide','EN_TRAITEMENT'),(S.NON_VALIDE,'rejete','REJETE')])
def test_appliquer_decision(mdb, statut, pipeline, mobile):
    add(mdb)
    claim = repo.reserver_signalement(NOW)
    with mdb.client.start_session() as session:
        with session.start_transaction():
            repo.appliquer_decision(decision(statut=statut), NOW, claim['dev2_claim_id'], session=session)
    doc = read(mdb)
    assert doc['statut_pipeline'] == pipeline
    assert doc['statut'] == mobile
    assert doc['green_token_attribue'] is False
    assert doc['dev2_processed_at'] == NOW
    assert 'dev2_claim_id' not in doc and 'dev2_claimed_at' not in doc
    if statut == S.NON_VALIDE:
        assert doc['raison_rejet'] == 'DOUBLON_UTILISATEUR'


def test_transaction_obligatoire(mdb):
    with mdb.client.start_session() as session:
        with pytest.raises(RuntimeError, match='Transaction'):
            repo.appliquer_decision(decision(), NOW, session=session)


def test_rollback(mdb):
    add(mdb)
    claim = repo.reserver_signalement(NOW)
    with mdb.client.start_session() as session:
        session.start_transaction()
        repo.appliquer_decision(decision(), NOW, claim['dev2_claim_id'], session=session)
        session.abort_transaction()
    assert read(mdb) == claim


def test_ancienne_reservation_refusee(mdb):
    add(mdb)
    old = repo.reserver_signalement(NOW)['dev2_claim_id']
    assert repo.liberer_reservation('s1', old, 'panne')
    new = repo.reserver_signalement(NOW)['dev2_claim_id']
    assert old != new
    assert not repo.liberer_reservation('s1', old, 'ancienne panne')
    with mdb.client.start_session() as session:
        with pytest.raises(repo.ReservationPerdue):
            with session.start_transaction():
                repo.appliquer_decision(decision(), NOW, old, session=session)
    assert read(mdb)['dev2_claim_id'] == new
    assert read(mdb)['dev2_attempts'] == 2


def test_abandon_apres_max_attempts(mdb):
    add(mdb, dev2_attempts=get_settings().MAX_ATTEMPTS-1)
    claim = repo.reserver_signalement(NOW)
    assert repo.liberer_reservation('s1', claim['dev2_claim_id'], 'x'*600)
    doc = read(mdb)
    assert doc['statut_pipeline'] == 'erreur_dev2'
    assert len(doc['dev2_derniere_erreur']) == 500
    assert 'dev2_claim_id' not in doc
    assert repo.reserver_signalement(NOW) is None


def test_expiration_reservations(mdb):
    limite = NOW-timedelta(minutes=get_settings().CLAIM_TIMEOUT_MINUTES)
    for sid, date in [('expired', limite), ('fresh', limite+timedelta(seconds=1))]:
        add(mdb, sid, limite, 'en_cours_dev2', dev2_claim_id=sid, dev2_claimed_at=date, dev2_attempts=1)
    assert repo.liberer_reservations_expirees(NOW) == 1
    assert read(mdb,'expired')['statut_pipeline'] == ('erreur_dev2' if get_settings().MAX_ATTEMPTS <= 1 else 'pre_valide')
    assert read(mdb,'expired')['dev2_derniere_erreur'] == 'RESERVATION_DEV2_EXPIREE'
    assert read(mdb,'fresh')['dev2_claim_id'] == 'fresh'
    assert repo.liberer_reservations_expirees(NOW) == 0


def test_confirmation_signalement_en_attente(mdb):
    add(mdb, pipeline='en_attente')
    with mdb.client.start_session() as session:
        with session.start_transaction():
            repo.appliquer_decision(decision(), NOW, session=session)
    assert read(mdb)['statut_pipeline'] == 'valide'
    assert read(mdb)['statut'] == 'EN_TRAITEMENT'
