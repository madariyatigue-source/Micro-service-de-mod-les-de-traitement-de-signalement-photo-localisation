"""Tests du Transactional Outbox Dev2, sans appel HTTP externe."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timedelta
from threading import Barrier

import pytest

from app.config import get_settings
from app.models.decision import Decision
from app.models.signalement_metier import StatutSignalement as S
from app.models.zone import StatutZone as Z
from app.repositories import outbox as repo

NOW = datetime(2026, 11, 30, 12)


@pytest.fixture(autouse=True)
def outbox_settings(env, monkeypatch):
    for key, value in {
        'OUTBOX_MAX_ATTEMPTS': '3',
        'OUTBOX_CLAIM_TIMEOUT_MINUTES': '5',
        'OUTBOX_RETRY_BASE_SECONDS': '30',
        'OUTBOX_RETRY_MAX_SECONDS': '120',
    }.items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def decision(sid='s1', tokens=10):
    return Decision(sid, S.VALIDE, None, tokens, 'z1', Z.CONFIRMEE)


def col(db):
    return db[get_settings().COL_OUTBOX]


def add(db, sid='s1', tokens=10, user='u1', now=NOW):
    with db.client.start_session() as session:
        with session.start_transaction():
            db[get_settings().COL_SIGNALEMENTS].update_one(
                {'_id': sid},
                {'$setOnInsert': {
                    'utilisateur_id': user,
                    'statut_pipeline': 'valide',
                    'statut': 'EN_TRAITEMENT',
                    'green_token_attribue': False,
                }},
                upsert=True,
                session=session,
            )
            return repo.enregistrer_evenement_green_tokens(
                decision(sid, tokens), user, now, session=session)


@pytest.mark.parametrize('attempt,seconds', [(1,30),(2,60),(3,120),(4,120),(100,120)])
def test_retry_delai(attempt, seconds):
    assert repo.calculer_delai_retry(attempt) == timedelta(seconds=seconds)


@pytest.mark.parametrize('attempt', [0,-1,True,1.5,'2'])
def test_retry_invalide(attempt):
    with pytest.raises(ValueError):
        repo.calculer_delai_retry(attempt)


@pytest.mark.parametrize('base,maximum', [(0,120),(30,20)])
def test_retry_configuration_invalide(monkeypatch, base, maximum):
    monkeypatch.setenv('OUTBOX_RETRY_BASE_SECONDS', str(base))
    monkeypatch.setenv('OUTBOX_RETRY_MAX_SECONDS', str(maximum))
    get_settings.cache_clear()
    with pytest.raises(ValueError):
        repo.calculer_delai_retry(1)


@pytest.mark.parametrize('tokens', [0,2,10])
def test_creation(mdb, tokens):
    eid = add(mdb, tokens=tokens)
    assert eid == 'green_tokens:s1'
    doc = repo.recuperer_evenement(eid)
    assert doc['type'] == repo.TYPE_GREEN_TOKENS
    assert doc['signalement_id'] == 's1' and doc['utilisateur_id'] == 'u1'
    assert doc['payload'] == {'statut':'VALIDE','tokens':tokens}
    assert doc['statut'] == repo.EN_ATTENTE and doc['tentatives'] == 0
    assert doc['created_at'] == doc['updated_at'] == doc['prochaine_tentative'] == NOW
    assert all(doc[k] is None for k in ('claim_id','claimed_at','sent_at','derniere_erreur'))


@pytest.mark.parametrize('changes,user', [({'statut':S.EN_ATTENTE},'u1'),({'statut':S.NON_VALIDE},'u1'),({'signalement_id':' '},'u1'),({},' '),({'tokens':-1},'u1'),({'tokens':True},'u1'),({'tokens':1.5},'u1'),({'tokens':'10'},'u1')])
def test_creation_invalide(mdb, changes, user):
    with pytest.raises(ValueError):
        with mdb.client.start_session() as session:
            with session.start_transaction():
                repo.enregistrer_evenement_green_tokens(replace(decision(), **changes), user, NOW, session=session)
    assert col(mdb).count_documents({}) == 0


def test_transaction_obligatoire(mdb):
    with mdb.client.start_session() as session:
        with pytest.raises(RuntimeError):
            repo.enregistrer_evenement_green_tokens(decision(), 'u1', NOW, session=session)
    assert col(mdb).count_documents({}) == 0


def test_rollback(mdb):
    with mdb.client.start_session() as session:
        session.start_transaction()
        eid = repo.enregistrer_evenement_green_tokens(decision(), 'u1', NOW, session=session)
        assert repo.recuperer_evenement(eid, session=session) is not None
        session.abort_transaction()
    assert repo.recuperer_evenement(eid) is None


def test_idempotence_apres_envoi(mdb):
    eid = add(mdb)
    claim = repo.reserver_evenement(NOW)
    repo.marquer_envoye(eid, claim['claim_id'], NOW, transaction_id='tx-test')
    before = repo.recuperer_evenement(eid)
    assert add(mdb, now=NOW+timedelta(hours=1)) == eid
    assert repo.recuperer_evenement(eid) == before
    assert col(mdb).count_documents({}) == 1


@pytest.mark.parametrize('tokens,user', [(2,'u1'),(10,'u2')])
def test_evenement_incompatible(mdb,tokens,user):
    eid = add(mdb)
    before = repo.recuperer_evenement(eid)
    with pytest.raises(repo.EvenementIncoherent):
        add(mdb,tokens=tokens,user=user)
    assert repo.recuperer_evenement(eid) == before


def test_reservation_vide(mdb):
    assert repo.reserver_evenement(NOW) is None
    assert repo.recuperer_evenement('absent') is None


def test_reservation_tri_et_eligibilite(mdb):
    add(mdb,'b'); add(mdb,'a'); add(mdb,'old',now=NOW-timedelta(seconds=1))
    add(mdb,'future',now=NOW+timedelta(seconds=1))
    eid=add(mdb,'max',now=NOW-timedelta(seconds=2))
    col(mdb).update_one({'_id':eid},{'$set':{'tentatives':3}})
    for sid in ('old','a','b'):
        doc=repo.reserver_evenement(NOW)
        assert doc['_id']=='green_tokens:'+sid
        assert doc['statut']==repo.EN_COURS and doc['tentatives']==1
        assert doc['claim_id'] and doc['claimed_at']==NOW
    assert repo.reserver_evenement(NOW) is None


def test_concurrence(mdb):
    eid=add(mdb)
    barrier=Barrier(2)
    def claim():
        barrier.wait(timeout=5)
        return repo.reserver_evenement(NOW)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(claim) for _ in range(2)]
        results=[f.result(timeout=15) for f in futures]
    assert sum(r is not None for r in results)==1
    assert repo.recuperer_evenement(eid)['tentatives']==1


def test_envoi(mdb):
    eid=add(mdb)
    c=repo.reserver_evenement(NOW)
    later=NOW+timedelta(seconds=1)
    repo.marquer_envoye(eid,c['claim_id'],later, transaction_id='tx-test')
    d=repo.recuperer_evenement(eid)
    assert d['statut']==repo.ENVOYE and d['sent_at']==later
    assert all(d[k] is None for k in ('claim_id','claimed_at','prochaine_tentative','derniere_erreur'))
    assert repo.reserver_evenement(later) is None


def test_retry_et_ancienne_reservation(mdb):
    eid=add(mdb)
    a=repo.reserver_evenement(NOW)
    assert repo.enregistrer_echec(eid,a['claim_id'],'panne',NOW)==repo.EN_ATTENTE
    d=repo.recuperer_evenement(eid)
    due=NOW+timedelta(seconds=30)
    assert d['prochaine_tentative']==due and d['derniere_erreur']=='panne'
    assert d['claim_id'] is None and d['claimed_at'] is None
    assert repo.reserver_evenement(due-timedelta(seconds=1)) is None
    b=repo.reserver_evenement(due)
    assert b['claim_id']!=a['claim_id'] and b['tentatives']==2
    with pytest.raises(repo.ReservationOutboxPerdue):
        repo.marquer_envoye(eid,a['claim_id'],due, transaction_id='tx-test')
    with pytest.raises(repo.ReservationOutboxPerdue):
        repo.enregistrer_echec(eid,a['claim_id'],'ancienne',due)
    assert repo.recuperer_evenement(eid)==b
    repo.marquer_envoye(eid,b['claim_id'],due, transaction_id='tx-test')
    assert repo.recuperer_evenement(eid)['derniere_erreur'] is None


def test_echec_permanent(mdb):
    eid=add(mdb)
    c=repo.reserver_evenement(NOW)
    assert repo.enregistrer_echec(eid,c['claim_id'],'x'*600,NOW,permanent=True)==repo.ECHEC
    d=repo.recuperer_evenement(eid)
    assert d['derniere_erreur']=='x'*500 and d['prochaine_tentative'] is None
    assert repo.reserver_evenement(NOW+timedelta(days=1)) is None


def test_epuisement_tentatives(mdb):
    eid=add(mdb)
    now=NOW
    for i in range(1,4):
        c=repo.reserver_evenement(now)
        assert c['tentatives']==i
        statut=repo.enregistrer_echec(eid,c['claim_id'],'panne',now)
        assert statut==(repo.ECHEC if i==3 else repo.EN_ATTENTE)
        if i<3:
            now+=repo.calculer_delai_retry(i)
    assert repo.recuperer_evenement(eid)['prochaine_tentative'] is None
    assert repo.reserver_evenement(now+timedelta(days=1)) is None


def test_expiration_frontiere(mdb):
    eid=add(mdb,'old')
    a=repo.reserver_evenement(NOW)
    add(mdb,'fresh',now=NOW+timedelta(seconds=1))
    b=repo.reserver_evenement(NOW+timedelta(seconds=1))
    limit=NOW+timedelta(minutes=5)
    assert repo.liberer_reservations_expirees(limit-timedelta(seconds=1))==0
    assert repo.liberer_reservations_expirees(limit)==1
    d=repo.recuperer_evenement(eid)
    assert d['statut']==repo.EN_ATTENTE and d['derniere_erreur']=='RESERVATION_OUTBOX_EXPIREE'
    assert d['prochaine_tentative']==limit+timedelta(seconds=30)
    assert repo.recuperer_evenement(b['_id'])==b
    with pytest.raises(repo.ReservationOutboxPerdue):
        repo.marquer_envoye(eid,a['claim_id'],limit, transaction_id='tx-test')


def test_expiration_derniere_tentative(mdb):
    eid=add(mdb)
    col(mdb).update_one({'_id':eid},{'$set':{'tentatives':2}})
    repo.reserver_evenement(NOW)
    assert repo.liberer_reservations_expirees(NOW+timedelta(minutes=5))==1
    assert repo.recuperer_evenement(eid)['statut']==repo.ECHEC


def test_synchronisation_signalement(mdb):
    eid = add(mdb)
    c = repo.reserver_evenement(NOW)

    repo.marquer_envoye(
        eid, c['claim_id'], NOW,
        transaction_id='tx-confirmation',
    )

    signal = mdb[get_settings().COL_SIGNALEMENTS].find_one(
        {'_id': 's1'}
    )
    event = repo.recuperer_evenement(eid)

    assert signal['statut'] == 'VALIDE'
    assert signal['statut_pipeline'] == 'valide'
    assert signal['green_token_attribue'] is True
    assert signal['auth_transaction_id'] == 'tx-confirmation'
    assert event['statut'] == repo.ENVOYE
    assert event['auth_transaction_id'] == 'tx-confirmation'


@pytest.mark.parametrize('changes', [
    {'utilisateur_id': 'autre-user'},
    {'statut_pipeline': 'rejete'},
    {'auth_transaction_id': 'tx-incompatible'},
])
def test_confirmation_incoherente(mdb, changes):
    eid = add(mdb)
    c = repo.reserver_evenement(NOW)

    signals = mdb[get_settings().COL_SIGNALEMENTS]
    signals.update_one({'_id': 's1'}, {'$set': changes})

    before = signals.find_one({'_id': 's1'})

    with pytest.raises(ValueError):
        repo.marquer_envoye(
            eid, c['claim_id'], NOW,
            transaction_id='tx-test',
        )

    assert signals.find_one({'_id': 's1'}) == before
    assert repo.recuperer_evenement(eid) == c


def test_rollback_confirmation(mdb, monkeypatch):
    eid = add(mdb)
    c = repo.reserver_evenement(NOW)

    original = repo.repo_signalements.confirmer_credit_green_tokens

    def panne(*args, **kwargs):
        original(*args, **kwargs)
        raise RuntimeError('panne pendant transaction')

    monkeypatch.setattr(
        repo.repo_signalements,
        'confirmer_credit_green_tokens',
        panne,
    )

    with pytest.raises(RuntimeError):
        repo.marquer_envoye(
            eid, c['claim_id'], NOW,
            transaction_id='tx-rollback',
        )

    signal = mdb[get_settings().COL_SIGNALEMENTS].find_one(
        {'_id': 's1'}
    )

    assert signal['statut'] == 'EN_TRAITEMENT'
    assert signal['green_token_attribue'] is False
    assert repo.recuperer_evenement(eid) == c
