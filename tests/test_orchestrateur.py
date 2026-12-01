"""Intégration Dev2 : transactions réelles, sans services HTTP externes."""
from datetime import datetime, timedelta

import pytest
from pymongo.errors import OperationFailure

from app.config import get_settings
from app.models.decision import Decision
from app.models.signalement_metier import StatutSignalement as S
from app.models.zone import StatutZone as Z
from app.repositories import signalements as repo
from app.services import orchestrateur as orch
from tests.conftest import sig_doc

NOW = datetime(2026, 11, 30, 12)


def collections(db):
    s = get_settings()
    return tuple(db[name] for name in (s.COL_SIGNALEMENTS, s.COL_DECISIONS, s.COL_ZONES, s.COL_OUTBOX))


def add(db, sid='s1', user='u1', date=NOW, **extra):
    sigs, decisions, _, _ = collections(db)
    doc = sig_doc(sid=sid, user=user, created=date)
    doc.update(statut_pipeline='pre_valide', **extra)
    sigs.insert_one(doc)
    decisions.insert_one({'signalement_id': sid, 'statut': 'pre_valide', 'waste_score': .91, 'model_version': 'test-dev1'})


def process(now=NOW):
    return orch.traiter_prochain_signalement(now)


def test_file_vide(mdb):
    assert process() is None
    assert all(c.count_documents({}) == 0 for c in collections(mdb))


def test_premier_signalement(mdb):
    add(mdb)
    d, = process()
    sigs, decisions, zones, outbox = collections(mdb)
    assert d.statut == S.EN_ATTENTE and d.tokens == 0
    assert sigs.find_one({'_id': 's1'})['statut_pipeline'] == 'en_attente'
    assert decisions.find_one({'signalement_id': 's1'})['statut_metier'] == 'en_attente'
    z = zones.find_one({'_id': d.zone_id})
    assert z['statut'] == 'en_attente' and z['nb_valides'] == 0
    assert z['utilisateurs_distincts'] == ['u1']
    assert outbox.count_documents({}) == 0
    assert process() is None


def test_confirmation_et_outbox(mdb):
    add(mdb)
    first, = process()
    add(mdb, 's2', 'u2', NOW+timedelta(hours=1))
    ds = process(NOW+timedelta(hours=1))
    assert [(d.signalement_id, d.statut, d.tokens) for d in ds] == [('s1', S.VALIDE, 10), ('s2', S.VALIDE, 2)]
    sigs, decisions, zones, outbox = collections(mdb)
    assert zones.count_documents({}) == 1
    z = zones.find_one({'_id': first.zone_id})
    assert z['statut'] == 'confirmee' and z['nb_valides'] == 2
    for sid, user, tokens in [('s1','u1',10), ('s2','u2',2)]:
        d = decisions.find_one({'signalement_id': sid})
        assert d['statut'] == 'pre_valide' and d['waste_score'] == .91
        assert d['model_version'] == 'test-dev1' and d['tokens'] == tokens
        assert d['zone_id'] == first.zone_id and d['statut_metier'] == 'valide'
        s = sigs.find_one({'_id': sid})
        assert s['statut_pipeline'] == 'valide' and s['statut'] == 'EN_TRAITEMENT'
        assert s['green_token_attribue'] is False and 'dev2_claim_id' not in s
        e = outbox.find_one({'_id': f'green_tokens:{sid}'})
        assert e['utilisateur_id'] == user and e['payload'] == {'statut':'VALIDE','tokens':tokens}
        assert e['statut'] == 'en_attente'
    assert process(NOW+timedelta(hours=1)) is None
    assert outbox.count_documents({}) == 2


def test_doublon_utilisateur(mdb):
    add(mdb)
    first, = process()
    add(mdb, 's2', 'u1', NOW+timedelta(minutes=1))
    d, = process(NOW+timedelta(minutes=1))
    assert d.statut == S.NON_VALIDE and d.raison_rejet == 'doublon_utilisateur'
    sigs, _, zones, outbox = collections(mdb)
    assert sigs.find_one({'_id':'s1'})['statut_pipeline'] == 'en_attente'
    assert sigs.find_one({'_id':'s2'})['statut'] == 'REJETE'
    assert zones.find_one({'_id':first.zone_id})['utilisateurs_distincts'] == ['u1']
    assert outbox.count_documents({}) == 0


def test_saturation(mdb):
    for i in range(1,7):
        date = NOW+timedelta(minutes=i)
        add(mdb, f's{i}', f'u{i}', date)
        process(date)
    sigs, decisions, zones, outbox = collections(mdb)
    z = zones.find_one({})
    assert zones.count_documents({}) == 1
    assert z['statut'] == 'deja_signalee' and z['nb_valides'] == 5
    assert [decisions.find_one({'signalement_id':f's{i}'})['tokens'] for i in range(1,7)] == [10,2,2,2,2,0]
    assert sigs.find_one({'_id':'s6'})['statut_pipeline'] == 'rejete'
    assert outbox.count_documents({}) == 5
    assert outbox.find_one({'_id':'green_tokens:s6'}) is None


def test_zones_distinctes(mdb):
    add(mdb)
    a, = process()
    add(mdb, 's2', 'u2', latitude=3.858)
    b, = process()
    assert a.zone_id != b.zone_id
    assert a.statut == b.statut == S.EN_ATTENTE
    assert collections(mdb)[2].count_documents({}) == 2


@pytest.mark.parametrize('hours', [23,24,25])
def test_frontiere_24h(mdb, hours):
    add(mdb)
    first, = process()
    date = NOW+timedelta(hours=hours)
    add(mdb, 's2','u2',date)
    ds = {d.signalement_id:d for d in process(date)}
    sigs, _, zones, outbox = collections(mdb)
    z = zones.find_one({'_id':first.zone_id})
    assert zones.count_documents({}) == 1
    if hours < 24:
        assert all(d.statut == S.VALIDE for d in ds.values())
        assert outbox.count_documents({}) == 2
    else:
        assert ds['s1'].statut == S.NON_VALIDE
        assert ds['s1'].raison_rejet == 'seul_depuis_24h'
        assert ds['s2'].statut == S.EN_ATTENTE
        assert z['date_creation'] == date and z['utilisateurs_distincts'] == ['u2']
        assert sigs.find_one({'_id':'s1'})['statut_pipeline'] == 'rejete'
        assert outbox.count_documents({}) == 0


@pytest.mark.parametrize('extra,raison', [({'latitude':91},'coordonnees_invalides'), ({'utilisateur_id':' '},'UTILISATEUR_ABSENT')])
def test_donnee_invalide(mdb, extra, raison):
    add(mdb, **extra)
    d, = process()
    assert d.statut == S.NON_VALIDE and d.raison_rejet == raison
    assert d.zone_id is None and d.tokens == 0
    sigs, _, zones, outbox = collections(mdb)
    assert sigs.find_one({'_id':'s1'})['statut_pipeline'] == 'rejete'
    assert zones.count_documents({}) == outbox.count_documents({}) == 0


def test_rollback_confirmation_et_reprise(mdb, monkeypatch):
    add(mdb)
    process()
    add(mdb,'s2','u2')
    sigs, decisions, zones, outbox = collections(mdb)
    before = [list(c.find({}).sort('_id',1)) for c in (decisions,zones,outbox)]
    old = sigs.find_one({'_id':'s1'})
    original = orch.repo_outbox.enregistrer_evenement_green_tokens
    def panne(*args, **kwargs):
        original(*args, **kwargs)
        raise RuntimeError('panne injectee apres ecriture outbox')
    with monkeypatch.context() as patch:
        patch.setattr(orch.repo_outbox,'enregistrer_evenement_green_tokens',panne)
        with pytest.raises(RuntimeError,match='panne injectee'):
            process()
    assert [list(c.find({}).sort('_id',1)) for c in (decisions,zones,outbox)] == before
    assert sigs.find_one({'_id':'s1'}) == old
    s2 = sigs.find_one({'_id':'s2'})
    assert s2['statut_pipeline'] == 'pre_valide' and s2['dev2_derniere_erreur'] == 'RuntimeError'
    assert 'dev2_claim_id' not in s2
    assert len(process()) == 2
    assert outbox.count_documents({}) == 2


def test_ancienne_reservation(mdb):
    add(mdb)
    old = repo.reserver_signalement(NOW)['dev2_claim_id']
    assert repo.liberer_reservation('s1',old,'panne')
    new = repo.reserver_signalement(NOW)['dev2_claim_id']
    with pytest.raises(repo.ReservationPerdue):
        orch.traiter_signalement_reserve('s1',old,NOW)
    sigs, _, zones, outbox = collections(mdb)
    assert sigs.find_one({'_id':'s1'})['dev2_claim_id'] == new
    assert zones.count_documents({}) == outbox.count_documents({}) == 0


def test_commit_incertain_conserve_reservation(mdb, monkeypatch):
    add(mdb)
    def uncertain(*args, **kwargs):
        raise OperationFailure('commit inconnu', details={'errorLabels':['UnknownTransactionCommitResult']})
    monkeypatch.setattr(orch,'traiter_signalement_reserve',uncertain)
    with pytest.raises(OperationFailure):
        process()
    s = collections(mdb)[0].find_one({'_id':'s1'})
    assert s['statut_pipeline'] == 'en_cours_dev2' and s['dev2_claim_id']


def test_transaction_obligatoire(mdb):
    with mdb.client.start_session() as session:
        with pytest.raises(RuntimeError,match='Transaction'):
            orch.persister_resultats([],{},NOW,session=session)


def test_decisions_dupliquees(mdb):
    d = Decision('s1', S.EN_ATTENTE, None, 0, 'z1', Z.EN_ATTENTE)
    with mdb.client.start_session() as session:
        with pytest.raises(ValueError,match='Plusieurs décisions'):
            with session.start_transaction():
                orch.persister_resultats([d,d],{},NOW,session=session)
    assert all(c.count_documents({}) == 0 for c in collections(mdb))
