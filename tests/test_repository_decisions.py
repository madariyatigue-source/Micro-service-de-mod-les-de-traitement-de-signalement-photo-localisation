"""Tests unitaires et d'intégration du repository des décisions Dev2."""
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest
from pymongo.errors import DuplicateKeyError

from app.config import get_settings
from app.models.decision import Decision, PRE_VALIDE, REJETE
from app.models.signalement_metier import StatutSignalement as S
from app.models.zone import StatutZone as Z
from app.repositories import decisions as repo

NOW = datetime(2026, 11, 30, 12)


def decision(sid='s1', statut=S.VALIDE):
    return Decision(sid, statut,
                    'doublon_utilisateur' if statut == S.NON_VALIDE else None,
                    10 if statut == S.VALIDE else 0,
                    'z1', Z.CONFIRMEE if statut == S.VALIDE else Z.EN_ATTENTE)


def col(db):
    return db[get_settings().COL_DECISIONS]


def add(db, sid='s1', **extra):
    doc = {'signalement_id': sid, 'statut': PRE_VALIDE, 'raison': None,
           'waste_score': .92, 'model_version': 'fake-1',
           'gps': {'ok': True}, 'ia_embarquee': {'score': .8},
           'etapes': [{'phase': 2, 'nom': 'image', 'ok': True}],
           'created_at': NOW - timedelta(minutes=1)}
    doc.update(extra)
    col(db).insert_one(doc)
    return doc


def save(db, d):
    with db.client.start_session() as session:
        with session.start_transaction():
            repo.sauvegarder_decision(d, NOW, session=session)


@pytest.mark.parametrize('statut', list(S))
def test_conversion(statut):
    d = decision(statut=statut)
    doc = repo.vers_document_metier(d, NOW)
    assert doc == {'statut_metier': statut.value,
                   'raison_metier': 'DOUBLON_UTILISATEUR' if statut == S.NON_VALIDE else None,
                   'zone_id': 'z1', 'statut_zone': d.statut_zone.value,
                   'tokens': d.tokens, 'updated_at': NOW.replace(tzinfo=timezone.utc)}


def test_normalisation_utc():
    date = NOW.replace(tzinfo=timezone(timedelta(hours=1)))
    assert repo.vers_document_metier(decision(), date)['updated_at'] == (NOW-timedelta(hours=1)).replace(tzinfo=timezone.utc)


@pytest.mark.parametrize('changes', [
    {'signalement_id': ''}, {'tokens': -1}, {'tokens': True},
    {'tokens': 1.5}, {'tokens': '10'}, {'statut': 'valide'},
    {'statut_zone': 'confirmee'}, {'statut': S.EN_ATTENTE},
    {'statut': S.NON_VALIDE, 'raison_rejet': 'test'},
    {'zone_id': None, 'statut_zone': None}, {'zone_id': ' '},
    {'statut_zone': None}, {'raison_rejet': 'incompatible'},
    {'statut': S.NON_VALIDE, 'tokens': 0},
    {'statut': S.NON_VALIDE, 'tokens': 0, 'raison_rejet': 'test', 'zone_id': None},
])
def test_conversion_incoherente(changes):
    with pytest.raises(ValueError):
        repo.vers_document_metier(replace(decision(), **changes), NOW)


def test_rejet_sans_zone():
    d = Decision('s1', S.NON_VALIDE, 'coordonnees_invalides', 0, None, None)
    doc = repo.vers_document_metier(d, NOW)
    assert doc['zone_id'] is None and doc['statut_zone'] is None
    assert doc['raison_metier'] == 'COORDONNEES_INVALIDES'


def test_lecture_absente(mdb):
    assert repo.recuperer_decision('absent') is None
    assert repo.recuperer_decisions_zone('absente') == []


def test_lecture_zone(mdb):
    a = add(mdb, 'a', zone_id='z1')
    add(mdb, 'b', zone_id='z1')
    add(mdb, 'c', zone_id='z2')
    add(mdb, 'd')
    assert repo.recuperer_decision('a') == a
    assert {d['signalement_id'] for d in repo.recuperer_decisions_zone('z1')} == {'a', 'b'}


@pytest.mark.parametrize('statut', list(S))
def test_preservation_dev1(mdb, statut):
    before = add(mdb)
    save(mdb, decision(statut=statut))
    after = repo.recuperer_decision('s1')
    for key, value in before.items():
        assert after[key] == value
    expected = repo.vers_document_metier(decision(statut=statut), NOW)
    expected['updated_at'] = NOW  # PyMongo tz_aware=False
    for key, value in expected.items():
        assert after[key] == value
    assert col(mdb).count_documents({}) == 1


@pytest.mark.parametrize('final', [S.VALIDE, S.NON_VALIDE])
def test_confirmation_depuis_attente(mdb, final):
    add(mdb)
    save(mdb, decision(statut=S.EN_ATTENTE))
    assert repo.recuperer_decision('s1')['statut_metier'] == 'en_attente'
    save(mdb, decision(statut=final))
    assert repo.recuperer_decision('s1')['statut_metier'] == final.value


@pytest.mark.parametrize('final', [S.VALIDE, S.NON_VALIDE])
def test_finalisation_non_ecrasable(mdb, final):
    add(mdb)
    save(mdb, decision(statut=final))
    before = repo.recuperer_decision('s1')
    with pytest.raises(repo.DecisionIncoherente):
        save(mdb, decision(statut=S.EN_ATTENTE))
    assert repo.recuperer_decision('s1') == before


@pytest.mark.parametrize('state', ['absent', REJETE, 'nouveau'])
def test_prevalidation_obligatoire(mdb, state):
    if state != 'absent':
        add(mdb, statut=state)
    before = repo.recuperer_decision('s1')
    with pytest.raises(repo.DecisionIncoherente):
        save(mdb, decision())
    assert repo.recuperer_decision('s1') == before
    assert col(mdb).count_documents({}) == (0 if state == 'absent' else 1)


def test_transaction_obligatoire(mdb):
    before = add(mdb)
    with mdb.client.start_session() as session:
        with pytest.raises(RuntimeError, match='Transaction MongoDB obligatoire'):
            repo.sauvegarder_decision(decision(), NOW, session=session)
    assert repo.recuperer_decision('s1') == before


def test_rollback_multiple(mdb):
    add(mdb, 's1')
    add(mdb, 's2')
    before = list(col(mdb).find().sort('signalement_id', 1))
    with pytest.raises(RuntimeError, match='panne volontaire'):
        with mdb.client.start_session() as session:
            with session.start_transaction():
                for sid in ['s1', 's2']:
                    repo.sauvegarder_decision(decision(sid), NOW, session=session)
                    assert repo.recuperer_decision(sid, session=session)['statut_metier'] == 'valide'
                assert len(repo.recuperer_decisions_zone('z1', session=session)) == 2
                raise RuntimeError('panne volontaire')
    assert list(col(mdb).find().sort('signalement_id', 1)) == before


def test_index_unique(mdb):
    add(mdb)
    with pytest.raises(DuplicateKeyError):
        add(mdb)
    assert col(mdb).count_documents({'signalement_id': 's1'}) == 1
