"""Sécurité transversale : authentification, suivi interne et erreurs HTTP."""
from datetime import datetime, timedelta, timezone

import jwt
import pytest
from bson import ObjectId
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from pymongo.errors import ConnectionFailure, ExecutionTimeout, WTimeoutError
from cryptography.hazmat.primitives.asymmetric import rsa

from app.api_errors import installer_gestionnaires_erreurs
from app.config import get_settings
from app.services.intake import PrevalidationIndisponible, ReservationPrevalidationPerdue
from app.repositories.signalements import ReservationPerdue
from app.repositories.decisions import DecisionIncoherente
from app.repositories.outbox import EvenementIncoherent, ReservationOutboxPerdue
from tests.conftest import sig_doc, TEST_ISSUER, TEST_AUDIENCE

SECRET = 'oro-test-secret-ne-pas-divulguer'
PATH = '/v1/signalements/s1/suivi'

@pytest.fixture
def client(mdb):
    from app.main import app
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c

@pytest.mark.parametrize('method,path', [
    ('GET', '/v1/ml/model-info'),
    ('GET', PATH),
    ('GET', '/v1/signalements/s1/decision'),
    ('POST', '/v1/signalements/s1/pre-validate'),
    ('POST', '/v1/listener/run-once'),
])
@pytest.mark.parametrize('headers', [{}, {'X-API-Key': 'wrong'}])
def test_routes_internes_protegees(client, mdb, method, path, headers):
    r = client.request(method, path, headers=headers)
    assert r.status_code == 401
    assert r.json()['detail']['code'] == 'NON_AUTHENTIFIE'
    assert mdb['signalements'].count_documents({}) == 0
    assert mdb['decisions'].count_documents({}) == 0


def test_jwt_ne_remplace_pas_cle_interne(client, jwt_headers):
    assert client.get(PATH, headers=jwt_headers('u1')).status_code == 401


def test_cle_interne_ne_remplace_pas_jwt(client, api_headers):
    r = client.get('/api/v1/signalements', params={'utilisateur_id': 'u1'}, headers=api_headers)
    assert r.status_code == 401
    assert r.headers['www-authenticate'] == 'Bearer'


@pytest.mark.parametrize('kind', ['hs256', 'none', 'other_rsa', 'missing_exp', 'missing_sub', 'future_nbf', 'blank_sub', 'long_sub'])
def test_jwt_refuse(client, rsa_test_keys, kind):
    now = datetime.now(timezone.utc)
    claims = {'sub': 'u1', 'iss': TEST_ISSUER, 'aud': TEST_AUDIENCE, 'exp': now + timedelta(minutes=5)}
    key, alg = rsa_test_keys[0], 'RS256'
    if kind == 'hs256': key, alg = 'x' * 32, 'HS256'
    elif kind == 'none': key, alg = '', 'none'
    elif kind == 'other_rsa': key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    elif kind == 'missing_exp': claims.pop('exp')
    elif kind == 'missing_sub': claims.pop('sub')
    elif kind == 'future_nbf': claims['nbf'] = now + timedelta(hours=1)
    elif kind == 'blank_sub': claims['sub'] = ' '
    elif kind == 'long_sub': claims['sub'] = 'x' * 101
    token = jwt.encode(claims, key, algorithm=alg)
    r = client.get('/api/v1/signalements', params={'utilisateur_id': 'u1'}, headers={'Authorization': 'Bearer ' + token})
    assert r.status_code == 401
    assert r.headers['www-authenticate'] == 'Bearer'
    assert token not in r.text


def test_suivi_absent(client, api_headers):
    assert client.get(PATH, headers=api_headers).status_code == 404


def test_suivi_ambigu(client, mdb, api_headers):
    oid = ObjectId()
    mdb['signalements'].insert_many([sig_doc(sid=oid), sig_doc(sid=str(oid))])
    assert client.get(f'/v1/signalements/{oid}/suivi', headers=api_headers).status_code == 409


def test_suivi_nouveau(client, mdb, api_headers):
    mdb['signalements'].insert_one(sig_doc(photo=SECRET))
    r = client.get(PATH, headers=api_headers)
    assert r.status_code == 200
    b = r.json()
    assert b['statut_pipeline'] == 'nouveau'
    assert b['prevalidation']['statut'] is None
    assert b['validation_metier']['statut'] is None
    assert b['zone'] is None
    assert b['recompense']['tokens_calcules'] is None
    assert SECRET not in r.text


def test_suivi_complet_lecture_seule(client, mdb, api_headers):
    mdb['signalements'].insert_one(sig_doc(statut_pipeline='valide', photo=SECRET))
    mdb['decisions'].insert_one({'signalement_id': 's1', 'statut': 'pre_valide', 'waste_score': .9,
        'model_version': 'fake-1', 'statut_metier': 'valide', 'zone_id': 'z1', 'statut_zone': 'confirmee', 'tokens': 10})
    mdb['zones'].insert_one({'_id': 'z1', 'statut': 'deja_signalee', 'nb_valides': 5})
    mdb['outbox'].insert_one({'_id': 'green_tokens:s1', 'statut': 'envoye', 'tentatives': 1, 'derniere_erreur': SECRET})
    cols = ['signalements', 'decisions', 'zones', 'outbox']
    before = {c: list(mdb[c].find()) for c in cols}
    r = client.get(PATH, headers=api_headers)
    assert r.status_code == 200
    b = r.json()
    assert b['prevalidation']['waste_score'] == .9
    assert b['validation_metier']['statut_zone_decision'] == 'confirmee'
    assert b['zone']['statut_actuel'] == 'deja_signalee'
    assert b['recompense']['tokens_calcules'] == 10
    assert b['recompense']['statut_transmission'] == 'envoye'
    assert b['recompense']['green_token_attribue'] is False
    assert SECRET not in r.text
    assert before == {c: list(mdb[c].find()) for c in cols}


@pytest.mark.parametrize('exc,status,code', [
    (PrevalidationIndisponible,409,'PREVALIDATION_INDISPONIBLE'),
    (ReservationPrevalidationPerdue,409,'RESERVATION_PERDUE'),
    (ReservationPerdue,409,'RESERVATION_PERDUE'),
    (ReservationOutboxPerdue,409,'RESERVATION_PERDUE'),
    (ConnectionFailure,503,'BASE_INDISPONIBLE'),
    (ExecutionTimeout,503,'BASE_INDISPONIBLE'),
    (WTimeoutError,503,'BASE_INDISPONIBLE'),
    (DecisionIncoherente,500,'ERREUR_INTERNE'),
    (EvenementIncoherent,500,'ERREUR_INTERNE'),
    (RuntimeError,500,'ERREUR_INTERNE'),
])
def test_erreurs_sans_fuite(exc,status,code,caplog):
    app = FastAPI()
    installer_gestionnaires_erreurs(app)
    @app.get('/probe')
    def probe():
        raise exc(SECRET)
    with TestClient(app, raise_server_exceptions=False) as c:
        r = c.get('/probe')
    assert r.status_code == status
    assert r.json()['detail']['code'] == code
    assert SECRET not in r.text
    assert SECRET not in caplog.text


def test_validation_sans_valeur_brute():
    app = FastAPI()
    installer_gestionnaires_erreurs(app)
    @app.get('/probe')
    def probe(nombre: int):
        return nombre
    with TestClient(app) as c:
        r = c.get('/probe', params={'nombre': SECRET})
    assert r.status_code == 422
    assert SECRET not in r.text
    assert set(r.json()['detail'][0]) == {'loc','type','msg'}


def test_http_exception_conserve_entetes():
    app = FastAPI()
    installer_gestionnaires_erreurs(app)
    @app.get('/probe')
    def probe():
        raise HTTPException(401, detail={'code':'TEST'}, headers={'WWW-Authenticate':'Bearer'})
    with TestClient(app) as c:
        r = c.get('/probe')
    assert r.status_code == 401
    assert r.json()['detail'] == {'code':'TEST'}
    assert r.headers['www-authenticate'] == 'Bearer'
