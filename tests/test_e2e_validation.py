"""Parcours API -> Dev1 -> Dev2 -> Outbox, MongoDB réel, HTTP externe simulé."""
import json
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from bson import ObjectId
from fastapi.testclient import TestClient

from app.config import get_settings
from app.state import state
from app.workers.listeners.validation_metier_listener import ValidationMetierListener
from app.workers.expiration_worker import ExpirationWorker
from app.workers.outbox_worker import OutboxWorker
from tests.conftest import FakePredictor
from tests.test_outbox_worker import auth_response
from tests.test_mobile_routes import post


@pytest.fixture
def flow(mdb, monkeypatch, jwt_headers, api_headers):
    for k, v in {
        'VALIDATE_ON_UPLOAD': 'false',
        'GREEN_TOKENS_URL_TEMPLATE': 'https://green.example.test/v1/users/{utilisateur_id}/green-tokens/credit',
        'GREEN_TOKENS_SERVICE_TOKEN': 'test-service-token',
        'GREEN_TOKENS_TIMEOUT_SECONDS': '15',
        'OUTBOX_MAX_ATTEMPTS': '3',
        'OUTBOX_CLAIM_TIMEOUT_MINUTES': '5',
        'OUTBOX_RETRY_BASE_SECONDS': '30',
        'OUTBOX_RETRY_MAX_SECONDS': '120',
    }.items():
        monkeypatch.setenv(k, v)
    get_settings.cache_clear()
    from app.main import app
    with TestClient(app) as client:
        client.jwt_headers = jwt_headers
        yield Flow(client, mdb, api_headers, monkeypatch)


class Flow:
    def __init__(self, client, db, headers, monkeypatch):
        self.client, self.db, self.headers = client, db, headers
        self.mp = monkeypatch
        self.now = datetime.now(timezone.utc).replace(microsecond=0)
        self.seq = 0
        self.listener = ValidationMetierListener()
        monkeypatch.setattr(self.listener, '_maintenant', lambda: self.now)

    def upload(self, user='u1', **kwargs):
        r = post(self.client, uid=user, **kwargs)
        assert r.status_code == 201, r.text
        body = r.json()
        sid = body['id']
        assert body['statut'] == 'EN_TRAITEMENT'
        assert state['storage'].read(body['image'])[:3] == b'\xff\xd8\xff'
        assert self.signal(sid)['statut_pipeline'] == 'nouveau'
        # Distinctes à la milliseconde, proches du temps réel pour Dev1.
        self.seq += 1
        self.db.signalements.update_one({'_id': self.signal(sid)['_id']},
            {'$set': {'date_creation': self.now - timedelta(seconds=60-self.seq)}})
        return sid

    def signal(self, sid):
        ids = [sid, ObjectId(sid)] if ObjectId.is_valid(sid) else [sid]
        doc = self.db.signalements.find_one({'_id': {'$in': ids}})
        assert doc is not None
        return doc

    def prevalidate(self, count):
        r = self.client.post('/v1/listener/run-once', headers=self.headers)
        assert r.status_code == 200, r.text
        assert r.json() == {'traites': count}

    def suivi(self, sid):
        r = self.client.get(f'/v1/signalements/{sid}/suivi', headers=self.headers)
        assert r.status_code == 200, r.text
        return r.json()

    def pair(self):
        a = self.upload('u1')
        self.prevalidate(1)
        assert self.listener.poll_once() == 1
        b = self.upload('u2')
        self.prevalidate(1)
        assert self.listener.poll_once() == 1
        return a, b

    def send(self, code):
        requests = []
        def handler(req):
            requests.append(req)
            return auth_response(req, code)
        w = OutboxWorker()
        w.client.close()
        w.client = httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=False)
        self.mp.setattr(w, '_maintenant', lambda: self.now)
        try:
            count = w.poll_once()
        finally:
            w.close()
        return count, requests


def test_isole(flow):
    sid = flow.upload()
    flow.prevalidate(1)
    assert flow.suivi(sid)['prevalidation']['statut'] == 'pre_valide'
    assert flow.listener.poll_once() == 1
    b = flow.suivi(sid)
    assert b['statut_pipeline'] == 'en_attente'
    assert b['zone']['statut_actuel'] == 'en_attente'
    assert flow.db.outbox.count_documents({}) == 0


def test_confirmation_et_transmission(flow):
    a, b = flow.pair()
    for sid, tokens in [(a, 10), (b, 2)]:
        info = flow.suivi(sid)
        assert info['statut_pipeline'] == 'valide'
        assert info['zone']['nb_valides'] == 2
        assert info['recompense']['tokens_calcules'] == tokens
    count, requests = flow.send(200)
    assert count == 2 and len(requests) == 2
    assert {r.headers['Idempotency-Key']: json.loads(r.content) for r in requests} == {
        f'green_tokens:{a}': {'tokens': 10, 'signalement_id': a, 'motif': 'SIGNALEMENT_VALIDE'},
        f'green_tokens:{b}': {'tokens': 2, 'signalement_id': b, 'motif': 'SIGNALEMENT_VALIDE'}}
    for sid in (a, b):
        info = flow.suivi(sid)
        assert info['recompense']['statut_transmission'] == 'envoye'
        assert info['recompense']['green_token_attribue'] is True
        assert flow.signal(sid)['statut'] == 'VALIDE'
        assert flow.signal(sid)['auth_transaction_id']


@pytest.mark.parametrize('kind,reason', [('image','AUCUNE_ORDURE_DETECTEE'), ('gps','POSITION_HORS_YAOUNDE')])
def test_rejet_dev1(flow, kind, reason):
    if kind == 'image':
        flow.mp.setitem(state, 'predictor', FakePredictor(score=.1))
    sid = flow.upload(**({'lat':4.0511,'lon':9.7679} if kind == 'gps' else {}))
    flow.prevalidate(1)
    assert flow.listener.poll_once() == 0
    b = flow.suivi(sid)
    assert b['statut_mobile'] == 'REJETE'
    assert b['prevalidation']['raison'] == reason
    assert flow.db.zones.count_documents({}) == 0
    assert flow.db.outbox.count_documents({}) == 0


def test_doublon(flow):
    a = flow.upload('u1')
    flow.prevalidate(1)
    assert flow.listener.poll_once() == 1
    b = flow.upload('u1')
    flow.prevalidate(1)
    assert flow.listener.poll_once() == 1
    assert flow.suivi(a)['statut_pipeline'] == 'en_attente'
    assert flow.suivi(b)['validation_metier']['raison'].lower() == 'doublon_utilisateur'
    assert flow.db.outbox.count_documents({}) == 0


def test_saturation(flow):
    ids = [flow.upload(f'u{i}') for i in range(6)]
    flow.prevalidate(6)
    assert flow.listener.poll_once(limit=6) == 6
    assert [flow.suivi(s)['statut_pipeline'] for s in ids] == ['valide']*5+['rejete']
    assert flow.suivi(ids[0])['zone']['statut_actuel'] == 'deja_signalee'
    assert flow.db.outbox.count_documents({}) == 5
    assert sum(flow.suivi(s)['recompense']['tokens_calcules'] for s in ids) == 18


def test_expiration(flow):
    sid = flow.upload()
    flow.prevalidate(1)
    assert flow.listener.poll_once() == 1
    flow.now += timedelta(hours=24)
    assert ExpirationWorker().poll_once(flow.now) == 1
    b = flow.suivi(sid)
    assert b['statut_mobile'] == 'REJETE'
    assert b['validation_metier']['raison'].lower() == 'seul_depuis_24h'
    assert b['zone']['statut_actuel'] == 'faible_confiance'
    assert flow.db.outbox.count_documents({}) == 0


def test_panne_et_reprise_http(flow):
    a, b = flow.pair()
    count, first = flow.send(503)
    assert count == 0 and len(first) == 2
    assert flow.send(200) == (0, [])
    flow.now += timedelta(seconds=31)
    count, second = flow.send(200)
    assert count == 2
    assert {r.headers['Idempotency-Key'] for r in first} == {r.headers['Idempotency-Key'] for r in second}
    for sid in (a,b):
        assert flow.suivi(sid)['recompense']['statut_transmission'] == 'envoye'


def test_reexecution(flow):
    flow.pair()
    assert flow.send(200)[0] == 2
    assert flow.listener.poll_once() == 0
    assert flow.send(200) == (0, [])
    assert flow.db.outbox.count_documents({}) == 2
    assert flow.db.decisions.count_documents({}) == 2


def test_acces_mobile(flow):
    a, b = flow.pair()
    r = flow.client.get('/api/v1/signalements', params={'utilisateur_id':'u1'}, headers=flow.client.jwt_headers('u1'))
    assert r.status_code == 200
    assert [d['id'] for d in r.json()] == [a]
    r = flow.client.get('/api/v1/signalements', params={'utilisateur_id':'u2'}, headers=flow.client.jwt_headers('u1'))
    assert r.status_code == 403
