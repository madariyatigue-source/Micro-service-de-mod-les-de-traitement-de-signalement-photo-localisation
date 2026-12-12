"""Worker Outbox : MongoDB réel, HTTP simulé via httpx.MockTransport."""
import json
from datetime import timedelta
from threading import Event
from unittest.mock import Mock

import httpx
import pytest

from app.config import get_settings
from app.repositories import outbox as repo
from app.workers.outbox_worker import OutboxWorker
from tests.test_repository_outbox import NOW, add, col


@pytest.fixture(autouse=True)
def settings(env, monkeypatch):
    for key, value in {
        'GREEN_TOKENS_URL_TEMPLATE': 'https://green.example.test/v1/users/{utilisateur_id}/green-tokens/credit',
        'GREEN_TOKENS_SERVICE_TOKEN': 'test-service-token',
        'GREEN_TOKENS_TIMEOUT_SECONDS': '15',
        'OUTBOX_MAX_ATTEMPTS': '3',
        'OUTBOX_CLAIM_TIMEOUT_MINUTES': '5',
        'OUTBOX_RETRY_BASE_SECONDS': '30',
        'OUTBOX_RETRY_MAX_SECONDS': '120',
        'OUTBOX_POLL_SECONDS': '5',
    }.items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def worker(monkeypatch):
    w = OutboxWorker()
    monkeypatch.setattr(w, '_maintenant', lambda: NOW)
    yield w
    w.close()


def transport(worker, handler):
    worker.client.close()
    worker.client = httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=False)


def auth_response(req, code=200, replay=False):
    if code != 200:
        return httpx.Response(code, request=req)

    body = json.loads(req.content)
    from urllib.parse import unquote
    user = unquote(req.url.raw_path.decode().split('/')[3])
    sid = body['signalement_id']

    return httpx.Response(
        200,
        request=req,
        json={
            'transaction_id': 'tx-' + sid,
            'utilisateur_id': user,
            'signalement_id': sid,
            'tokens_credites': body['tokens'],
            'green_tokens': body['tokens'],
            'motif': body['motif'],
            'deja_credite': replay,
        },
    )


def reply(worker, code):
    handler = Mock(
        side_effect=lambda req: auth_response(req, code)
    )
    transport(worker, handler)
    return handler


@pytest.mark.parametrize('code', [200])
@pytest.mark.parametrize('tokens', [0, 10])
def test_succes_et_contrat(mdb, worker, code, tokens):
    eid = add(mdb, sid='s/1 ?', tokens=tokens, user='u/1 ?')
    handler = reply(worker, code)
    assert worker.poll_once() == 1
    req = handler.call_args.args[0]
    assert req.method == 'POST'
    assert str(req.url) == 'https://green.example.test/v1/users/u%2F1%20%3F/green-tokens/credit'
    assert req.headers['Authorization'] == 'Bearer test-service-token'
    assert req.headers['Idempotency-Key'] == eid
    assert req.headers['Accept'] == 'application/json'
    assert json.loads(req.content) == {'tokens': tokens, 'signalement_id': 's/1 ?', 'motif': 'SIGNALEMENT_VALIDE'}
    doc = repo.recuperer_evenement(eid)
    assert doc['statut'] == repo.ENVOYE and doc['sent_at'] == NOW
    assert worker.poll_once() == 0
    assert handler.call_count == 1


@pytest.mark.parametrize('code', [202, 408, 425, 429, 500, 503, 599])
def test_http_temporaire(mdb, worker, code):
    eid = add(mdb)
    reply(worker, code)
    assert worker.poll_once() == 0
    doc = repo.recuperer_evenement(eid)
    assert doc['statut'] == repo.EN_ATTENTE
    assert doc['tentatives'] == 1
    assert doc['prochaine_tentative'] == NOW + timedelta(seconds=30)
    assert doc['derniere_erreur'] == ('HTTP_202_CONFIRMATION_EN_ATTENTE' if code == 202 else f'HTTP_{code}')


@pytest.mark.parametrize('code', [201, 301, 400, 401, 403, 404, 409, 422])
def test_http_permanent(mdb, worker, code):
    eid = add(mdb)
    handler = reply(worker, code)
    assert worker.poll_once() == 0
    doc = repo.recuperer_evenement(eid)
    assert doc['statut'] == repo.ECHEC
    assert doc['derniere_erreur'] == f'HTTP_{code}'
    assert doc['prochaine_tentative'] is None
    assert handler.call_count == 1


@pytest.mark.parametrize('exc,reason', [(httpx.ReadTimeout, 'HTTP_TIMEOUT'), (httpx.ConnectError, 'HTTP_ERREUR_RESEAU')])
def test_erreur_reseau(mdb, worker, exc, reason):
    eid = add(mdb)
    def fail(req):
        raise exc('secret non journalise', request=req)
    transport(worker, fail)
    assert worker.poll_once() == 0
    doc = repo.recuperer_evenement(eid)
    assert doc['statut'] == repo.EN_ATTENTE
    assert doc['derniere_erreur'] == reason


def test_retry_meme_cle(mdb, worker, monkeypatch):
    eid = add(mdb)
    codes = iter([503, 200])
    keys = []
    def handler(req):
        keys.append(req.headers['Idempotency-Key'])
        return auth_response(req, next(codes))
    transport(worker, handler)
    assert worker.poll_once() == 0
    assert worker.poll_once() == 0
    monkeypatch.setattr(worker, '_maintenant', lambda: NOW+timedelta(seconds=30))
    assert worker.poll_once() == 1
    assert keys == [eid, eid]
    assert repo.recuperer_evenement(eid)['tentatives'] == 2


def test_epuisement(mdb, worker, monkeypatch):
    eid = add(mdb)
    handler = reply(worker, 503)
    for seconds in (0, 30, 90):
        monkeypatch.setattr(worker, '_maintenant', lambda: NOW+timedelta(seconds=seconds))
        assert worker.poll_once() == 0
    assert repo.recuperer_evenement(eid)['statut'] == repo.ECHEC
    assert handler.call_count == 3


@pytest.mark.parametrize('changes,reason', [({'type':'inconnu'},'TYPE_EVENEMENT_INCONNU'), ({'signalement_id':' '},'EVENEMENT_INVALIDE'), ({'payload':None},'EVENEMENT_INVALIDE'), ({'payload':{'statut':'REJETE','tokens':0}},'PAYLOAD_INVALIDE'), ({'payload':{'statut':'VALIDE','tokens':True}},'PAYLOAD_INVALIDE'), ({'payload':{'statut':'VALIDE','tokens':-1}},'PAYLOAD_INVALIDE')])
def test_evenement_invalide(mdb, worker, changes, reason):
    eid = add(mdb)
    col(mdb).update_one({'_id':eid}, {'$set':changes})
    handler = reply(worker, 200)
    assert worker.poll_once() == 0
    assert handler.call_count == 0
    doc = repo.recuperer_evenement(eid)
    assert doc['statut'] == repo.ECHEC and doc['derniere_erreur'] == reason


def test_file_vide(mdb, worker):
    assert worker.poll_once() == 0


@pytest.mark.parametrize('limit', [0,-1,True,1.5,'2'])
def test_limite_invalide(worker, limit):
    with pytest.raises(ValueError):
        worker.poll_once(limit)


def test_lot_et_arret(mdb, worker):
    for sid in ('a','b','c'):
        add(mdb,sid)
    handler = reply(worker, 200)
    assert worker.poll_once(limit=2) == 2
    stop = Event(); stop.set()
    assert worker.poll_once(stop=stop) == 0
    assert handler.call_count == 2
    assert worker.poll_once() == 1


def test_reprise_apres_confirmation_locale_perdue(mdb, worker, monkeypatch):
    eid = add(mdb)
    handler = reply(worker, 200)
    with monkeypatch.context() as patch:
        patch.setattr(repo, 'marquer_envoye', Mock(side_effect=RuntimeError('panne locale')))
        assert worker.poll_once() == 0
    assert repo.recuperer_evenement(eid)['statut'] == repo.EN_COURS
    monkeypatch.setattr(worker, '_maintenant', lambda: NOW+timedelta(minutes=5))
    assert worker.poll_once() == 0
    monkeypatch.setattr(worker, '_maintenant', lambda: NOW+timedelta(minutes=5,seconds=30))
    assert worker.poll_once() == 1
    assert handler.call_count == 2
    assert all(c.args[0].headers['Idempotency-Key'] == eid for c in handler.call_args_list)


@pytest.mark.parametrize('key,value', [('GREEN_TOKENS_URL_TEMPLATE',''), ('GREEN_TOKENS_URL_TEMPLATE','https://example.test/no-id'), ('GREEN_TOKENS_URL_TEMPLATE','ftp://example.test/{utilisateur_id}'), ('GREEN_TOKENS_URL_TEMPLATE','https://user:pass@example.test/{utilisateur_id}'), ('GREEN_TOKENS_SERVICE_TOKEN',' '), ('GREEN_TOKENS_TIMEOUT_SECONDS','0'), ('GREEN_TOKENS_TIMEOUT_SECONDS','300'), ('OUTBOX_CLAIM_TIMEOUT_MINUTES','0'), ('OUTBOX_MAX_ATTEMPTS','0')])
def test_configuration_invalide(monkeypatch,key,value):
    monkeypatch.setenv(key,value)
    get_settings.cache_clear()
    with pytest.raises(ValueError):
        OutboxWorker()


def test_boucle_desactivee(worker, monkeypatch):
    poll = Mock()
    monkeypatch.setattr(worker,'poll_once',poll)
    worker.run_forever(Event())
    poll.assert_not_called()
    assert worker.client.is_closed


def test_boucle_reprise_et_arret(monkeypatch):
    monkeypatch.setenv('OUTBOX_ENABLED','true')
    get_settings.cache_clear()
    worker = OutboxWorker()
    stop = Event()
    poll = Mock(side_effect=[RuntimeError('panne'),0])
    monkeypatch.setattr(worker,'poll_once',poll)
    waits=[]
    def wait(interval):
        waits.append(interval)
        if len(waits)==2:
            stop.set()
    monkeypatch.setattr(stop,'wait',wait)
    worker.run_forever(stop)
    assert poll.call_count == 2
    assert waits == [5,5]
    assert worker.client.is_closed


def test_http_204_sans_confirmation(mdb, worker):
    eid = add(mdb)
    reply(worker, 204)

    assert worker.poll_once() == 0

    doc = repo.recuperer_evenement(eid)

    assert doc['statut'] == repo.EN_ATTENTE
    assert doc['derniere_erreur'] == 'HTTP_204_CONFIRMATION_ABSENTE'


@pytest.mark.parametrize('changes', [
    {'tokens_credites': 999},
    {'tokens_credites': True},
    {'utilisateur_id': 'intrus'},
    {'signalement_id': 'autre'},
    {'transaction_id': ''},
    {'deja_credite': 'true'},
    {'green_tokens': -1},
    {'motif': 'AUTRE'},
])
def test_confirmation_auth_incoherente(mdb, worker, changes):
    eid = add(mdb)

    def handler(req):
        body = auth_response(req).json()
        body.update(changes)
        return httpx.Response(200, json=body, request=req)

    transport(worker, handler)

    assert worker.poll_once() == 0
    doc = repo.recuperer_evenement(eid)
    assert doc['statut'] == repo.EN_ATTENTE
    assert doc['derniere_erreur'] == 'CONFIRMATION_AUTH_INCOHERENTE'


def test_confirmation_json_invalide(mdb, worker):
    eid = add(mdb)

    transport(worker, lambda req: httpx.Response(
        200, content=b'invalide', request=req
    ))

    assert worker.poll_once() == 0
    assert repo.recuperer_evenement(eid)['derniere_erreur'] == (
        'CONFIRMATION_AUTH_JSON_INVALIDE'
    )


def test_credit_deja_effectue(mdb, worker):
    eid = add(mdb)

    transport(worker, lambda req: auth_response(
        req, replay=True
    ))

    assert worker.poll_once() == 1
    assert repo.recuperer_evenement(eid)['statut'] == repo.ENVOYE
