"""Contrat avec le terminal mobile : POST/GET /api/v1/signalements."""
import io
import re
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import db as database
from app.config import get_settings
from app.services.storage import StorageError
from app.state import state
from tests.conftest import sig_doc

CONTRACT_KEYS = {"id", "utilisateur_id", "statut", "green_token_attribue", "image", "date_creation"}


def jpeg(size=(200, 150), color=(120, 90, 60)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "JPEG")
    return buf.getvalue()


def post(client, uid="usr_1", lat=3.848, lon=11.5021, photo=None, ctype="image/jpeg", **extra):
    data = {"utilisateur_id": uid, "latitude": str(lat), "longitude": str(lon), **extra}
    headers = client.jwt_headers(uid if uid.strip() else "usr_1")
    return client.post("/api/v1/signalements", data=data, headers=headers,
                       files={"photo": ("photo.jpg", photo if photo is not None else jpeg(), ctype)})


@pytest.fixture
def client(mdb, jwt_headers):
    from app.main import app
    with TestClient(app) as c:
        c.jwt_headers = jwt_headers
        c.headers.update(jwt_headers("usr_1"))
        yield c


def test_post_respects_the_contract(client, mdb):
    r = post(client, ia_est_valide="true", ia_classe="dechets", ia_confiance="0.82")
    assert r.status_code == 201
    body = r.json()
    assert set(body) == CONTRACT_KEYS                                   # ni plus ni moins que le PDF
    assert body["statut"] == "EN_TRAITEMENT" and body["green_token_attribue"] is False
    assert body["utilisateur_id"] == "usr_1"
    assert set(body["image"]) == {"provider", "file_id", "view_url"} and body["image"]["file_id"]
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", body["date_creation"])

    doc = mdb["signalements"].find_one({"utilisateur_id": "usr_1"})
    assert str(doc["_id"]) == body["id"]
    assert doc["location"]["coordinates"] == [11.5021, 3.848]           # GeoJSON : [longitude, latitude]
    assert doc["ia_embarquee"] == {"est_valide": True, "classe": "dechets", "confiance": 0.82}
    assert state["storage"].read(body["image"])[:3] == b"\xff\xd8\xff"   # la photo est bien stockée


def test_post_runs_validation_and_keeps_en_traitement_when_pre_valide(client, mdb):
    sid = post(client, ia_est_valide="true", ia_classe="ashcan", ia_confiance="0.82").json()["id"]
    dec = mdb["decisions"].find_one({"signalement_id": sid})
    assert dec["statut"] == "pre_valide" and dec["ia_embarquee"]["concordance"] is True
    doc = mdb["signalements"].find_one({"utilisateur_id": "usr_1"})
    assert doc["statut"] == "EN_TRAITEMENT" and doc["statut_pipeline"] == "pre_valide"   # le Dév 2 / l'équipe posera VALIDE


def test_ia_embarquee_disagreement_is_recorded_not_trusted(client, mdb):
    sid = post(client, ia_est_valide="false", ia_classe="propre", ia_confiance="0.9").json()["id"]
    dec = mdb["decisions"].find_one({"signalement_id": sid})
    assert dec["statut"] == "pre_valide"                                 # le serveur décide seul
    assert dec["ia_embarquee"]["concordance"] is False


def test_post_outside_yaounde_is_rejected_and_visible_by_mobile(client):
    r = post(client, lat=4.0511, lon=9.7679)                              # Douala
    assert r.status_code == 201 and r.json()["statut"] == "EN_TRAITEMENT"  # réponse immédiate
    item = client.get("/api/v1/signalements", params={"utilisateur_id": "usr_1"}).json()[0]
    assert item["statut"] == "REJETE" and item["raison_rejet"] == "POSITION_HORS_YAOUNDE"


@pytest.mark.parametrize("kwargs,status,code", [
    (dict(photo=b"\x89PNG\r\n\x1a\n" + b"0" * 50, ctype="image/png"), 415, "FORMAT_NON_SUPPORTE"),
    (dict(photo=b"\xff\xd8\xff" + b"pas une image"), 422, "IMAGE_ILLISIBLE"),
    (dict(photo=jpeg((30, 30))), 422, "IMAGE_TROP_PETITE"),
    (dict(lat=95), 422, "COORDONNEES_INVALIDES"),
    (dict(uid="   "), 422, "UTILISATEUR_INVALIDE"),
    (dict(ia_est_valide="false", ia_classe="bucket", ia_confiance="nan"), 422, "IA_CONFIANCE_INVALIDE"),
    (dict(ia_est_valide="false", ia_classe="bucket", ia_confiance="inf"), 422, "IA_CONFIANCE_INVALIDE"),
    (dict(ia_est_valide="false", ia_classe="bucket", ia_confiance="-0.01"), 422, "IA_CONFIANCE_INVALIDE"),
    (dict(ia_est_valide="false", ia_classe="bucket", ia_confiance="1.01"), 422, "IA_CONFIANCE_INVALIDE"),
    (dict(ia_est_valide="true", ia_classe="ashcan", ia_confiance="0.649"), 422, "IA_AVIS_INCOHERENT"),
    (dict(ia_est_valide="false", ia_classe="   ", ia_confiance="0.5"), 422, "IA_CLASSE_INVALIDE"),
    (dict(ia_est_valide="true"), 422, "IA_AVIS_INCOMPLET"),
])
def test_post_validation_errors(client, mdb, kwargs, status, code):
    r = post(client, **kwargs)
    assert r.status_code == status and r.json()["detail"]["code"] == code
    assert mdb["signalements"].count_documents({}) == 0                   # rien n'est enregistré


def test_post_missing_fields_and_too_large(client, monkeypatch):
    assert client.post("/api/v1/signalements", data={"utilisateur_id": "u", "latitude": "3", "longitude": "11"}
                       ).status_code == 422                               # photo absente
    assert client.post("/api/v1/signalements", files={"photo": ("p.jpg", jpeg(), "image/jpeg")}).status_code == 422
    monkeypatch.setenv("MAX_PHOTO_MB", "0.0001")
    get_settings.cache_clear()
    r = post(client, photo=jpeg((600, 600)))
    assert r.status_code == 413 and r.json()["detail"]["code"] == "IMAGE_TROP_GRANDE"


def test_storage_failure_returns_502_and_stores_nothing(client, mdb, monkeypatch):
    def boom(*a, **k):
        raise StorageError("Drive hors service")
    monkeypatch.setattr(state["storage"], "save", boom)
    r = post(client)
    assert r.status_code == 502 and r.json()["detail"]["code"] == "STOCKAGE_INDISPONIBLE"
    assert mdb["signalements"].count_documents({}) == 0


def test_db_failure_returns_503_and_deletes_the_photo(client, monkeypatch):
    deleted = []
    monkeypatch.setattr(state["storage"], "delete", lambda image: deleted.append(image))

    class BadCol:
        def insert_one(self, doc):
            raise RuntimeError("MongoDB injoignable")

    class BadDb:
        def __getitem__(self, name):
            return BadCol()
    monkeypatch.setattr(database, "get_db", lambda: BadDb())
    r = post(client)
    assert r.status_code == 503 and r.json()["detail"]["code"] == "BASE_INDISPONIBLE"
    assert len(deleted) == 1                                              # pas de photo orpheline


def test_get_lists_only_the_user_newest_first_with_pagination(client, mdb):
    for lat in (3.84, 3.85, 3.86):
        r = post(client, uid="alice", lat=lat)
        assert r.status_code == 201
        # Dates distinctes : MongoDB stocke les dates à la milliseconde.
        mdb["signalements"].update_one({"utilisateur_id": "alice", "latitude": lat},
            {"$set": {"date_creation": datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=round(lat * 100))}})
    post(client, uid="bob")
    r = client.get("/api/v1/signalements", params={"utilisateur_id": "alice"}, headers=client.jwt_headers("alice"))
    items = r.json()
    assert r.status_code == 200 and len(items) == 3 and {i["utilisateur_id"] for i in items} == {"alice"}
    assert [i["latitude"] for i in items] == [3.86, 3.85, 3.84]           # du plus récent au plus ancien
    assert CONTRACT_KEYS <= set(items[0]) and "raison_rejet" in items[0]
    page = client.get("/api/v1/signalements", params={"utilisateur_id": "alice", "limit": 1, "offset": 1}, headers=client.jwt_headers("alice")).json()
    assert len(page) == 1 and page[0]["latitude"] == 3.85
    assert client.get("/api/v1/signalements", params={"utilisateur_id": "inconnu"}, headers=client.jwt_headers("inconnu")).json() == []


def test_get_requires_utilisateur_id_and_reads_legacy_documents(client, mdb):
    assert client.get("/api/v1/signalements").status_code == 422
    from app.models.signalement import utcnow
    mdb["signalements"].insert_one({"_id": "old1", "user_id": "vieux", "photo_url": "http://x/y.jpg",
                                    "latitude": 3.8, "longitude": 11.5, "created_at": utcnow()})
    item = client.get("/api/v1/signalements", params={"utilisateur_id": "vieux"}, headers=client.jwt_headers("vieux")).json()[0]
    assert item["utilisateur_id"] == "vieux" and item["statut"] == "EN_TRAITEMENT"
    assert item["image"]["view_url"] == "http://x/y.jpg"


def test_validate_on_upload_disabled_leaves_work_to_the_listener(client, mdb, monkeypatch, api_headers):
    monkeypatch.setenv("VALIDATE_ON_UPLOAD", "false")
    get_settings.cache_clear()
    post(client)
    assert mdb["decisions"].count_documents({}) == 0
    assert client.post("/v1/listener/run-once", headers=api_headers).json() == {"traites": 1}
    assert mdb["decisions"].count_documents({}) == 1


@pytest.mark.parametrize("avis,classe,score", [
    ("false", "bucket", "0.078"), ("false", "bucket", "0.90"),
    ("false", "bucket", "0"), ("false", "bucket", "1"),
    ("true", "ashcan", "0.65"), ("true", "ashcan", "1"),
])
def test_recette_avis_ia(client, mdb, avis, classe, score):
    r = post(client, ia_est_valide=avis, ia_classe=classe, ia_confiance=score)
    assert r.status_code == 201, r.text
    assert r.json()["statut"] == "EN_TRAITEMENT"
    assert r.json()["green_token_attribue"] is False
    doc = mdb["signalements"].find_one({"utilisateur_id": "usr_1"})
    assert doc["ia_embarquee"] == {"est_valide": avis == "true", "classe": classe, "confiance": float(score)}
    assert doc["statut_pipeline"] == "pre_valide"
    items = client.get("/api/v1/signalements", params={"utilisateur_id": "usr_1"})
    assert items.status_code == 200
    assert any(item["id"] == r.json()["id"] for item in items.json())


def test_avis_ia_absent_compatibilite(client, mdb):
    assert post(client).status_code == 201
    assert "ia_embarquee" not in mdb["signalements"].find_one({})


def test_mobile_jwt_absent(client, mdb):
    client.headers.pop("Authorization", None)
    r = client.get("/api/v1/signalements", params={"utilisateur_id": "usr_1"})
    assert r.status_code == 401
    r = client.post("/api/v1/signalements", data={"utilisateur_id": "usr_1", "latitude": "3.848", "longitude": "11.5021"}, files={"photo": ("p.jpg", jpeg(), "image/jpeg")})
    assert r.status_code == 401
    assert mdb["signalements"].count_documents({}) == 0


@pytest.mark.parametrize("claims", [
    {"exp": datetime(2020, 1, 1, tzinfo=timezone.utc)},
    {"iss": "wrong-issuer"}, {"aud": "wrong-audience"},
])
def test_mobile_jwt_invalide(client, jwt_headers, claims):
    r = client.get("/api/v1/signalements", params={"utilisateur_id": "usr_1"}, headers=jwt_headers("usr_1", **claims))
    assert r.status_code == 401


def test_mobile_interdit_usurpation(client, mdb, jwt_headers):
    r = client.post("/api/v1/signalements", headers=jwt_headers("alice"), data={"utilisateur_id": "bob", "latitude": "3.848", "longitude": "11.5021"}, files={"photo": ("p.jpg", jpeg(), "image/jpeg")})
    assert r.status_code == 403
    assert mdb["signalements"].count_documents({}) == 0
    assert post(client, uid="bob").status_code == 201
    r = client.get("/api/v1/signalements", params={"utilisateur_id": "bob"}, headers=jwt_headers("alice"))
    assert r.status_code == 403


def test_mobile_auth_non_configuree(client, monkeypatch):
    monkeypatch.setenv("AUTH_JWT_PUBLIC_KEY_FILE", "")
    get_settings.cache_clear()
    r = client.get("/api/v1/signalements", params={"utilisateur_id": "usr_1"})
    assert r.status_code == 503
