"""Fixtures ORO : tests unitaires et MongoDB local transactionnel."""
import io
import random
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import jwt
import pytest
from PIL import Image
from pymongo import MongoClient
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from app import db as database
from app.config import get_settings
from app.ml.predictor import BasePredictor, Prediction
from app.services.maps import MapsResult

YAOUNDE = (3.8480, 11.5021)
TEST_URI = "mongodb://127.0.0.1:27018/?replicaSet=rs0&directConnection=true"
TEST_API_KEY = "oro-local-test-key-not-for-production"
TEST_ISSUER = "oro-test-auth"
TEST_AUDIENCE = "oro-test-validation"


@pytest.fixture(scope="session")
def rsa_test_keys(tmp_path_factory):
    private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    path = tmp_path_factory.mktemp("oro_auth") / "public.pem"
    path.write_bytes(private.public_key().public_bytes(
        serialization.Encoding.PEM,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    ))
    return private, path


@pytest.fixture(autouse=True)
def env(monkeypatch, tmp_path, rsa_test_keys):
    # Ne jamais utiliser la connexion Atlas de .env pour les tests locaux.
    settings = {
        "LOCAL_UPLOAD_DIR": str(tmp_path / "uploads"),
        "STORAGE_BACKEND": "local",
        "VALIDATE_ON_UPLOAD": "true",
        "ALLOW_LOCAL_PHOTOS": "true",
        "MAPS_OFFLINE": "true",
        "MAPS_STRICT": "false",
        "GOOGLE_MAPS_API_KEY": "",
        "MODEL_BACKEND": "mock",
        "API_KEY": TEST_API_KEY,
        "AUTH_JWT_PUBLIC_KEY_FILE": str(rsa_test_keys[1]),
        "AUTH_JWT_ISSUER": TEST_ISSUER,
        "AUTH_JWT_AUDIENCE": TEST_AUDIENCE,
        "AUTH_JWT_USER_CLAIM": "sub",
        "MONGODB_URI": TEST_URI,
        "MONGODB_DB": "oro_test_" + uuid4().hex,
        "COL_SIGNALEMENTS": "signalements",
        "COL_DECISIONS": "decisions",
        "COL_ZONES": "zones",
        "COL_OUTBOX": "outbox",
        "WASTE_THRESHOLD": "",
        "LISTENER_ENABLED": "false",
        "DEV2_LISTENER_ENABLED": "false",
        "OUTBOX_ENABLED": "false",
        "MAX_ATTEMPTS": "3",
        "CLAIM_TIMEOUT_MINUTES": "10",
        "LISTENER_BATCH_SIZE": "10",
        "MAX_PHOTO_MB": "10",
        "MIN_PHOTO_SIDE": "64",
        "YAOUNDE_BBOX": "[3.75,3.99,11.40,11.65]",
        "EXIF_MAX_DISTANCE_M": "300",
        "PHOTO_MAX_AGE_H": "48",
    }
    for key, value in settings.items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()
    try:
        yield
    finally:
        get_settings.cache_clear()


@pytest.fixture
def api_headers():
    return {"X-API-Key": TEST_API_KEY}


@pytest.fixture
def jwt_headers(rsa_test_keys):
    private, _ = rsa_test_keys

    def make(user_id="usr_1", **claims):
        now = datetime.now(timezone.utc)
        payload = {"sub": user_id, "iss": TEST_ISSUER,
                   "aud": TEST_AUDIENCE, "iat": now,
                   "exp": now + timedelta(minutes=10)}
        payload.update(claims)
        token = jwt.encode(payload, private, algorithm="RS256")
        return {"Authorization": f"Bearer {token}"}
    return make


@pytest.fixture(scope="session")
def mongo_test_server():
    # Cette connexion est indépendante du client fermé par le lifespan FastAPI.
    client = MongoClient(TEST_URI, serverSelectionTimeoutMS=5000)
    try:
        hello = client.admin.command("hello")
        if hello.get("setName") != "rs0" or not hello.get("isWritablePrimary"):
            pytest.fail("MongoDB local doit être PRIMARY du replica set rs0")
        yield client
    finally:
        client.close()


@pytest.fixture
def mdb(env, mongo_test_server):
    name = get_settings().MONGODB_DB
    if not name.startswith("oro_test_") or len(name) != len("oro_test_") + 32:
        raise RuntimeError("Nom de base de test non autorisé")
    # Une base distincte par test. Le client de fixture reste ouvert même si
    # FastAPI ferme le client injecté à la fin de son lifespan.
    client = MongoClient(TEST_URI, serverSelectionTimeoutMS=5000, tz_aware=False)
    database.set_client(client)
    db = client[name]
    try:
        database.init_indexes(db)
        yield db
    finally:
        database.close_client()
        client.close()
        mongo_test_server.drop_database(name)


class FakePredictor(BasePredictor):
    version = "fake-1"

    def __init__(self, score=0.9, threshold=0.5):
        self.score, self.threshold = score, threshold

    def predict_score(self, image):
        return self.score


class FakeMaps:
    def __init__(self, result=None):
        self.result = result or MapsResult(ok=True, address="Ekounou, Yaoundé")
        self.calls = 0

    def check(self, lat, lon):
        self.calls += 1
        return self.result


def make_image(path, size=(200, 160), color=(120, 90, 60), exif=None, fmt="JPEG"):
    rnd = random.Random(1)
    img = Image.new("RGB", size, color)
    px = img.load()
    for _ in range(300):                      # un peu de bruit pour des empreintes distinctes
        px[rnd.randrange(size[0]), rnd.randrange(size[1])] = (rnd.randrange(256),) * 3
    kwargs = {"exif": exif} if exif is not None else {}
    img.save(path, fmt, **kwargs)
    return str(path)


def exif_with(lat=None, lon=None, taken=None):
    ex = Image.Exif()
    if taken:
        ex[0x8769] = {36867: taken.strftime("%Y:%m:%d %H:%M:%S")}
    if lat is not None:
        ex[0x8825] = {1: "N" if lat >= 0 else "S", 2: (abs(lat), 0.0, 0.0),
                      3: "E" if lon >= 0 else "W", 4: (abs(lon), 0.0, 0.0)}
    return ex


def sig_doc(sid="s1", photo="x.jpg", lat=YAOUNDE[0], lon=YAOUNDE[1], user="u1", created=None, **extra):
    from app.models.signalement import utcnow
    return {"_id": sid, "utilisateur_id": user, "photo_url": photo, "latitude": lat, "longitude": lon,
            "date_creation": created or utcnow(), "statut": "EN_TRAITEMENT", "green_token_attribue": False,
            "statut_pipeline": "nouveau", **extra}
