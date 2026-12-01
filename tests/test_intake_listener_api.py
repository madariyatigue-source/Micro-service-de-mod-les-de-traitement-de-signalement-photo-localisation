from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

from app import db as database
from app.config import get_settings
from app.models.decision import PRE_VALIDE, REJETE, PreValidation
from app.models.signalement import utcnow
from app.services.intake import (get_decision, process_signalement,
    reserver_prevalidation, liberer_prevalidation, save_decision,
    ReservationPrevalidationPerdue, SignalementIntrouvable)
from app.services.maps import MapsResult
from app.workers.listeners.signalement_listener import SignalementListener
from tests.conftest import FakeMaps, FakePredictor, exif_with, make_image, sig_doc


def add(mdb, tmp_path, sid="s1", name="a.jpg", **kw):
    photo = kw.pop("photo", None) or make_image(tmp_path / name, exif=kw.pop("exif", None))
    mdb["signalements"].insert_one(sig_doc(sid, photo, **kw))
    return sid


# ---------- pré-validation ----------
def test_pre_valide(mdb, tmp_path):
    add(mdb, tmp_path)
    d = process_signalement(mdb, "s1", FakePredictor(0.9), FakeMaps())
    assert d.statut == PRE_VALIDE and d.raison is None and d.waste_score == 0.9
    assert [e.phase for e in d.etapes] == [1, 2, 4] and all(e.ok for e in d.etapes)
    assert d.gps["adresse"] == "Ekounou, Yaoundé" and d.model_version == "fake-1"
    assert mdb["signalements"].find_one({"_id": "s1"})["statut_pipeline"] == PRE_VALIDE


def test_rejet_pas_d_ordures(mdb, tmp_path):
    add(mdb, tmp_path)
    d = process_signalement(mdb, "s1", FakePredictor(0.2), FakeMaps())
    assert d.statut == REJETE and d.raison == "AUCUNE_ORDURE_DETECTEE" and d.waste_score == 0.2
    assert mdb["signalements"].find_one({"_id": "s1"})["statut_pipeline"] == REJETE


def test_rejet_gps_hors_yaounde_et_maps(mdb, tmp_path):
    add(mdb, tmp_path, "s1", lat=4.05, lon=9.70)
    assert process_signalement(mdb, "s1", FakePredictor(), FakeMaps()).raison == "POSITION_HORS_YAOUNDE"
    add(mdb, tmp_path, "s2", name="b.jpg")
    maps = FakeMaps(MapsResult(ok=False, reason="POSITION_HORS_YAOUNDE", address="Douala"))
    assert process_signalement(mdb, "s2", FakePredictor(), maps).raison == "POSITION_HORS_YAOUNDE"


def test_rejet_exif_incoherent_et_photo_ancienne(mdb, tmp_path):
    add(mdb, tmp_path, "s1", exif=exif_with(3.95, 11.60))                 # photo prise ailleurs
    assert process_signalement(mdb, "s1", FakePredictor(), FakeMaps()).raison == "GPS_INCOHERENT_AVEC_PHOTO"
    add(mdb, tmp_path, "s2", name="b.jpg", exif=exif_with(taken=utcnow() - timedelta(days=10)))
    assert process_signalement(mdb, "s2", FakePredictor(), FakeMaps()).raison == "PHOTO_ANCIENNE"


def test_rejets_photo_et_date(mdb, tmp_path):
    add(mdb, tmp_path, "s1", photo=str(tmp_path / "absente.jpg"))
    assert process_signalement(mdb, "s1", FakePredictor(), FakeMaps()).raison == "IMAGE_ILLISIBLE"
    add(mdb, tmp_path, "s2", name="b.jpg", created=utcnow() + timedelta(days=2))
    assert process_signalement(mdb, "s2", FakePredictor(), FakeMaps()).raison == "DATE_INVALIDE"
    mdb["signalements"].insert_one(sig_doc("s3", ""))
    assert process_signalement(mdb, "s3", FakePredictor(), FakeMaps()).raison == "PHOTO_MANQUANTE"


def test_idempotence_et_force(mdb, tmp_path):
    add(mdb, tmp_path)
    maps = FakeMaps()
    process_signalement(mdb, "s1", FakePredictor(), maps)
    process_signalement(mdb, "s1", FakePredictor(), maps)
    assert maps.calls == 1                                                # pas de retraitement
    d = process_signalement(mdb, "s1", FakePredictor(0.1), maps, force=True)
    assert d.statut == PRE_VALIDE and d.waste_score == 0.9 and maps.calls == 1  # force ne retraite plus
    assert mdb["decisions"].count_documents({}) == 1


def test_signalement_introuvable(mdb):
    with pytest.raises(SignalementIntrouvable):
        process_signalement(mdb, "nope", FakePredictor(), FakeMaps())


def test_decision_ne_ecrase_pas_les_champs_du_dev2(mdb, tmp_path):
    add(mdb, tmp_path)
    process_signalement(mdb, "s1", FakePredictor(), FakeMaps())
    mdb["decisions"].update_one({"signalement_id": "s1"}, {"$set": {"tokens": 10, "zone_id": "Z1", "statut_metier": "valide", "statut_zone": "confirmee"}})
    mdb["signalements"].update_one({"_id": "s1"}, {"$set": {"statut_pipeline": "valide"}})
    process_signalement(mdb, "s1", FakePredictor(0.1), FakeMaps(), force=True)
    d = get_decision(mdb, "s1")
    assert d.tokens == 10 and d.zone_id == "Z1"
    assert d.statut == PRE_VALIDE
    assert mdb["signalements"].find_one({"_id": "s1"})["statut_pipeline"] == "valide"


# ---------- listener ----------
def test_listener_traite_les_nouveaux(mdb, tmp_path):
    for i in range(3):
        add(mdb, tmp_path, f"s{i}", name=f"{i}.jpg", created=utcnow() - timedelta(minutes=10 - i))
    listener = SignalementListener(mdb, FakePredictor(), FakeMaps())
    assert listener.poll_once() == 3
    assert listener.poll_once() == 0                                      # rien de nouveau, rien de retraité
    statuts = {d["_id"]: d["statut_pipeline"] for d in mdb["signalements"].find()}
    assert set(statuts.values()) == {PRE_VALIDE}
    assert mdb["decisions"].count_documents({}) == 3


def test_listener_ordre_chronologique_et_limite(mdb, tmp_path):
    add(mdb, tmp_path, "recent", name="r.jpg", created=utcnow())
    add(mdb, tmp_path, "ancien", name="a.jpg", created=utcnow() - timedelta(hours=1))
    listener = SignalementListener(mdb, FakePredictor(), FakeMaps())
    assert listener.poll_once(limit=1) == 1
    assert mdb["signalements"].find_one({"_id": "ancien"})["statut_pipeline"] == PRE_VALIDE
    assert mdb["signalements"].find_one({"_id": "recent"})["statut_pipeline"] == "nouveau"


class Exploding(FakePredictor):
    def predict_score(self, image):
        raise RuntimeError("panne du modèle")


def test_listener_erreurs_puis_abandon(mdb, tmp_path):
    add(mdb, tmp_path)
    listener = SignalementListener(mdb, Exploding(), FakeMaps())
    for _ in range(get_settings().MAX_ATTEMPTS):
        listener.poll_once()
    doc = mdb["signalements"].find_one({"_id": "s1"})
    assert doc["statut_pipeline"] == "erreur" and doc["attempts"] == get_settings().MAX_ATTEMPTS
    assert doc["derniere_erreur"] == "RuntimeError"
    assert listener.poll_once() == 0                                      # n'est plus réessayé


def test_listener_libere_les_reservations_abandonnees(mdb, tmp_path):
    add(mdb, tmp_path, statut_pipeline="en_cours_dev1", claimed_at=utcnow() - timedelta(hours=1))
    listener = SignalementListener(mdb, FakePredictor(), FakeMaps())
    assert listener.release_stale_claims() == 1
    assert listener.poll_once() == 1


# ---------- API ----------
@pytest.fixture
def client(mdb, api_headers):
    from app.main import app
    with TestClient(app, headers=api_headers) as c:
        yield c


def test_api_health_et_root(client):
    assert client.get("/").json()["docs"] == "/docs"
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["model"]["backend"] == "MockPredictor"


def test_api_push_puis_lecture_decision(client, tmp_path):
    photo = make_image(tmp_path / "p.jpg")
    body = {"signalement_id": "api1", "user_id": "u1", "photo_url": photo, "latitude": 3.848, "longitude": 11.502}
    r = client.post("/v1/signalements/pre-validate", json=body)
    assert r.status_code == 200 and r.json()["statut"] == PRE_VALIDE
    assert client.get("/v1/signalements/api1/decision").json()["statut"] == PRE_VALIDE
    assert client.post("/v1/signalements/pre-validate", json=body).json()["statut"] == PRE_VALIDE   # idempotent


def test_api_validation_et_404(client):
    bad = {"signalement_id": "x", "photo_url": "p", "latitude": 123, "longitude": 11}
    assert client.post("/v1/signalements/pre-validate", json=bad).status_code == 422
    assert client.post("/v1/signalements/inconnu/pre-validate").status_code == 404
    assert client.get("/v1/signalements/inconnu/decision").status_code == 404


def test_api_pull_et_run_once(client, mdb, tmp_path):
    add(mdb, tmp_path, "p1")
    assert client.post("/v1/signalements/p1/pre-validate").json()["statut"] == PRE_VALIDE
    add(mdb, tmp_path, "p2", name="b.jpg")
    assert client.post("/v1/listener/run-once").json() == {"traites": 1}


def test_api_key(monkeypatch, mdb):
    monkeypatch.setenv("API_KEY", "secret")
    get_settings.cache_clear()
    from app.main import app
    with TestClient(app) as c:
        assert c.get("/health").status_code == 200                          # health reste public
        assert c.get("/v1/ml/model-info").status_code == 401
        assert c.get("/v1/ml/model-info", headers={"X-API-Key": "faux"}).status_code == 401
        assert c.get("/v1/ml/model-info", headers={"X-API-Key": "secret"}).status_code == 200


def test_ancienne_reservation_refusee(mdb, tmp_path):
    add(mdb, tmp_path)
    ancienne = reserver_prevalidation(mdb, sig_id="s1")
    assert ancienne is not None
    assert liberer_prevalidation(mdb, ancienne, "TEST")
    nouvelle = reserver_prevalidation(mdb, sig_id="s1")
    assert nouvelle is not None
    assert ancienne["claim_id"] != nouvelle["claim_id"]
    with pytest.raises(ReservationPrevalidationPerdue):
        save_decision(mdb, "s1", PreValidation(statut=PRE_VALIDE),
                      claim_id=ancienne["claim_id"])
    assert mdb["decisions"].count_documents({}) == 0
    assert not liberer_prevalidation(mdb, ancienne, "TEST")
    assert mdb["signalements"].find_one({"_id": "s1"})["claim_id"] == nouvelle["claim_id"]


def test_transaction_annulee_apres_ecriture_decision(mdb, tmp_path, monkeypatch):
    from pymongo.collection import Collection
    add(mdb, tmp_path)
    reservation = reserver_prevalidation(mdb, sig_id="s1")
    original = Collection.update_one

    def panne(self, *args, **kwargs):
        if self.name == "signalements" and kwargs.get("session") is not None:
            # La décision doit déjà exister dans la transaction, avant la panne.
            assert mdb["decisions"].find_one({"signalement_id": "s1"},
                                             session=kwargs["session"]) is not None
            raise RuntimeError("panne injectee")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Collection, "update_one", panne)
    with pytest.raises(RuntimeError, match="panne injectee"):
        save_decision(mdb, "s1", PreValidation(statut=PRE_VALIDE),
                      claim_id=reservation["claim_id"])
    assert mdb["decisions"].count_documents({}) == 0
    doc = mdb["signalements"].find_one({"_id": "s1"})
    assert doc["statut_pipeline"] == "en_cours_dev1"
    assert doc["claim_id"] == reservation["claim_id"]


def test_api_prevalidation_deja_reservee(client, mdb, tmp_path):
    add(mdb, tmp_path)
    assert reserver_prevalidation(mdb, sig_id="s1") is not None
    r = client.post("/v1/signalements/s1/pre-validate?force=true")
    assert r.status_code == 409
    assert r.json()["detail"]["code"] == "PREVALIDATION_INDISPONIBLE"


def test_api_key_non_configuree(client, monkeypatch):
    monkeypatch.setenv("API_KEY", "")
    get_settings.cache_clear()
    r = client.get("/v1/ml/model-info")
    assert r.status_code == 503
    assert r.json()["detail"]["code"] == "AUTH_SERVICE_NON_CONFIGURE"


def test_date_absente_rejetee(mdb, tmp_path):
    add(mdb, tmp_path)
    mdb["signalements"].update_one({"_id": "s1"}, {"$unset": {"date_creation": ""}})
    d = process_signalement(mdb, "s1", FakePredictor(), FakeMaps())
    assert d.statut == REJETE and d.raison == "DATE_INVALIDE"
