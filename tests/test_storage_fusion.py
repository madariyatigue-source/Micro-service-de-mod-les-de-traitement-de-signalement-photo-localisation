import pytest
from PIL import Image

from app.config import Settings, get_settings
from app.ml.predictor import FusionPredictor, parse_weights
from app.services.storage import GoogleDriveStorage, LocalStorage, StorageError, build_storage
from app.workers.listeners.signalement_listener import SignalementListener
from tests.conftest import FakeMaps, FakePredictor, sig_doc
from tests.test_mobile_routes import jpeg


# ---------- stockage local ----------
def test_local_storage_roundtrip_and_delete():
    st = LocalStorage()
    img = st.save(jpeg(), "x.jpg")
    assert img["provider"] == "local" and img["view_url"].endswith("/uploads/" + img["file_id"])
    assert st.read(img) == jpeg()
    st.delete(img)
    with pytest.raises(StorageError):
        st.read(img)


def test_local_storage_blocks_path_traversal_and_foreign_provider():
    st = LocalStorage()
    with pytest.raises(StorageError):
        st.read({"provider": "local", "file_id": "../../../etc/passwd"})
    with pytest.raises(StorageError, match="google_drive"):
        st.read({"provider": "google_drive", "file_id": "abc"})


def test_build_storage_selects_backend(monkeypatch):
    assert isinstance(build_storage(), LocalStorage)
    monkeypatch.setenv("STORAGE_BACKEND", "google_drive")
    monkeypatch.setenv("GDRIVE_FOLDER_ID", "")
    get_settings.cache_clear()
    with pytest.raises(StorageError, match="GDRIVE_FOLDER_ID"):          # échec franc au démarrage
        build_storage()


# ---------- Google Drive (service simulé : jamais testé contre le vrai Drive) ----------
def drive_settings(**kw):
    base = dict(STORAGE_BACKEND="google_drive", GDRIVE_FOLDER_ID="folder1", GDRIVE_OAUTH_CLIENT_ID="id",
                GDRIVE_OAUTH_CLIENT_SECRET="secret", GDRIVE_OAUTH_REFRESH_TOKEN="tok",
                GDRIVE_SERVICE_ACCOUNT_FILE="", GDRIVE_SERVICE_ACCOUNT_JSON="",
                GDRIVE_PUBLIC_LINK=True)
    return Settings(_env_file=None, **{**base, **kw})


class Exec:
    def __init__(self, value=None, boom=False):
        self.value, self.boom = value, boom

    def execute(self):
        if self.boom:
            raise RuntimeError("quota dépassé")
        return self.value


class FakeFiles:
    def __init__(self, calls, boom=False):
        self.calls, self.boom = calls, boom

    def create(self, **kw):
        self.calls.append(("create", kw))
        return Exec({"id": "FILE123"}, self.boom)

    def delete(self, **kw):
        self.calls.append(("delete", kw))
        return Exec({})

    def get_media(self, **kw):
        self.calls.append(("get_media", kw))
        return object()


class FakePerms:
    def __init__(self, calls):
        self.calls = calls

    def create(self, **kw):
        self.calls.append(("permission", kw))
        return Exec({})


class FakeService:
    def __init__(self, boom=False):
        self.calls = []
        self._files, self._perms = FakeFiles(self.calls, boom), FakePerms(self.calls)

    def files(self):
        return self._files

    def permissions(self):
        return self._perms


def drive_with(service, **kw):
    d = GoogleDriveStorage(drive_settings(**kw))
    d._service = lambda: service
    return d


def test_drive_requires_folder_and_credentials():
    with pytest.raises(StorageError, match="FOLDER"):
        GoogleDriveStorage(drive_settings(GDRIVE_FOLDER_ID=""))
    with pytest.raises(StorageError, match="identifiants"):
        GoogleDriveStorage(drive_settings(GDRIVE_OAUTH_REFRESH_TOKEN=""))


def test_drive_save_returns_contract_format_and_shares_link():
    svc = FakeService()
    img = drive_with(svc).save(jpeg(), "a.jpg")
    assert img == {"provider": "google_drive", "file_id": "FILE123",
                   "view_url": "https://drive.google.com/file/d/FILE123/view"}
    create = dict(svc.calls)["create"]
    assert create["body"]["parents"] == ["folder1"] and create["supportsAllDrives"] is True
    assert [c[0] for c in svc.calls] == ["create", "permission"]


def test_drive_private_mode_and_failure():
    svc = FakeService()
    drive_with(svc, GDRIVE_PUBLIC_LINK=False).save(jpeg(), "a.jpg")
    assert [c[0] for c in svc.calls] == ["create"]                        # pas de partage public
    with pytest.raises(StorageError, match="téléversement"):
        drive_with(FakeService(boom=True)).save(jpeg(), "a.jpg")


def test_drive_read_and_provider_check(monkeypatch):
    import googleapiclient.http as gh

    class FakeDownload:
        def __init__(self, buf, req):
            self.buf = buf

        def next_chunk(self):
            self.buf.write(b"octets-de-la-photo")
            return None, True
    monkeypatch.setattr(gh, "MediaIoBaseDownload", FakeDownload)
    d = drive_with(FakeService())
    assert d.read({"provider": "google_drive", "file_id": "F"}) == b"octets-de-la-photo"
    with pytest.raises(StorageError):
        d.read({"provider": "local", "file_id": "F"})


# ---------- validation depuis le stockage + listener ----------
def test_intake_reads_photo_from_storage(mdb):
    st = LocalStorage()
    image = st.save(jpeg(), "a.jpg")
    mdb["signalements"].insert_one(sig_doc("s1", "", image=image))
    listener = SignalementListener(mdb, FakePredictor(0.9), FakeMaps(), storage=st)
    assert listener.process_id("s1") is True
    assert mdb["decisions"].find_one({"signalement_id": "s1"})["statut"] == "pre_valide"


def test_process_id_is_atomic_second_call_does_nothing(mdb):
    st = LocalStorage()
    mdb["signalements"].insert_one(sig_doc("s1", "", image=st.save(jpeg(), "a.jpg")))
    listener = SignalementListener(mdb, FakePredictor(0.9), FakeMaps(), storage=st)
    assert listener.process_id("s1") is True
    assert listener.process_id("s1") is False                             # déjà pris : pas de double traitement
    assert mdb["decisions"].count_documents({}) == 1


def test_storage_outage_is_retried_not_rejected(mdb):
    mdb["signalements"].insert_one(sig_doc("s1", "", image={"provider": "google_drive", "file_id": "F"}))
    listener = SignalementListener(mdb, FakePredictor(0.9), FakeMaps(), storage=LocalStorage())
    assert listener.process_id("s1") is False
    doc = mdb["signalements"].find_one({"_id": "s1"})
    assert doc["statut_pipeline"] == "nouveau"
    assert doc["derniere_erreur"] == "StorageError"
    assert doc["attempts"] == 1
    assert "claim_id" not in doc and "claimed_at" not in doc
    assert mdb["decisions"].count_documents({}) == 0                      # le citoyen n'est pas pénalisé


def test_storage_recovers_after_temporary_outage(mdb, monkeypatch):
    """Une panne transitoire ne doit ni rejeter ni dupliquer le signalement."""
    st = LocalStorage()
    image = st.save(jpeg(), "recovery.jpg")
    mdb["signalements"].insert_one(sig_doc("s1", "", image=image))
    read_original = st.read

    def panne(_image):
        raise StorageError("panne simulée du stockage")

    listener = SignalementListener(mdb, FakePredictor(0.9), FakeMaps(), storage=st)
    monkeypatch.setattr(st, "read", panne)
    assert listener.process_id("s1") is False
    doc = mdb["signalements"].find_one({"_id": "s1"})
    assert doc["statut_pipeline"] == "nouveau"
    assert doc["derniere_erreur"] == "StorageError"
    assert doc["attempts"] == 1
    assert doc["image"] == image
    assert mdb["decisions"].count_documents({}) == 0

    monkeypatch.setattr(st, "read", read_original)
    assert listener.process_id("s1") is True
    doc = mdb["signalements"].find_one({"_id": "s1"})
    assert doc["statut_pipeline"] == "pre_valide"
    assert doc["attempts"] == 2
    assert "derniere_erreur" not in doc
    assert "claim_id" not in doc and "claimed_at" not in doc
    assert doc["image"] == image
    assert mdb["decisions"].count_documents({}) == 1
    assert mdb["decisions"].find_one({"signalement_id": "s1"})["statut"] == "pre_valide"
    assert listener.process_id("s1") is False


# ---------- fusion de modèles ----------
def test_fusion_weighted_mean_and_threshold():
    img = Image.new("RGB", (80, 80))
    f = FusionPredictor([FakePredictor(0.9), FakePredictor(0.3)], weights=[3, 1], threshold=0.6)
    assert f.weights == [0.75, 0.25]
    assert f.predict_score(img) == pytest.approx(0.75)
    assert f.predict(img).is_waste
    assert not FusionPredictor([FakePredictor(0.9), FakePredictor(0.3)], threshold=0.7).predict(img).is_waste  # moyenne 0.6
    assert f.version == "fusion[fake-1+fake-1]" and len(f.info()["composants"]) == 2


def test_fusion_rejects_invalid_configuration():
    with pytest.raises(ValueError):
        FusionPredictor([])
    with pytest.raises(ValueError):
        FusionPredictor([FakePredictor()], weights=[1, 2])
    with pytest.raises(ValueError):
        FusionPredictor([FakePredictor()], weights=[-1])
    assert parse_weights("0.6,0.4", 2) == [0.6, 0.4]
    with pytest.raises(ValueError):
        parse_weights("0.6", 2)
    with pytest.raises(ValueError):
        parse_weights("a,b", 2)
