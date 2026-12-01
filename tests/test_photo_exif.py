from contextlib import contextmanager
from datetime import datetime

import pytest

from app.config import get_settings
from app.services import photo as photo_mod
from app.services.photo import PhotoError, load_photo
from tests.conftest import exif_with, make_image


def test_load_local_photo_and_exif(tmp_path):
    p = make_image(tmp_path / "a.jpg", exif=exif_with(3.848, 11.502, datetime(2026, 11, 28, 9, 30)))
    lp = load_photo(p)
    assert lp.image.mode == "RGB" and lp.image.size == (200, 160)
    assert lp.exif.coords == pytest.approx((3.848, 11.502), abs=1e-4)
    assert lp.exif.taken_at == datetime(2026, 11, 28, 9, 30)


def test_photo_without_exif(tmp_path):
    lp = load_photo(make_image(tmp_path / "a.jpg"))
    assert lp.exif.coords is None and lp.exif.taken_at is None


def test_local_path_refused_when_not_allowed(tmp_path, monkeypatch):
    p = make_image(tmp_path / "a.jpg")
    monkeypatch.setenv("ALLOW_LOCAL_PHOTOS", "false")
    get_settings.cache_clear()
    with pytest.raises(PhotoError) as e:
        load_photo(p)
    assert e.value.reason == "IMAGE_ILLISIBLE"


def test_missing_corrupted_small_empty(tmp_path):
    with pytest.raises(PhotoError) as e:
        load_photo(str(tmp_path / "nope.jpg"))
    assert e.value.reason == "IMAGE_ILLISIBLE"
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"ceci n'est pas une image")
    with pytest.raises(PhotoError) as e:
        load_photo(str(bad))
    assert e.value.reason == "IMAGE_ILLISIBLE"
    with pytest.raises(PhotoError) as e:
        load_photo(make_image(tmp_path / "tiny.jpg", size=(30, 30)))
    assert e.value.reason == "IMAGE_TROP_PETITE"
    with pytest.raises(PhotoError) as e:
        load_photo("")
    assert e.value.reason == "PHOTO_MANQUANTE"


def test_too_large(tmp_path, monkeypatch):
    p = make_image(tmp_path / "a.jpg", size=(800, 800))
    monkeypatch.setenv("MAX_PHOTO_MB", "0.001")
    get_settings.cache_clear()
    with pytest.raises(PhotoError) as e:
        load_photo(p)
    assert e.value.reason == "IMAGE_TROP_GRANDE"


class FakeStream:
    def __init__(self, data, status_error=False):
        self.data, self.status_error = data, status_error

    def raise_for_status(self):
        if self.status_error:
            raise RuntimeError("403")

    def iter_bytes(self):
        for i in range(0, len(self.data), 1000):
            yield self.data[i:i + 1000]


def test_http_download(tmp_path, monkeypatch):
    data = open(make_image(tmp_path / "a.jpg"), "rb").read()

    @contextmanager
    def fake_stream(method, url, **kw):
        assert kw["headers"]["User-Agent"]            # un User-Agent est toujours envoyé
        yield FakeStream(data)
    monkeypatch.setattr(photo_mod.httpx, "stream", fake_stream)
    assert load_photo("https://exemple.org/photo.jpg").image.size == (200, 160)


def test_http_error_is_illisible(monkeypatch):
    @contextmanager
    def fake_stream(method, url, **kw):
        yield FakeStream(b"", status_error=True)
    monkeypatch.setattr(photo_mod.httpx, "stream", fake_stream)
    with pytest.raises(PhotoError) as e:
        load_photo("https://exemple.org/interdit.jpg")
    assert e.value.reason == "IMAGE_ILLISIBLE"
