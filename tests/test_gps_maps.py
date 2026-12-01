from datetime import datetime, timedelta

import httpx

from app.config import get_settings
from app.services.exif import ExifInfo
from app.services.geo import haversine_m, in_bbox, valid_coords
from app.services.gps import validate_gps
from app.services.maps import MapsClient, MapsResult
from tests.conftest import FakeMaps, YAOUNDE

NOW = datetime(2026, 11, 28, 12, 0)


def test_haversine():
    assert haversine_m(3.848, 11.502, 3.848, 11.502) == 0
    assert 105 < haversine_m(3.848, 11.502, 3.849, 11.502) < 117     # 0.001° de latitude ≈ 111 m


def test_bbox_and_valid_coords():
    s = get_settings()
    assert in_bbox(*YAOUNDE, s.YAOUNDE_BBOX)
    assert not in_bbox(4.05, 9.70, s.YAOUNDE_BBOX)                   # Douala
    assert valid_coords(3.8, 11.5) and not valid_coords(91, 0) and not valid_coords(float("nan"), 0)


def run(lat=YAOUNDE[0], lon=YAOUNDE[1], exif=None, maps=None, created=NOW):
    return validate_gps(lat, lon, created, exif, maps or FakeMaps())


def test_gps_ok():
    r = run()
    assert r.ok and r.address == "Ekounou, Yaoundé"


def test_gps_rejections():
    assert run(0, 0).reason == "COORDONNEES_INVALIDES"
    assert run(95, 11).reason == "COORDONNEES_INVALIDES"
    assert run(4.05, 9.70).reason == "POSITION_HORS_YAOUNDE"


def test_gps_exif_distance():
    near = ExifInfo(coords=(YAOUNDE[0] + 0.001, YAOUNDE[1]))         # ~111 m
    far = ExifInfo(coords=(YAOUNDE[0] + 0.02, YAOUNDE[1]))           # ~2 km
    assert run(exif=near).ok
    r = run(exif=far)
    assert r.reason == "GPS_INCOHERENT_AVEC_PHOTO" and r.details["distance_exif_m"] > 1000


def test_gps_photo_age():
    assert run(exif=ExifInfo(taken_at=NOW - timedelta(hours=3))).ok
    assert run(exif=ExifInfo(taken_at=NOW - timedelta(hours=72))).reason == "PHOTO_ANCIENNE"
    assert run(exif=ExifInfo(taken_at=NOW + timedelta(hours=5))).reason == "DATE_PHOTO_FUTURE"


def test_gps_maps_rejection():
    maps = FakeMaps(MapsResult(ok=False, reason="POSITION_HORS_YAOUNDE", address="Douala"))
    assert run(maps=maps).reason == "POSITION_HORS_YAOUNDE"


# ---------- MapsClient ----------
class Resp:
    def __init__(self, data):
        self._d = data

    def json(self):
        return self._d

    def raise_for_status(self):
        pass


def test_maps_google_ok_and_cache(monkeypatch):
    monkeypatch.setenv("MAPS_OFFLINE", "false")
    monkeypatch.setenv("GOOGLE_MAPS_API_KEY", "k")
    get_settings.cache_clear()
    calls = []
    monkeypatch.setattr(httpx, "get", lambda *a, **k: calls.append(1) or Resp(
        {"status": "OK", "results": [{"formatted_address": "Ekounou, Yaoundé, Cameroun"}]}))
    c = MapsClient()
    assert c.check(3.848, 11.502).ok
    assert c.check(3.84801, 11.50201).ok          # même point (arrondi à 4 décimales) : servi par le cache
    assert len(calls) == 1


def test_maps_outside_yaounde(monkeypatch):
    monkeypatch.setenv("MAPS_OFFLINE", "false")
    monkeypatch.setenv("GOOGLE_MAPS_API_KEY", "k")
    get_settings.cache_clear()
    monkeypatch.setattr(httpx, "get", lambda *a, **k: Resp(
        {"status": "OK", "results": [{"formatted_address": "Bonanjo, Douala, Cameroun"}]}))
    r = MapsClient().check(3.85, 11.5)
    assert not r.ok and r.reason == "POSITION_HORS_YAOUNDE"


def test_maps_unreachable_fail_open_and_strict(monkeypatch):
    monkeypatch.setenv("MAPS_OFFLINE", "false")
    monkeypatch.setenv("GOOGLE_MAPS_API_KEY", "k")
    get_settings.cache_clear()

    def boom(*a, **k):
        raise httpx.ConnectError("réseau coupé")
    monkeypatch.setattr(httpx, "get", boom)
    r = MapsClient().check(3.85, 11.5)
    assert r.ok and r.checked is False             # on ne pénalise pas le citoyen
    monkeypatch.setenv("MAPS_STRICT", "true")
    get_settings.cache_clear()
    r = MapsClient().check(3.85, 11.5)
    assert not r.ok and r.reason == "MAPS_INDISPONIBLE"


def test_maps_google_denied_is_unavailable(monkeypatch):
    monkeypatch.setenv("MAPS_OFFLINE", "false")
    monkeypatch.setenv("GOOGLE_MAPS_API_KEY", "k")
    get_settings.cache_clear()
    monkeypatch.setattr(httpx, "get", lambda *a, **k: Resp({"status": "REQUEST_DENIED"}))
    assert MapsClient().check(3.85, 11.5).checked is False


def test_maps_nominatim_path(monkeypatch):
    monkeypatch.setenv("MAPS_OFFLINE", "false")
    get_settings.cache_clear()
    monkeypatch.setattr("app.services.maps.time.sleep", lambda s: None)
    monkeypatch.setattr(httpx, "get", lambda *a, **k: Resp({"display_name": "Mfoundi, Centre, Cameroun"}))
    assert MapsClient().check(3.85, 11.5).ok


def test_maps_offline_skips_everything():
    r = MapsClient().check(3.85, 11.5)             # MAPS_OFFLINE=true via conftest
    assert r.ok and r.checked is False
