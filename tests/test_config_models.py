from datetime import datetime, timedelta, timezone

import pytest
from bson import ObjectId

from app.config import Settings, get_settings
from app.models.signalement import (Signalement, SignalementIn, extract_coords, naive_utc, to_object_id)


def test_defaults_and_empty_threshold():
    s = Settings(_env_file=None)
    assert s.WASTE_THRESHOLD is None            # "" dans .env => seuil du checkpoint
    assert s.MODEL_BACKEND == "mock"
    assert s.YAOUNDE_BBOX[0] < s.YAOUNDE_BBOX[1]


def test_env_override(monkeypatch):
    monkeypatch.setenv("WASTE_THRESHOLD", "0.7")
    monkeypatch.setenv("MAPS_STRICT", "true")
    get_settings.cache_clear()
    s = get_settings()
    assert s.WASTE_THRESHOLD == 0.7 and s.MAPS_STRICT is True


def test_extract_coords_variants():
    assert extract_coords({"latitude": 3.8, "longitude": 11.5}) == (3.8, 11.5)
    # GeoJSON : [longitude, latitude]
    assert extract_coords({"location": {"type": "Point", "coordinates": [11.5, 3.8]}}) == (3.8, 11.5)
    assert extract_coords({"localisation": {"coordinates": [11.5, 3.8]}}) == (3.8, 11.5)
    with pytest.raises(ValueError):
        extract_coords({"nom": "x"})


def test_object_id_conversion():
    oid = ObjectId()
    assert to_object_id(str(oid)) == oid
    assert to_object_id("abc") == "abc"
    assert to_object_id(oid) is oid


def test_from_mongo_with_objectid_and_geojson():
    oid = ObjectId()
    s = Signalement.from_mongo({"_id": oid, "user_id": 12, "photo_url": "http://x/y.jpg",
                                "location": {"type": "Point", "coordinates": [11.5, 3.8]},
                                "created_at": datetime(2026, 11, 28, 10, 0)})
    assert s.id == str(oid) and s.user_id == "12" and (s.latitude, s.longitude) == (3.8, 11.5)
    assert s.statut_pipeline == "nouveau" and s.attempts == 0


def test_naive_utc_converts_timezone():
    dt = datetime(2026, 11, 28, 12, 0, tzinfo=timezone(timedelta(hours=1)))
    assert naive_utc(dt) == datetime(2026, 11, 28, 11, 0) and naive_utc(None) is None


def test_signalement_in_to_mongo_geojson_order():
    doc = SignalementIn(signalement_id="s1", photo_url="p", latitude=3.8, longitude=11.5).to_mongo()
    assert doc["location"]["coordinates"] == [11.5, 3.8]
    assert doc["statut_pipeline"] == "nouveau" and doc["_id"] == "s1"
