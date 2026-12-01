"""Phase 4 - Validation GPS : coordonnées, cohérence avec la photo (EXIF), ancienneté, API Maps."""
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from ..config import Settings, get_settings
from .exif import ExifInfo
from .geo import haversine_m, in_bbox, valid_coords
from .maps import MapsClient


@dataclass
class GpsResult:
    ok: bool
    reason: str | None = None
    address: str | None = None
    details: dict = field(default_factory=dict)


def validate_gps(lat: float, lon: float, created_at: datetime, exif: ExifInfo | None,
                 maps: MapsClient, settings: Settings | None = None) -> GpsResult:
    s = settings or get_settings()
    exif = exif or ExifInfo()
    details: dict = {"exif_coords": exif.coords is not None, "exif_date": exif.taken_at is not None}

    # 1. coordonnées plausibles
    if not valid_coords(lat, lon) or (lat == 0 and lon == 0):
        return GpsResult(False, "COORDONNEES_INVALIDES", details=details)
    # 2. emprise de Yaoundé
    if not in_bbox(lat, lon, s.YAOUNDE_BBOX):
        return GpsResult(False, "POSITION_HORS_YAOUNDE", details=details)
    # 3. cohérence avec la position enregistrée dans la photo
    if exif.coords:
        dist = haversine_m(lat, lon, *exif.coords)
        details["distance_exif_m"] = round(dist, 1)
        if dist > s.EXIF_MAX_DISTANCE_M:
            return GpsResult(False, "GPS_INCOHERENT_AVEC_PHOTO", details=details)
    # 4. ancienneté de la photo
    if exif.taken_at:
        age = created_at - exif.taken_at
        details["photo_age_h"] = round(age.total_seconds() / 3600, 1)
        if age > timedelta(hours=s.PHOTO_MAX_AGE_H):
            return GpsResult(False, "PHOTO_ANCIENNE", details=details)
        if age < -timedelta(hours=1):
            return GpsResult(False, "DATE_PHOTO_FUTURE", details=details)
    # 5. API Maps
    res = maps.check(lat, lon)
    details["maps_verifie"] = res.checked
    if not res.ok:
        return GpsResult(False, res.reason, res.address, details)
    return GpsResult(True, None, res.address, details)
