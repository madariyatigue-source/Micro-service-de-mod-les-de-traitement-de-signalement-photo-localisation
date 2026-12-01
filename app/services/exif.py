"""Lecture des métadonnées EXIF d'une photo (position et date de prise de vue)."""
from dataclasses import dataclass
from datetime import datetime

from PIL import Image


@dataclass
class ExifInfo:
    coords: tuple[float, float] | None = None   # (latitude, longitude)
    taken_at: datetime | None = None


def _dms_to_deg(values, ref) -> float:
    d, m, s = (float(x) for x in values)
    deg = d + m / 60 + s / 3600
    return -deg if ref in ("S", "W") else deg


def read_exif(img: Image.Image) -> ExifInfo:
    """Ne lève jamais d'exception : une photo sans EXIF renvoie un ExifInfo vide."""
    info = ExifInfo()
    try:
        exif = img.getexif()
        gps = exif.get_ifd(0x8825)
        if gps and 2 in gps and 4 in gps:
            info.coords = (_dms_to_deg(gps[2], gps.get(1, "N")), _dms_to_deg(gps[4], gps.get(3, "E")))
        raw = exif.get_ifd(0x8769).get(36867) or exif.get(306)
        if raw:
            info.taken_at = datetime.strptime(str(raw), "%Y:%m:%d %H:%M:%S")
    except Exception:  # noqa: BLE001
        pass
    return info
