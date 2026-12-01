"""Chargement sécurisé d'une photo (URL http(s) ou fichier local) avec limites de taille."""
import io
from dataclasses import dataclass
from urllib.parse import urlparse

import httpx
from PIL import Image, ImageOps

from ..config import Settings, get_settings
from .exif import ExifInfo, read_exif

Image.MAX_IMAGE_PIXELS = 50_000_000  # protection contre les images "bombes"
USER_AGENT = "ORO-validation-service/1.0 (projet universitaire)"


class PhotoError(Exception):
    """Photo inutilisable. `reason` est le code de rejet renvoyé à ORO."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}")
        self.reason, self.detail = reason, detail


@dataclass
class LoadedPhoto:
    image: Image.Image
    exif: ExifInfo


def _fetch_bytes(source: str, s: Settings) -> bytes:
    limit = int(s.MAX_PHOTO_MB * 1024 * 1024)
    parsed = urlparse(source)
    if parsed.scheme in ("http", "https"):
        try:
            with httpx.stream("GET", source, timeout=15, follow_redirects=True,
                              headers={"User-Agent": USER_AGENT}) as r:
                r.raise_for_status()
                data = bytearray()
                for chunk in r.iter_bytes():
                    data += chunk
                    if len(data) > limit:
                        raise PhotoError("IMAGE_TROP_GRANDE", f"> {s.MAX_PHOTO_MB} Mo")
                return bytes(data)
        except PhotoError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise PhotoError("IMAGE_ILLISIBLE", f"téléchargement impossible ({exc})") from exc
    if not s.ALLOW_LOCAL_PHOTOS:
        raise PhotoError("IMAGE_ILLISIBLE", "chemin local non autorisé (ALLOW_LOCAL_PHOTOS=false)")
    try:
        with open(source, "rb") as f:
            data = f.read(limit + 1)
    except OSError as exc:
        raise PhotoError("IMAGE_ILLISIBLE", f"fichier introuvable ({exc})") from exc
    if len(data) > limit:
        raise PhotoError("IMAGE_TROP_GRANDE", f"> {s.MAX_PHOTO_MB} Mo")
    return data


def load_photo(source: str, settings: Settings | None = None) -> LoadedPhoto:
    s = settings or get_settings()
    if not source:
        raise PhotoError("PHOTO_MANQUANTE")
    return decode_photo(_fetch_bytes(source, s), s)


def decode_photo(data: bytes, settings: Settings | None = None) -> LoadedPhoto:
    """Décode une photo déjà en mémoire (téléversement mobile, lecture depuis le stockage)."""
    s = settings or get_settings()
    if len(data) > int(s.MAX_PHOTO_MB * 1024 * 1024):
        raise PhotoError("IMAGE_TROP_GRANDE", f"> {s.MAX_PHOTO_MB} Mo")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception as exc:  # noqa: BLE001
        raise PhotoError("IMAGE_ILLISIBLE", f"format non reconnu ({exc})") from exc
    exif = read_exif(img)                  # lu avant la rotation (qui supprime l'EXIF)
    img = ImageOps.exif_transpose(img).convert("RGB")
    if min(img.size) < s.MIN_PHOTO_SIDE:
        raise PhotoError("IMAGE_TROP_PETITE", f"{img.size[0]}x{img.size[1]}")
    return LoadedPhoto(image=img, exif=exif)
