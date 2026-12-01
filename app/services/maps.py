"""Vérification d'une position via une API de cartographie (Google Maps si clé, sinon OpenStreetMap)."""
import logging
import threading
import time
from dataclasses import dataclass

import httpx

from ..config import Settings, get_settings

log = logging.getLogger("oro.maps")
KEYWORDS = ("yaound", "mfoundi")  # présents dans l'adresse d'un point situé à Yaoundé
NOMINATIM_MIN_INTERVAL = 1.1      # règle d'usage de Nominatim : 1 requête/seconde maximum


@dataclass
class MapsResult:
    ok: bool
    reason: str | None = None
    address: str | None = None
    checked: bool = True   # False si Maps n'a pas pu être consulté


class MapsClient:
    def __init__(self, settings: Settings | None = None):
        self.s = settings or get_settings()
        self._cache: dict[tuple[float, float], str] = {}
        self._lock = threading.Lock()
        self._last_call = 0.0

    def _reverse_google(self, lat: float, lon: float) -> str | None:
        r = httpx.get("https://maps.googleapis.com/maps/api/geocode/json",
                      params={"latlng": f"{lat},{lon}", "key": self.s.GOOGLE_MAPS_API_KEY, "language": "fr"},
                      timeout=8)
        data = r.json()
        status = data.get("status")
        if status == "OK":
            return data["results"][0]["formatted_address"]
        if status == "ZERO_RESULTS":
            return ""
        log.warning("Google Geocoding : statut %s", status)
        return None  # REQUEST_DENIED, OVER_QUERY_LIMIT... -> service indisponible

    def _reverse_nominatim(self, lat: float, lon: float) -> str | None:
        with self._lock:
            wait = NOMINATIM_MIN_INTERVAL - (time.monotonic() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.monotonic()
        r = httpx.get("https://nominatim.openstreetmap.org/reverse",
                      params={"lat": lat, "lon": lon, "format": "jsonv2", "accept-language": "fr"},
                      headers={"User-Agent": "ORO-validation-service/1.0 (projet universitaire)"}, timeout=8)
        r.raise_for_status()
        return r.json().get("display_name", "")

    def reverse(self, lat: float, lon: float) -> str | None:
        """Adresse du point, '' si aucune adresse trouvée, None si le service est injoignable."""
        key = (round(lat, 4), round(lon, 4))   # ~11 m : évite les appels répétés
        if key in self._cache:
            return self._cache[key]
        try:
            addr = (self._reverse_google(lat, lon) if self.s.GOOGLE_MAPS_API_KEY
                    else self._reverse_nominatim(lat, lon))
        except Exception as exc:  # noqa: BLE001
            log.warning("API Maps injoignable : %s", exc)
            return None
        if addr is not None:
            self._cache[key] = addr
        return addr

    def check(self, lat: float, lon: float) -> MapsResult:
        if self.s.MAPS_OFFLINE:
            return MapsResult(ok=True, checked=False)
        addr = self.reverse(lat, lon)
        if addr is None:
            if self.s.MAPS_STRICT:
                return MapsResult(ok=False, reason="MAPS_INDISPONIBLE", checked=False)
            return MapsResult(ok=True, checked=False)   # on ne pénalise pas le citoyen
        if not any(k in addr.lower() for k in KEYWORDS):
            return MapsResult(ok=False, reason="POSITION_HORS_YAOUNDE", address=addr)
        return MapsResult(ok=True, address=addr)
