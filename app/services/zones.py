from math import asin, cos, radians, sin, sqrt

from app.models.zone import Zone
from app.services.parametres import RAYON_ZONE_M


RAYON_TERRE_M = 6_371_000


def valider_coordonnees(
    latitude: float,
    longitude: float
) -> None:
    """Vérifie la validité des coordonnées géographiques."""

    if not -90 <= latitude <= 90:
        raise ValueError("Latitude invalide")

    if not -180 <= longitude <= 180:
        raise ValueError("Longitude invalide")


def distance_m(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float
) -> float:
    """Calcule la distance en mètres avec Haversine."""

    valider_coordonnees(lat1, lon1)
    valider_coordonnees(lat2, lon2)

    p1, p2 = radians(lat1), radians(lat2)

    dp = p2 - p1
    dl = radians(lon2 - lon1)

    a = (
        sin(dp / 2) ** 2
        + cos(p1) * cos(p2) * sin(dl / 2) ** 2
    )

    # Protection contre les erreurs d'arrondi
    a = max(0.0, min(1.0, a))

    return 2 * RAYON_TERRE_M * asin(sqrt(a))


def trouver_zone(
    lat: float,
    lon: float,
    zones: list[Zone],
    rayon_m: float = RAYON_ZONE_M
) -> Zone | None:
    """Retourne la zone la plus proche dans le rayon."""

    valider_coordonnees(lat, lon)

    if not 0 < rayon_m < float("inf"):
        raise ValueError("Le rayon doit être positif et fini")

    zone_proche = None
    distance_min = float("inf")

    for zone in zones:

        distance = distance_m(
            lat,
            lon,
            zone.latitude,
            zone.longitude
        )

        if distance <= rayon_m and distance < distance_min:
            distance_min = distance
            zone_proche = zone

    return zone_proche
