"""Persistance MongoDB des zones géographiques ORO."""

from datetime import datetime

from pymongo.client_session import ClientSession
from pymongo.collection import Collection

from app.config import get_settings
from app.db import get_db
from app.models.zone import Zone, StatutZone

from app.services.parametres import (
    RAYON_ZONE_M,
    DELAI_ATTENTE,
)

from app.services.temps import normaliser_utc

from app.services.zones import (
    RAYON_TERRE_M,
    distance_m,
    valider_coordonnees,
)


def _collection() -> Collection:
    """Retourne la collection MongoDB des zones."""

    return get_db()[get_settings().COL_ZONES]


def vers_document(zone: Zone) -> dict:
    """Convertit une zone métier en document MongoDB."""

    valider_coordonnees(
        zone.latitude,
        zone.longitude,
    )

    return {
        "_id": zone.id,
        "latitude": zone.latitude,
        "longitude": zone.longitude,
        "location": zone.location,
        "statut": zone.statut.value,
        "nb_valides": zone.nb_valides,
        "utilisateurs_distincts": list(
            zone.utilisateurs_distincts
        ),
        "date_creation": normaliser_utc(
            zone.date_creation
        ),
        "date_modification": normaliser_utc(
            zone.date_modification
        ),
    }


def depuis_document(doc: dict) -> Zone:
    """Reconstruit une zone depuis un document MongoDB."""

    return Zone(
        id=str(doc["_id"]),
        latitude=doc["latitude"],
        longitude=doc["longitude"],
        statut=StatutZone(doc["statut"]),
        nb_valides=doc["nb_valides"],
        utilisateurs_distincts=list(
            doc["utilisateurs_distincts"]
        ),
        date_creation=normaliser_utc(
            doc["date_creation"]
        ),
        date_modification=normaliser_utc(
            doc["date_modification"]
        ),
    )


def recuperer_zone(
    zone_id: str,
    session: ClientSession | None = None,
) -> Zone | None:
    """Récupère une zone par son identifiant."""

    doc = _collection().find_one(
        {"_id": zone_id},
        session=session,
    )

    if doc is None:
        return None

    return depuis_document(doc)


def rechercher_zone_proche(
    latitude: float,
    longitude: float,
    rayon_m: float = RAYON_ZONE_M,
    session: ClientSession | None = None,
) -> Zone | None:
    """Recherche la zone la plus proche dans le rayon."""

    valider_coordonnees(latitude, longitude)

    if not 0 < rayon_m < float("inf"):
        raise ValueError("Rayon invalide")

    requete = {
        "location": {
            "$geoWithin": {
                "$centerSphere": [
                    [longitude, latitude],
                    rayon_m / RAYON_TERRE_M,
                ]
            }
        }
    }

    documents = _collection().find(
        requete,
        session=session,
    )

    meilleure_zone = None
    meilleure_cle = (float("inf"), "")

    for doc in documents:
        zone = depuis_document(doc)

        distance = distance_m(
            latitude,
            longitude,
            zone.latitude,
            zone.longitude,
        )

        cle = (distance, zone.id)

        if distance <= rayon_m and cle < meilleure_cle:
            meilleure_zone = zone
            meilleure_cle = cle

    return meilleure_zone


def sauvegarder_zone(
    zone: Zone,
    session: ClientSession | None = None,
) -> None:
    """Crée ou met à jour une zone dans MongoDB."""

    document = vers_document(zone)
    zone_id = document.pop("_id")

    _collection().update_one(
        {"_id": zone_id},
        {"$set": document},
        upsert=True,
        session=session,
    )


def recuperer_zones_expirees(
    maintenant: datetime,
    session: ClientSession | None = None,
) -> list[Zone]:
    """Récupère les zones en attente arrivées à échéance."""

    maintenant = normaliser_utc(maintenant)

    date_limite = maintenant - DELAI_ATTENTE

    requete = {
        "statut": StatutZone.EN_ATTENTE.value,
        "date_creation": {
            "$lte": date_limite
        },
    }

    documents = _collection().find(
        requete,
        session=session,
    ).sort([
        ("date_creation", 1),
        ("_id", 1),
    ])

    return [
        depuis_document(doc)
        for doc in documents
    ]
