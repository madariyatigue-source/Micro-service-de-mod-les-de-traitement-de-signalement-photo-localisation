"""Connexion MongoDB Atlas (pymongo, mode synchrone) et création des index."""
import logging

from pymongo import ASCENDING, MongoClient
from pymongo.database import Database

from .config import get_settings

log = logging.getLogger("oro.db")
_client = None


def get_client() -> MongoClient:
    global _client
    if _client is None:
        s = get_settings()
        _client = MongoClient(s.MONGODB_URI, serverSelectionTimeoutMS=5000, tz_aware=False)
    return _client


def set_client(client) -> None:
    """Injecte un client (tests : mongomock)."""
    global _client
    _client = client


def close_client() -> None:
    global _client
    if _client is not None:
        _client.close()
        _client = None


def get_db() -> Database:
    return get_client()[get_settings().MONGODB_DB]


def ping() -> bool:
    try:
        get_client().admin.command("ping")
        return True
    except Exception as exc:  # noqa: BLE001
        log.warning("MongoDB injoignable : %s", exc)
        return False


def init_indexes(db: Database | None = None) -> None:
    """Index nécessaires. Idempotent : peut être appelé à chaque démarrage."""
    db = db if db is not None else get_db()
    s = get_settings()
    db[s.COL_SIGNALEMENTS].create_index([("statut_pipeline", ASCENDING), ("date_creation", ASCENDING)])
    db[s.COL_SIGNALEMENTS].create_index([("utilisateur_id", ASCENDING), ("date_creation", -1)])  # GET du mobile
    db[s.COL_DECISIONS].create_index("signalement_id", unique=True)
    try:
        # Index géospatial pour les zones (propriété du Dév 2, créé ici pour que la BD soit prête)
        db[s.COL_ZONES].create_index([("location", "2dsphere")])
    except Exception as exc:  # noqa: BLE001
        log.warning("Index 2dsphere non créé : %s", exc)

    # Récupération des zones expirées après 24h
    db[s.COL_ZONES].create_index([
        ("statut", ASCENDING),
        ("date_creation", ASCENDING),
        ("_id", ASCENDING),
    ])

    # Réservation des signalements prévalidés
    db[s.COL_SIGNALEMENTS].create_index([
        ("statut_pipeline", ASCENDING),
        ("date_creation", ASCENDING),
        ("_id", ASCENDING),
    ])

    # Récupération des réservations abandonnées
    db[s.COL_SIGNALEMENTS].create_index([
        ("statut_pipeline", ASCENDING),
        ("dev2_claimed_at", ASCENDING),
    ])

    # Récupération des signalements en attente dans une zone
    db[s.COL_DECISIONS].create_index([
        ("zone_id", ASCENDING),
        ("statut_metier", ASCENDING),
    ])

    # Outbox : recherche des événements disponibles
    db[s.COL_OUTBOX].create_index([
        ("statut", ASCENDING),
        ("prochaine_tentative", ASCENDING),
        ("created_at", ASCENDING),
        ("_id", ASCENDING),
    ])

    # Outbox : récupération des réservations expirées
    db[s.COL_OUTBOX].create_index([
        ("statut", ASCENDING),
        ("claimed_at", ASCENDING),
    ])

    # Réservations expirées de la prévalidation
    db[s.COL_SIGNALEMENTS].create_index([
        ("statut_pipeline", ASCENDING),
        ("claimed_at", ASCENDING),
    ])
