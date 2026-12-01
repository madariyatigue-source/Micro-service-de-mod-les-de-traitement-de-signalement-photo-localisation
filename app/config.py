"""Lecture de la configuration depuis les variables d'environnement et le fichier .env."""
from functools import lru_cache
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # MongoDB Atlas
    MONGODB_URI: str = "mongodb://localhost:27017"
    MONGODB_DB: str = "oro"
    COL_SIGNALEMENTS: str = "signalements"
    COL_DECISIONS: str = "decisions"
    COL_ZONES: str = "zones"
    COL_OUTBOX: str = "outbox"

    # Sécurité
    API_KEY: str = ""
    
    # Authentification des utilisateurs mobiles
    AUTH_JWT_PUBLIC_KEY_FILE: str = ""
    AUTH_JWT_ISSUER: str = ""
    AUTH_JWT_AUDIENCE: str = ""
    AUTH_JWT_USER_CLAIM: str = "sub"

    # Modèle d'image
    MODEL_BACKEND: Literal["mock", "mobilenet", "clip", "fusion"] = "mock"
    FUSION_WEIGHTS: str = "0.6,0.4"          # poids (mobilenet, clip) pour MODEL_BACKEND=fusion
    MODEL_PATH: str = "models/waste_mobilenetv2.pt"
    WASTE_THRESHOLD: float | None = None

    # Stockage des photos : local (développement) ou google_drive (contrat mobile)
    STORAGE_BACKEND: Literal["local", "google_drive"] = "local"
    LOCAL_UPLOAD_DIR: str = "uploads"
    PUBLIC_BASE_URL: str = "http://127.0.0.1:8000"
    GDRIVE_FOLDER_ID: str = ""
    GDRIVE_SERVICE_ACCOUNT_FILE: str = ""    # chemin du JSON du compte de service (Drive partagé requis)
    GDRIVE_SERVICE_ACCOUNT_JSON: str = ""    # ou le contenu JSON dans une variable d'environnement
    GDRIVE_OAUTH_CLIENT_ID: str = ""         # ou identifiants OAuth d'un vrai compte Google
    GDRIVE_OAUTH_CLIENT_SECRET: str = ""
    GDRIVE_OAUTH_REFRESH_TOKEN: str = ""
    GDRIVE_PUBLIC_LINK: bool = True          # "toute personne disposant du lien" peut lire (view_url)
    VALIDATE_ON_UPLOAD: bool = True          # lance la validation juste après la réception

    # Photos
    ALLOW_LOCAL_PHOTOS: bool = False
    MAX_PHOTO_MB: float = 10.0
    MIN_PHOTO_SIDE: int = 64

    # GPS / Maps
    GOOGLE_MAPS_API_KEY: str = ""
    MAPS_OFFLINE: bool = False
    MAPS_STRICT: bool = False
    EXIF_MAX_DISTANCE_M: float = 300.0
    PHOTO_MAX_AGE_H: float = 48.0
    # lat_min, lat_max, lon_min, lon_max : emprise approximative de Yaoundé
    YAOUNDE_BBOX: tuple[float, float, float, float] = (3.75, 3.99, 11.40, 11.65)

    # Listener
    LISTENER_ENABLED: bool = False
    LISTENER_POLL_SECONDS: float = 5.0
    LISTENER_BATCH_SIZE: int = 10
    MAX_ATTEMPTS: int = 3
    CLAIM_TIMEOUT_MINUTES: int = 10

    # Listener Dev 2 - Validation métier
    DEV2_LISTENER_ENABLED: bool = False
    DEV2_POLL_SECONDS: float = 5.0
    DEV2_BATCH_SIZE: int = 10
    DEV2_EXPIRATION_INTERVAL_SECONDS: int = 600

    # Outbox - Communication interservices
    OUTBOX_MAX_ATTEMPTS: int = 10
    OUTBOX_CLAIM_TIMEOUT_MINUTES: int = 5
    OUTBOX_RETRY_BASE_SECONDS: int = 30
    OUTBOX_RETRY_MAX_SECONDS: int = 3600
    OUTBOX_POLL_SECONDS: float = 5.0

    # Communication avec le service Green Tokens
    OUTBOX_ENABLED: bool = False

    GREEN_TOKENS_URL_TEMPLATE: str = ""
    GREEN_TOKENS_SERVICE_TOKEN: str = ""
    GREEN_TOKENS_TIMEOUT_SECONDS: float = 15.0

    @field_validator("WASTE_THRESHOLD", mode="before")
    @classmethod
    def _empty_threshold(cls, v):
        # WASTE_THRESHOLD= (vide dans .env) signifie "utiliser le seuil du checkpoint"
        return None if v in ("", None) else v


@lru_cache
def get_settings() -> Settings:
    return Settings()
