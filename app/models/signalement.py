"""Modèle d'un signalement (collection `signalements`, alimentée par ORO).

Contrat de la collection (champs lus par le microservice) :
  _id, utilisateur_id, date_creation, image {provider, file_id, view_url}, statut, green_token_attribue,
  latitude + longitude   OU   location = {"type": "Point", "coordinates": [longitude, latitude]}
(anciens noms toujours lus : user_id, created_at, photo_url)
Attention : GeoJSON stocke [LONGITUDE, latitude] (l'inverse de l'habitude).
"""
from datetime import datetime, timezone

from bson import ObjectId
from bson.errors import InvalidId
from pydantic import BaseModel, Field


def utcnow() -> datetime:
    """Date UTC sans fuseau (format retourné par pymongo)."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def naive_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def to_object_id(value):
    """'65f0...' (24 hex) -> ObjectId ; sinon la valeur est gardée telle quelle (identifiant texte)."""
    if isinstance(value, ObjectId):
        return value
    try:
        return ObjectId(str(value))
    except (InvalidId, TypeError):
        return value


def extract_coords(doc: dict) -> tuple[float, float]:
    """(latitude, longitude) depuis latitude/longitude ou un champ GeoJSON."""
    if doc.get("latitude") is not None and doc.get("longitude") is not None:
        return float(doc["latitude"]), float(doc["longitude"])
    for key in ("location", "localisation"):
        geo = doc.get(key)
        if isinstance(geo, dict) and geo.get("coordinates"):
            lon, lat = geo["coordinates"][:2]
            return float(lat), float(lon)
    raise ValueError("coordonnées absentes du signalement")


class Signalement(BaseModel):
    id: str
    user_id: str | None = None
    photo_url: str = ""
    image: dict | None = None            # {"provider", "file_id", "view_url"} (contrat mobile)
    latitude: float
    longitude: float
    created_at: datetime
    statut_pipeline: str = "nouveau"
    attempts: int = 0
    ia_embarquee: dict | None = None     # pré-analyse du téléphone : informative, jamais fiable (falsifiable)

    @classmethod
    def from_mongo(cls, doc: dict) -> "Signalement":
        """Lit les noms de champs du contrat mobile (utilisateur_id, date_creation, image) et les anciens (user_id, created_at, photo_url)."""
        date = doc.get("date_creation")
        if date is None:
            date = doc.get("created_at")
        if not isinstance(date, datetime):
            raise ValueError("Date de réception absente ou invalide")

        lat, lon = extract_coords(doc)
        user = doc.get("utilisateur_id", doc.get("user_id"))
        return cls(
            id=str(doc["_id"]),
            user_id=None if user is None else str(user),
            photo_url=doc.get("photo_url") or "",
            image=doc.get("image"),
            latitude=lat,
            longitude=lon,
            created_at=naive_utc(date),
            statut_pipeline=doc.get("statut_pipeline", "nouveau"),
            attempts=int(doc.get("attempts", 0)),
            ia_embarquee=doc.get("ia_embarquee"),
        )


class SignalementIn(BaseModel):
    """Corps JSON de la route interne /v1/signalements/pre-validate (pas celle du mobile)."""
    signalement_id: str
    user_id: str | None = None
    photo_url: str
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    created_at: datetime | None = None  # Compatibilité API uniquement

    def to_mongo(self) -> dict:
        return {
            "_id": to_object_id(self.signalement_id),
            "utilisateur_id": self.user_id,
            "photo_url": self.photo_url,
            "latitude": self.latitude,
            "longitude": self.longitude,
            "location": {"type": "Point", "coordinates": [self.longitude, self.latitude]},
            "date_creation": utcnow(),  # Date imposée par le serveur
            "statut": "EN_TRAITEMENT",
            "green_token_attribue": False,
            "statut_pipeline": "nouveau",
            "attempts": 0,
        }
