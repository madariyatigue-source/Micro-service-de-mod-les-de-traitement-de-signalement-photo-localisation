from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum

from app.services.parametres import DELAI_ATTENTE


class StatutZone(str, Enum):
    EN_ATTENTE = "en_attente"
    CONFIRMEE = "confirmee"
    DEJA_SIGNALEE = "deja_signalee"
    FAIBLE_CONFIANCE = "faible_confiance"


@dataclass
class Zone:
    id: str
    latitude: float
    longitude: float

    statut: StatutZone = StatutZone.EN_ATTENTE
    nb_valides: int = 0

    utilisateurs_distincts: list[str] = field(
        default_factory=list
    )

    date_creation: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    date_modification: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    @property
    def date_expiration(self) -> datetime:
        return self.date_creation + DELAI_ATTENTE

    @property
    def location(self) -> dict:
        return {
            "type": "Point",
            "coordinates": [
                self.longitude,
                self.latitude
            ]
        }
