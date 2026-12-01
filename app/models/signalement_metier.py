"""Modèle métier d'un signalement : zones, délai de 24h, tokens.

Distinct du modèle Pydantic de la réception (app/models/signalement.py),
qui décrit le document MongoDB. La conversion se fait dans
app/adapters/signalement_adapter.py.
"""
from dataclasses import dataclass
from datetime import datetime
from enum import Enum


class StatutSignalement(str, Enum):
    EN_ATTENTE = "en_attente"
    VALIDE = "valide"
    NON_VALIDE = "non_valide"


@dataclass
class SignalementMetier:
    id: str
    utilisateur_id: str
    image_url: str
    latitude: float
    longitude: float
    date_creation: datetime        # obligatoire : date de réception côté serveur

    statut: StatutSignalement = StatutSignalement.EN_ATTENTE
    raison_rejet: str | None = None
    zone_id: str | None = None
    tokens: int = 0
