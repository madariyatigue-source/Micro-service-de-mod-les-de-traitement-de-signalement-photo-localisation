"""Décision de pré-validation (collection `decisions`), écrite par le Dév 1.

Un document par signalement. Le Dév 1 écrit : statut, raison, waste_score, model_version, gps, etapes.
Le Dév 2 complète : zone_id, tokens, statut final. Les champs du Dév 2 ne sont jamais écrasés par le Dév 1.
"""
from dataclasses import dataclass
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from app.models.signalement_metier import StatutSignalement
from app.models.zone import StatutZone

PRE_VALIDE = "pre_valide"   # images + GPS OK -> à traiter par le Dév 2 (zones, temps, tokens)
REJETE = "rejete"           # rejeté par le Dév 1 : le traitement s'arrête


class Etape(BaseModel):
    phase: int
    nom: str
    ok: bool
    detail: str | None = None


class PreValidation(BaseModel):
    """Résultat des phases 1, 2 et 4."""
    model_config = ConfigDict(protected_namespaces=())

    statut: str
    raison: str | None = None
    waste_score: float | None = None
    model_version: str | None = None
    gps: dict | None = None
    ia_embarquee: dict | None = None   # pré-analyse du téléphone + concordance avec le modèle du serveur
    etapes: list[Etape] = Field(default_factory=list)


class DecisionOut(PreValidation):
    statut_metier: StatutSignalement | None = None
    raison_metier: str | None = None
    statut_zone: StatutZone | None = None
    signalement_id: str
    tokens: int = 0
    zone_id: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


# --- Résultat métier d'un signalement dans une zone (Dév 2) -----------------
# À ne pas confondre avec DecisionOut ci-dessus : DecisionOut est le document de
# la collection `decisions` ; Decision est le résultat calculé par
# services/decision.py et job_24h.py, à renvoyer à ORO (Phase 8).
@dataclass
class Decision:
    signalement_id: str
    statut: StatutSignalement
    raison_rejet: str | None
    tokens: int
    zone_id: str | None
    statut_zone: StatutZone | None
