"""Persistance des décisions métier du Dév 2.

Préserve les résultats de prévalidation du Dév 1.
Toutes les écritures métier participent à une transaction MongoDB.
"""

from datetime import datetime

from pymongo.client_session import ClientSession
from pymongo.collection import Collection

from app.config import get_settings
from app.db import get_db

from app.models.decision import Decision, PRE_VALIDE
from app.models.signalement_metier import StatutSignalement
from app.models.zone import StatutZone

from app.services.temps import normaliser_utc


class DecisionIncoherente(RuntimeError):
    """Décision absente, incompatible ou déjà finalisée."""


def _collection() -> Collection:
    """Retourne la collection MongoDB des décisions."""

    return get_db()[get_settings().COL_DECISIONS]


# ==========================================
# LECTURE DES DECISIONS
# ==========================================

def recuperer_decision(
    signalement_id: str,
    session: ClientSession | None = None,
) -> dict | None:
    """Récupère le document complet de décision."""

    return _collection().find_one(
        {"signalement_id": signalement_id},
        session=session,
    )


def recuperer_decisions_zone(
    zone_id: str,
    session: ClientSession | None = None,
) -> list[dict]:
    """Récupère les décisions associées à une zone."""

    return list(
        _collection().find(
            {"zone_id": zone_id},
            session=session,
        )
    )


# ==========================================
# CONVERSION ET CONTROLE DE COHERENCE
# ==========================================

def vers_document_metier(
    decision: Decision,
    maintenant: datetime,
) -> dict:
    """Convertit uniquement les champs du Dév 2."""

    if not decision.signalement_id:
        raise ValueError("Identifiant du signalement absent")

    if (
        isinstance(decision.tokens, bool)
        or not isinstance(decision.tokens, int)
        or decision.tokens < 0
    ):
        raise ValueError("Nombre de tokens invalide")

    if not isinstance(
        decision.statut,
        StatutSignalement,
    ):
        raise ValueError("Statut métier invalide")

    if (
        decision.statut_zone is not None
        and not isinstance(decision.statut_zone, StatutZone)
    ):
        raise ValueError("Statut de zone invalide")

    if decision.statut != StatutSignalement.VALIDE:
        if decision.tokens != 0:
            raise ValueError(
                "Un signalement non validé "
                "ne peut pas recevoir de tokens"
            )

    if decision.statut in (
        StatutSignalement.EN_ATTENTE,
        StatutSignalement.VALIDE,
    ):
        if not decision.zone_id:
            raise ValueError(
                "Une zone est obligatoire pour ce statut"
            )

    if decision.zone_id is not None:
        if not decision.zone_id.strip():
            raise ValueError("Identifiant de zone vide")

        if decision.statut_zone is None:
            raise ValueError("Statut de zone absent")

    elif decision.statut_zone is not None:
        raise ValueError(
            "Statut de zone fourni sans identifiant de zone"
        )

    if decision.statut == StatutSignalement.NON_VALIDE:
        if not decision.raison_rejet:
            raise ValueError("Motif de rejet obligatoire")

    elif decision.raison_rejet is not None:
        raise ValueError(
            "Motif de rejet incompatible avec le statut"
        )

    return {
        "statut_metier": decision.statut.value,

        "raison_metier": (
            decision.raison_rejet.upper()
            if decision.raison_rejet
            else None
        ),

        "zone_id": decision.zone_id,

        "statut_zone": (
            decision.statut_zone.value
            if decision.statut_zone is not None
            else None
        ),

        "tokens": decision.tokens,

        "updated_at": normaliser_utc(maintenant),
    }


# ==========================================
# PERSISTANCE TRANSACTIONNELLE
# ==========================================

def sauvegarder_decision(
    decision: Decision,
    maintenant: datetime,
    *,
    session: ClientSession,
) -> None:
    """
    Enregistre les résultats métier.

    Une prévalidation réussie doit déjà exister.
    Une décision définitive ne peut pas être écrasée.
    """

    if not session.in_transaction:
        raise RuntimeError(
            "Transaction MongoDB obligatoire"
        )

    document = vers_document_metier(
        decision,
        maintenant,
    )

    resultat = _collection().update_one(
        {
            "signalement_id": decision.signalement_id,

            # Le Dév 1 doit avoir validé image et GPS.
            "statut": PRE_VALIDE,

            # Nouveau signalement ou signalement
            # déjà en attente de confirmation.
            "statut_metier": {
                "$in": [
                    None,
                    StatutSignalement.EN_ATTENTE.value,
                ]
            },
        },
        {
            "$set": document,
        },
        upsert=False,
        session=session,
    )

    if resultat.matched_count != 1:
        raise DecisionIncoherente(
            f"Impossible de sauvegarder la décision "
            f"du signalement {decision.signalement_id} : "
            "prévalidation absente, incompatible "
            "ou décision déjà finalisée"
        )
