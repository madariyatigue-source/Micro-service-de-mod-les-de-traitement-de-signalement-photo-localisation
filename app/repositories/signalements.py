"""Persistance des signalements pour la validation métier ORO."""

from datetime import datetime, timedelta
from uuid import uuid4

from pymongo import ASCENDING, ReturnDocument
from pymongo.client_session import ClientSession
from pymongo.collection import Collection

from app.config import get_settings
from app.db import get_db

from app.models.decision import Decision
from app.models.signalement import Signalement, to_object_id
from app.models.signalement_metier import (
    SignalementMetier,
    StatutSignalement,
)

from app.adapters.signalement_adapter import vers_metier
from app.services.temps import normaliser_utc


PRE_VALIDE = "pre_valide"
EN_COURS_DEV2 = "en_cours_dev2"
EN_ATTENTE = "en_attente"
ERREUR_DEV2 = "erreur_dev2"


class ReservationPerdue(RuntimeError):
    """La réservation n'appartient plus au traitement courant."""


def _collection() -> Collection:
    return get_db()[get_settings().COL_SIGNALEMENTS]


def _collection_decisions() -> Collection:
    return get_db()[get_settings().COL_DECISIONS]


# ==========================================
# CHARGEMENT ET CONVERSION
# ==========================================

def _vers_metier(
    document: dict,
    session: ClientSession | None = None,
) -> SignalementMetier:
    """Convertit un document MongoDB en signalement métier."""

    date = document.get("date_creation")

    if date is None:
        date = document.get("created_at")

    # Ne jamais remplacer une date absente par l'heure actuelle
    if not isinstance(date, datetime):
        raise ValueError(
            f"Signalement {document['_id']} : "
            "date de réception absente ou invalide"
        )

    signalement = Signalement.from_mongo(document)

    decision = _collection_decisions().find_one(
        {"signalement_id": signalement.id},
        session=session,
    )

    if decision is None:
        raise ValueError(
            f"Décision de prévalidation absente "
            f"pour {signalement.id}"
        )

    if decision.get("statut") != PRE_VALIDE:
        raise ValueError(
            f"Signalement {signalement.id} "
            "non prévalidé par le Dév 1"
        )

    return vers_metier(signalement, decision)


def _recuperer_document(
    signalement_id: str,
    session: ClientSession | None = None,
) -> dict | None:
    """Gère les identifiants BSON ObjectId et texte."""

    identifiants = [
        signalement_id,
        to_object_id(signalement_id),
    ]

    documents = list(
        _collection().find(
            {"_id": {"$in": identifiants}},
            session=session,
        ).limit(2)
    )

    if len(documents) > 1:
        raise ValueError(
            f"Identifiant ambigu : {signalement_id}"
        )

    return documents[0] if documents else None


# ==========================================
# RESERVATION ATOMIQUE
# ==========================================

def reserver_signalement(
    maintenant: datetime,
    session: ClientSession | None = None,
) -> dict | None:
    """Réserve le plus ancien signalement prévalidé."""

    maintenant = normaliser_utc(maintenant)

    return _collection().find_one_and_update(
        {
            "statut_pipeline": PRE_VALIDE,
            "date_creation": {
                "$type": "date",
                "$lte": maintenant,
            },
        },
        {
            "$set": {
                "statut_pipeline": EN_COURS_DEV2,
                "dev2_claim_id": uuid4().hex,
                "dev2_claimed_at": maintenant,
            },
            "$inc": {
                "dev2_attempts": 1,
            },
        },
        sort=[
            ("date_creation", ASCENDING),
            ("_id", ASCENDING),
        ],
        return_document=ReturnDocument.AFTER,
        session=session,
    )


def recuperer_signalement_reserve(
    signalement_id: str,
    claim_id: str,
    session: ClientSession | None = None,
) -> SignalementMetier:
    """Charge le signalement si sa réservation est encore valide."""

    document = _recuperer_document(
        signalement_id,
        session=session,
    )

    if (
        document is None
        or document.get("statut_pipeline") != EN_COURS_DEV2
        or document.get("dev2_claim_id") != claim_id
    ):
        raise ReservationPerdue(
            f"Réservation perdue : {signalement_id}"
        )

    return _vers_metier(
        document,
        session=session,
    )


# ==========================================
# SIGNALEMENTS EN ATTENTE
# ==========================================

def recuperer_en_attente(
    zone_id: str,
    session: ClientSession | None = None,
) -> list[SignalementMetier]:
    """Charge les signalements en attente dans une zone."""

    decisions = _collection_decisions().find(
        {
            "zone_id": zone_id,
            "statut_metier": StatutSignalement.EN_ATTENTE.value,
        },
        session=session,
    )

    signalements = []

    for decision in decisions:

        signalement_id = str(decision["signalement_id"])

        document = _recuperer_document(
            signalement_id,
            session=session,
        )

        if document is None:
            raise ValueError(
                f"Signalement introuvable : {signalement_id}"
            )

        if document.get("statut_pipeline") != EN_ATTENTE:
            raise ValueError(
                f"Statut incohérent pour {signalement_id}"
            )

        signalements.append(
            _vers_metier(document, session=session)
        )

    return sorted(
        signalements,
        key=lambda s: (
            normaliser_utc(s.date_creation),
            s.id,
        ),
    )


# ==========================================
# APPLICATION DES DECISIONS
# ==========================================

def appliquer_decision(
    decision: Decision,
    maintenant: datetime,
    claim_id: str | None = None,
    *,
    session: ClientSession,
) -> None:
    """
    Met à jour le signalement dans une transaction.

    claim_id est obligatoire pour une nouvelle arrivée.
    Sans claim_id, le signalement doit déjà être en attente.
    """

    if not session.in_transaction:
        raise RuntimeError("Transaction MongoDB obligatoire")

    maintenant = normaliser_utc(maintenant)

    document = _recuperer_document(
        decision.signalement_id,
        session=session,
    )

    if document is None:
        raise ValueError(
            f"Signalement introuvable : {decision.signalement_id}"
        )

    filtre = {"_id": document["_id"]}

    if claim_id is not None:
        filtre.update({
            "statut_pipeline": EN_COURS_DEV2,
            "dev2_claim_id": claim_id,
        })
    else:
        filtre["statut_pipeline"] = EN_ATTENTE

    statut_pipeline = {
        StatutSignalement.EN_ATTENTE: "en_attente",
        StatutSignalement.VALIDE: "valide",
        StatutSignalement.NON_VALIDE: "rejete",
    }[decision.statut]

    modifications = {
        "statut_pipeline": statut_pipeline,
        "dev2_processed_at": maintenant,
    }

    # Le rejet doit être visible par le mobile
    if decision.statut == StatutSignalement.NON_VALIDE:

        modifications["statut"] = "REJETE"

        modifications["raison_rejet"] = (
            decision.raison_rejet.upper()
            if decision.raison_rejet
            else None
        )

    resultat = _collection().update_one(
        filtre,
        {
            "$set": modifications,
            "$unset": {
                "dev2_claim_id": "",
                "dev2_claimed_at": "",
                "dev2_derniere_erreur": "",
            },
        },
        session=session,
    )

    if resultat.matched_count != 1:
        raise ReservationPerdue(
            f"Mise à jour refusée : {decision.signalement_id}"
        )


# ==========================================
# REPRISE APRES ERREUR
# ==========================================

def liberer_reservation(
    signalement_id: str,
    claim_id: str,
    erreur: str,
    session: ClientSession | None = None,
) -> bool:
    """Libère une réservation après l'échec d'un traitement."""

    document = _recuperer_document(
        signalement_id,
        session=session,
    )

    if document is None:
        return False

    tentatives = document.get("dev2_attempts", 0)

    statut = (
        ERREUR_DEV2
        if tentatives >= get_settings().MAX_ATTEMPTS
        else PRE_VALIDE
    )

    resultat = _collection().update_one(
        {
            "_id": document["_id"],
            "statut_pipeline": EN_COURS_DEV2,
            "dev2_claim_id": claim_id,
        },
        {
            "$set": {
                "statut_pipeline": statut,
                "dev2_derniere_erreur": erreur[:500],
            },
            "$unset": {
                "dev2_claim_id": "",
                "dev2_claimed_at": "",
            },
        },
        session=session,
    )

    return resultat.matched_count == 1


def liberer_reservations_expirees(
    maintenant: datetime,
    session: ClientSession | None = None,
) -> int:
    """Récupère les réservations abandonnées."""

    maintenant = normaliser_utc(maintenant)

    limite = maintenant - timedelta(
        minutes=get_settings().CLAIM_TIMEOUT_MINUTES
    )

    documents = _collection().find(
        {
            "statut_pipeline": EN_COURS_DEV2,
            "dev2_claimed_at": {"$lte": limite},
        },
        session=session,
    )

    total = 0

    for document in documents:

        claim_id = document.get("dev2_claim_id")

        if not claim_id:
            raise ValueError(
                f"Réservation sans identifiant : {document['_id']}"
            )

        liberee = liberer_reservation(
            signalement_id=str(document["_id"]),
            claim_id=claim_id,
            erreur="RESERVATION_DEV2_EXPIREE",
            session=session,
        )

        total += int(liberee)

    return total


# ==========================================
# CONFIRMATION DU CREDIT GREEN TOKENS
# ==========================================

def confirmer_credit_green_tokens(
    signalement_id: str,
    utilisateur_id: str,
    transaction_id: str,
    maintenant: datetime,
    *,
    session: ClientSession,
) -> None:
    """Synchronise le statut mobile apres confirmation Auth."""

    if not session.in_transaction:
        raise RuntimeError(
            "Transaction MongoDB obligatoire"
        )

    document = _recuperer_document(
        signalement_id,
        session=session,
    )

    if document is None:
        raise ValueError(
            f"Signalement introuvable : {signalement_id}"
        )

    if document.get("utilisateur_id") != utilisateur_id:
        raise ValueError(
            "Beneficiaire Green Tokens incompatible"
        )

    if document.get("statut_pipeline") != "valide":
        raise ValueError(
            "Signalement non valide par le pipeline"
        )

    ancienne_transaction = document.get(
        "auth_transaction_id"
    )

    if (
        ancienne_transaction is not None
        and ancienne_transaction != transaction_id
    ):
        raise ValueError(
            "Transaction Auth incompatible"
        )

    resultat = _collection().update_one(
        {
            "_id": document["_id"],
            "utilisateur_id": utilisateur_id,
            "statut_pipeline": "valide",
            "$or": [
                {"auth_transaction_id": None},
                {"auth_transaction_id": transaction_id},
            ],
        },
        {
            "$set": {
                "statut": "VALIDE",
                "green_token_attribue": True,
                "auth_transaction_id": transaction_id,
                "green_token_attribue_at":
                    normaliser_utc(maintenant),
            },
        },
        session=session,
    )

    if resultat.matched_count != 1:
        raise ReservationPerdue(
            f"Confirmation refusee : {signalement_id}"
        )
