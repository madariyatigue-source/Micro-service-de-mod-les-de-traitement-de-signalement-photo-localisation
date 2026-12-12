"""Persistance des événements interservices.

Implémentation du pattern Transactional Outbox.
Aucun appel HTTP n'est effectué dans ce repository.
"""

from datetime import datetime, timedelta
from uuid import uuid4

from pymongo import ASCENDING, ReturnDocument
from pymongo.client_session import ClientSession
from pymongo.collection import Collection

from app.config import get_settings
from app.db import get_db, get_client
from app.repositories import signalements as repo_signalements

from app.models.decision import Decision
from app.models.signalement_metier import StatutSignalement

from app.services.temps import normaliser_utc


EN_ATTENTE = "en_attente"
EN_COURS = "en_cours"
ENVOYE = "envoye"
ECHEC = "echec"

TYPE_GREEN_TOKENS = "GREEN_TOKENS_ATTRIBUTION"


class EvenementIncoherent(RuntimeError):
    """Un événement existant contient des données incompatibles."""


class ReservationOutboxPerdue(RuntimeError):
    """Le worker ne possède plus la réservation."""


def _collection() -> Collection:
    """Retourne la collection MongoDB Outbox."""

    return get_db()[get_settings().COL_OUTBOX]


# ==========================================
# CREATION DES EVENEMENTS
# ==========================================

def enregistrer_evenement_green_tokens(
    decision: Decision,
    utilisateur_id: str,
    maintenant: datetime,
    *,
    session: ClientSession,
) -> str:
    """
    Enregistre une notification de validation.

    Doit être exécutée dans la même transaction
    que la sauvegarde des décisions métier.
    """

    if not session.in_transaction:
        raise RuntimeError(
            "Transaction MongoDB obligatoire"
        )

    if decision.statut != StatutSignalement.VALIDE:
        raise ValueError(
            "Seul un signalement validé "
            "peut produire cet événement"
        )

    if not decision.signalement_id.strip():
        raise ValueError("Identifiant signalement absent")

    if not utilisateur_id.strip():
        raise ValueError("Identifiant utilisateur absent")

    if (
        isinstance(decision.tokens, bool)
        or not isinstance(decision.tokens, int)
        or decision.tokens < 0
    ):
        raise ValueError("Nombre de tokens invalide")

    maintenant = normaliser_utc(maintenant)

    evenement_id = (
        f"green_tokens:{decision.signalement_id}"
    )

    payload = {
        "statut": "VALIDE",
        "tokens": decision.tokens,
    }

    document = {
        "type": TYPE_GREEN_TOKENS,

        "signalement_id": decision.signalement_id,
        "utilisateur_id": utilisateur_id,

        "payload": payload,

        "statut": EN_ATTENTE,
        "tentatives": 0,

        "claim_id": None,
        "claimed_at": None,
        "derniere_erreur": None,

        "created_at": maintenant,
        "updated_at": maintenant,
        "prochaine_tentative": maintenant,

        "sent_at": None,
    }

    _collection().update_one(
        {"_id": evenement_id},
        {"$setOnInsert": document},
        upsert=True,
        session=session,
    )

    existant = _collection().find_one(
        {"_id": evenement_id},
        session=session,
    )

    if (
        existant is None
        or existant.get("type") != TYPE_GREEN_TOKENS
        or existant.get("signalement_id")
        != decision.signalement_id
        or existant.get("utilisateur_id")
        != utilisateur_id
        or existant.get("payload") != payload
    ):
        raise EvenementIncoherent(
            f"Evenement incompatible : {evenement_id}"
        )

    return evenement_id


# ==========================================
# LECTURE
# ==========================================

def recuperer_evenement(
    evenement_id: str,
    session: ClientSession | None = None,
) -> dict | None:
    """Récupère un événement par son identifiant."""

    return _collection().find_one(
        {"_id": evenement_id},
        session=session,
    )


# ==========================================
# RESERVATION ATOMIQUE
# ==========================================

def reserver_evenement(
    maintenant: datetime,
) -> dict | None:
    """Réserve atomiquement un événement disponible."""

    maintenant = normaliser_utc(maintenant)

    return _collection().find_one_and_update(
        {
            "statut": EN_ATTENTE,

            "prochaine_tentative": {
                "$lte": maintenant,
            },

            "tentatives": {
                "$lt": get_settings().OUTBOX_MAX_ATTEMPTS,
            },
        },
        {
            "$set": {
                "statut": EN_COURS,
                "claim_id": uuid4().hex,
                "claimed_at": maintenant,
                "updated_at": maintenant,
            },

            "$inc": {
                "tentatives": 1,
            },
        },
        sort=[
            ("prochaine_tentative", ASCENDING),
            ("created_at", ASCENDING),
            ("_id", ASCENDING),
        ],
        return_document=ReturnDocument.AFTER,
    )


# ==========================================
# CONFIRMATION DE L'ENVOI
# ==========================================

def marquer_envoye(
    evenement_id: str,
    claim_id: str,
    maintenant: datetime,
    *,
    transaction_id: str,
) -> None:
    """Confirme le credit et synchronise le signalement."""

    if (
        not isinstance(transaction_id, str)
        or not transaction_id.strip()
    ):
        raise ValueError("Transaction Auth invalide")

    maintenant = normaliser_utc(maintenant)

    filtre = {
        "_id": evenement_id,
        "statut": EN_COURS,
        "claim_id": claim_id,
    }

    def confirmer(session):

        evenement = _collection().find_one(
            filtre,
            session=session,
        )

        if evenement is None:
            raise ReservationOutboxPerdue(
                f"Reservation perdue : {evenement_id}"
            )

        if evenement.get("type") != TYPE_GREEN_TOKENS:
            raise EvenementIncoherent(
                "Type evenement incompatible"
            )

        repo_signalements.confirmer_credit_green_tokens(
            signalement_id=evenement["signalement_id"],
            utilisateur_id=evenement["utilisateur_id"],
            transaction_id=transaction_id,
            maintenant=maintenant,
            session=session,
        )

        resultat = _collection().update_one(
            filtre,
            {
                "$set": {
                    "statut": ENVOYE,
                    "sent_at": maintenant,
                    "updated_at": maintenant,
                    "derniere_erreur": None,
                    "prochaine_tentative": None,
                    "claim_id": None,
                    "claimed_at": None,
                    "auth_transaction_id": transaction_id,
                },
            },
            session=session,
        )

        if resultat.matched_count != 1:
            raise ReservationOutboxPerdue(
                f"Reservation perdue : {evenement_id}"
            )

    with get_client().start_session() as session:
        session.with_transaction(confirmer)


# ==========================================
# GESTION DES ECHECS
# ==========================================

def calculer_delai_retry(tentatives: int) -> timedelta:
    """Calcule le délai avant une nouvelle tentative."""

    if (
        isinstance(tentatives, bool)
        or not isinstance(tentatives, int)
        or tentatives < 1
    ):
        raise ValueError(
            "Nombre de tentatives invalide"
        )

    settings = get_settings()

    base = settings.OUTBOX_RETRY_BASE_SECONDS
    maximum = settings.OUTBOX_RETRY_MAX_SECONDS

    if base <= 0 or maximum < base:
        raise ValueError(
            "Configuration des délais Outbox invalide"
        )

    delai = base

    for _ in range(tentatives - 1):
        delai = min(delai * 2, maximum)

        if delai >= maximum:
            break

    return timedelta(seconds=delai)


def enregistrer_echec(
    evenement_id: str,
    claim_id: str,
    erreur: str,
    maintenant: datetime,
    *,
    permanent: bool = False,
) -> str:
    """
    Programme une nouvelle tentative ou place
    l'événement en échec définitif.
    """

    maintenant = normaliser_utc(maintenant)

    filtre = {
        "_id": evenement_id,
        "statut": EN_COURS,
        "claim_id": claim_id,
    }

    document = _collection().find_one(filtre)

    if document is None:
        raise ReservationOutboxPerdue(
            f"Reservation perdue : {evenement_id}"
        )

    tentatives = document["tentatives"]

    if (
        permanent
        or tentatives >= get_settings().OUTBOX_MAX_ATTEMPTS
    ):
        statut = ECHEC
        prochaine_tentative = None

    else:
        statut = EN_ATTENTE

        prochaine_tentative = (
            maintenant
            + calculer_delai_retry(tentatives)
        )

    resultat = _collection().update_one(
        filtre,
        {
            "$set": {
                "statut": statut,

                "derniere_erreur": str(erreur)[:500],

                "prochaine_tentative":
                    prochaine_tentative,

                "updated_at": maintenant,

                "claim_id": None,
                "claimed_at": None,
            },
        },
    )

    if resultat.matched_count != 1:
        raise ReservationOutboxPerdue(
            f"Reservation perdue : {evenement_id}"
        )

    return statut


# ==========================================
# REPRISE APRES PANNE
# ==========================================

def liberer_reservations_expirees(
    maintenant: datetime,
) -> int:
    """Récupère les événements abandonnés par un worker."""

    maintenant = normaliser_utc(maintenant)

    limite = maintenant - timedelta(
        minutes=get_settings().OUTBOX_CLAIM_TIMEOUT_MINUTES
    )

    documents = _collection().find(
        {
            "statut": EN_COURS,
            "claimed_at": {
                "$lte": limite,
            },
        },
    )

    total = 0

    for document in documents:

        claim_id = document.get("claim_id")

        if not claim_id:
            raise EvenementIncoherent(
                f"Reservation sans identifiant : "
                f"{document['_id']}"
            )

        try:
            enregistrer_echec(
                evenement_id=document["_id"],
                claim_id=claim_id,
                erreur="RESERVATION_OUTBOX_EXPIREE",
                maintenant=maintenant,
            )

        except ReservationOutboxPerdue:
            # Un autre traitement a déjà modifié
            # ou libéré cette réservation.
            continue

        total += 1

    return total
