"""Orchestration transactionnelle de la validation métier ORO.

Coordonne les repositories, le moteur de décision
et la création des événements Outbox.

Aucun appel HTTP externe dans les transactions.
"""

import logging

from datetime import datetime, timezone

from pymongo.client_session import ClientSession
from pymongo.errors import PyMongoError

from app.db import get_client

from app.models.decision import Decision
from app.models.zone import Zone
from app.models.signalement_metier import (
    SignalementMetier,
    StatutSignalement,
)

from app.adapters.signalement_adapter import (
    SignalementInvalide,
)

from app.repositories import zones as repo_zones
from app.repositories import signalements as repo_signalements
from app.repositories import decisions as repo_decisions
from app.repositories import outbox as repo_outbox

from app.services.decision import (
    trouver_ou_creer_zone,
    traiter_signalement,
    rejeter_coordonnees_invalides,
)

from app.services.zones import valider_coordonnees
from app.services.temps import normaliser_utc


log = logging.getLogger("oro.orchestrateur")


# ==========================================
# PERSISTANCE DES RESULTATS METIER
# ==========================================

def persister_resultats(
    decisions: list[Decision],
    signalements: dict[str, SignalementMetier],
    maintenant: datetime,
    *,
    session: ClientSession,
    zone: Zone | None = None,
    reservations: dict[str, str] | None = None,
) -> None:
    """
    Sauvegarde atomiquement les résultats métier.

    Cette fonction est également réutilisable
    par le futur worker des 24 heures.
    """

    if not session.in_transaction:
        raise RuntimeError(
            "Transaction MongoDB obligatoire"
        )

    reservations = reservations or {}

    ids = [d.signalement_id for d in decisions]

    if len(ids) != len(set(ids)):
        raise ValueError(
            "Plusieurs décisions pour un même signalement"
        )

    # Vérifier les informations nécessaires aux récompenses.
    for decision in decisions:

        if decision.statut == StatutSignalement.VALIDE:

            signalement = signalements.get(
                decision.signalement_id
            )

            if signalement is None:
                raise ValueError(
                    f"Signalement absent : "
                    f"{decision.signalement_id}"
                )

            if not signalement.utilisateur_id.strip():
                raise ValueError(
                    "Utilisateur absent pour la récompense"
                )

    # 1. Sauvegarder la zone
    if zone is not None:

        repo_zones.sauvegarder_zone(
            zone,
            session=session,
        )

    # 2. Sauvegarder toutes les décisions
    for decision in decisions:

        repo_decisions.sauvegarder_decision(
            decision,
            maintenant,
            session=session,
        )

    # 3. Mettre à jour les signalements
    for decision in decisions:

        repo_signalements.appliquer_decision(
            decision,
            maintenant,
            claim_id=reservations.get(
                decision.signalement_id
            ),
            session=session,
        )

    # 4. Enregistrer les récompenses dans l'Outbox
    for decision in decisions:

        if decision.statut != StatutSignalement.VALIDE:
            continue

        signalement = signalements[
            decision.signalement_id
        ]

        repo_outbox.enregistrer_evenement_green_tokens(
            decision=decision,
            utilisateur_id=signalement.utilisateur_id,
            maintenant=maintenant,
            session=session,
        )


# ==========================================
# TRAITEMENT DANS UNE TRANSACTION
# ==========================================

def _traiter_transaction(
    session: ClientSession,
    signalement_id: str,
    claim_id: str,
    maintenant: datetime,
) -> list[Decision]:
    """
    Charge les données et applique les règles métier.

    Toutes les données mutables sont rechargées
    à chaque exécution de la transaction.
    """

    reservations = {
        signalement_id: claim_id,
    }

    # 1. Charger le signalement réservé
    try:

        signalement = (
            repo_signalements.recuperer_signalement_reserve(
                signalement_id,
                claim_id,
                session=session,
            )
        )

    except SignalementInvalide as exc:

        # Donnée utilisateur inexploitable :
        # rejet métier sans création de zone.
        decision = Decision(
            signalement_id=signalement_id,
            statut=StatutSignalement.NON_VALIDE,
            raison_rejet=exc.raison,
            tokens=0,
            zone_id=None,
            statut_zone=None,
        )

        persister_resultats(
            decisions=[decision],
            signalements={},
            maintenant=maintenant,
            reservations=reservations,
            session=session,
        )

        return [decision]

    # 2. Vérifier les coordonnées
    try:

        valider_coordonnees(
            signalement.latitude,
            signalement.longitude,
        )

    except ValueError:

        decision = rejeter_coordonnees_invalides(
            signalement
        )

        persister_resultats(
            decisions=[decision],
            signalements={
                signalement.id: signalement,
            },
            maintenant=maintenant,
            reservations=reservations,
            session=session,
        )

        return [decision]

    # 3. Rechercher la zone la plus proche
    zone = repo_zones.rechercher_zone_proche(
        latitude=signalement.latitude,
        longitude=signalement.longitude,
        session=session,
    )

    # 4. Créer une zone si aucune n'existe
    if zone is None:

        zone = trouver_ou_creer_zone(
            signalement,
            zones=[],
        )

        en_attente = []

    else:

        # Charger les signalements précédemment
        # placés en attente dans cette zone.
        en_attente = (
            repo_signalements.recuperer_en_attente(
                zone.id,
                session=session,
            )
        )

    # 5. Exécuter les règles métier
    decisions = traiter_signalement(
        s=signalement,
        zone=zone,
        en_attente=en_attente,
        maintenant=maintenant,
    )

    # 6. Rassembler tous les signalements concernés
    signalements = {
        item.id: item
        for item in en_attente
    }

    signalements[signalement.id] = signalement

    # 7. Persister l'ensemble des résultats
    persister_resultats(
        decisions=decisions,
        signalements=signalements,
        maintenant=maintenant,
        zone=zone,
        reservations=reservations,
        session=session,
    )

    return decisions


# ==========================================
# TRAITEMENT D'UN SIGNALEMENT RESERVE
# ==========================================

def traiter_signalement_reserve(
    signalement_id: str,
    claim_id: str,
    maintenant: datetime | None = None,
) -> list[Decision]:
    """
    Exécute le traitement métier dans une transaction.

    PyMongo gère les nouvelles tentatives
    pour certaines erreurs transactionnelles.
    """

    maintenant = normaliser_utc(
        maintenant or datetime.now(timezone.utc)
    )

    with get_client().start_session() as session:

        decisions = session.with_transaction(
            lambda sess: _traiter_transaction(
                session=sess,
                signalement_id=signalement_id,
                claim_id=claim_id,
                maintenant=maintenant,
            )
        )

    log.info(
        "Signalement %s traité : %s décision(s)",
        signalement_id,
        len(decisions),
    )

    return decisions


# ==========================================
# POINT D'ENTREE DU FUTUR LISTENER DEV2
# ==========================================

def traiter_prochain_signalement(
    maintenant: datetime | None = None,
) -> list[Decision] | None:
    """
    Réserve puis traite le prochain signalement.

    Retourne None si aucun signalement
    prévalidé n'est disponible.

    Précondition : le listener garantit
    l'ordre chronologique des arrivées et
    la sérialisation des traitements.
    """

    maintenant = normaliser_utc(
        maintenant or datetime.now(timezone.utc)
    )

    document = repo_signalements.reserver_signalement(
        maintenant=maintenant,
    )

    if document is None:
        return None

    signalement_id = str(document["_id"])
    claim_id = document["dev2_claim_id"]

    try:

        return traiter_signalement_reserve(
            signalement_id=signalement_id,
            claim_id=claim_id,
            maintenant=maintenant,
        )

    except Exception as exc:

        log.exception(
            "Erreur du traitement métier de %s",
            signalement_id,
        )

        # Une transaction dont le résultat du commit
        # est incertain ne doit pas être immédiatement
        # remise dans la file de traitement.
        if (
            isinstance(exc, PyMongoError)
            and exc.has_error_label(
                "UnknownTransactionCommitResult"
            )
        ):
            raise

        if isinstance(
            exc,
            repo_signalements.ReservationPerdue,
        ):
            raise

        try:

            repo_signalements.liberer_reservation(
                signalement_id=signalement_id,
                claim_id=claim_id,
                erreur=type(exc).__name__,
            )

        except Exception:

            log.exception(
                "Impossible de libérer la réservation %s",
                signalement_id,
            )

        raise
