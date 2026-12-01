"""Intégration du traitement temporel à MongoDB.

Réutilise les règles métier de job_24h.py.
Les expirations sont sérialisées avec le listener
de validation métier.
"""

import logging
import threading

from datetime import datetime, timezone

from pymongo.client_session import ClientSession

from app.config import get_settings
from app.db import get_client, get_db

from app.models.decision import Decision
from app.models.zone import StatutZone

from app.repositories import zones as repo_zones
from app.repositories import signalements as repo_signalements

from app.services.temps import (
    normaliser_utc,
    est_expiree,
)

from app.services.orchestrateur import persister_resultats

from app.workers.job_24h import executer_cycle

from app.workers.listeners.validation_metier_listener import (
    VERROU_METIER,
    STATUTS_NON_TERMINES,
)


log = logging.getLogger("oro.expiration_worker")


class ExpirationWorker:
    """Gère l'expiration des zones restées seules."""

    def __init__(self):
        self.settings = get_settings()

    @staticmethod
    def _maintenant() -> datetime:
        """Retourne la date UTC actuelle."""

        return datetime.now(timezone.utc)

    # ======================================
    # PROTECTION DES ARRIVEES ANTERIEURES
    # ======================================

    def _arrivees_non_traitees(
        self,
        date_expiration: datetime,
        *,
        session: ClientSession,
    ) -> bool:
        """
        Vérifie si des signalements reçus avant
        l'échéance attendent encore un traitement.

        Protection globale et conservatrice pour la V1.
        """

        collection = get_db()[
            self.settings.COL_SIGNALEMENTS
        ]

        document = collection.find_one(
            {
                "date_creation": {
                    "$type": "date",
                    "$lt": normaliser_utc(
                        date_expiration
                    ),
                },
                "$or": [
                    {
                        "statut_pipeline": {
                            "$in": list(
                                STATUTS_NON_TERMINES
                            )
                        }
                    },
                    {
                        "statut_pipeline": {
                            "$exists": False
                        }
                    },
                ],
            },
            projection={"_id": 1},
            session=session,
        )

        return document is not None

    # ======================================
    # EXPIRATION TRANSACTIONNELLE
    # ======================================

    def _expirer_transaction(
        self,
        session: ClientSession,
        zone_id: str,
        maintenant: datetime,
    ) -> list[Decision]:
        """
        Examine et expire une zone dans une transaction.

        Les données sont rechargées à chaque
        tentative transactionnelle.
        """

        zone = repo_zones.recuperer_zone(
            zone_id,
            session=session,
        )

        if zone is None:
            return []

        if zone.statut != StatutZone.EN_ATTENTE:
            return []

        if not est_expiree(
            zone.date_creation,
            maintenant,
        ):
            return []

        # Ne pas expirer prématurément une zone
        # si des confirmations sont encore possibles.
        if self._arrivees_non_traitees(
            zone.date_expiration,
            session=session,
        ):

            log.debug(
                "Expiration reportée pour la zone %s",
                zone.id,
            )

            return []

        # Charger les signalements en attente.
        en_attente = (
            repo_signalements.recuperer_en_attente(
                zone.id,
                session=session,
            )
        )

        # Conserver les références avant que
        # executer_cycle ne modifie la liste.
        signalements = {
            s.id: s
            for s in en_attente
        }

        if not en_attente:
            raise ValueError(
                f"Zone {zone.id} en attente "
                "sans signalement associé"
            )

        # Réutiliser notre algorithme métier existant.
        decisions = executer_cycle(
            zones=[zone],
            en_attente_par_zone={
                zone.id: en_attente,
            },
            arrivees_par_zone={},
            maintenant=maintenant,
        )

        if not decisions:
            return []

        # Persistance commune avec l'orchestrateur.
        persister_resultats(
            decisions=decisions,
            signalements=signalements,
            maintenant=maintenant,
            zone=zone,
            session=session,
        )

        return decisions

    def _expirer_zone(
        self,
        zone_id: str,
        maintenant: datetime,
    ) -> list[Decision]:
        """Exécute l'expiration dans une transaction."""

        with get_client().start_session() as session:

            return session.with_transaction(
                lambda sess: self._expirer_transaction(
                    session=sess,
                    zone_id=zone_id,
                    maintenant=maintenant,
                )
            )

    # ======================================
    # EXECUTION D'UN CYCLE
    # ======================================

    def poll_once(
        self,
        maintenant: datetime | None = None,
        *,
        stop: threading.Event | None = None,
    ) -> int:
        """
        Examine les zones arrivées à échéance.

        Retourne le nombre de zones effectivement
        expirées pendant ce cycle.
        """

        maintenant = normaliser_utc(
            maintenant or self._maintenant()
        )

        total = 0

        # Verrou commun avec le listener métier.
        with VERROU_METIER:

            zones = (
                repo_zones.recuperer_zones_expirees(
                    maintenant=maintenant,
                )
            )

            for zone in zones:

                if stop is not None and stop.is_set():
                    break

                try:

                    decisions = self._expirer_zone(
                        zone_id=zone.id,
                        maintenant=maintenant,
                    )

                except Exception:

                    log.exception(
                        "Erreur d'expiration de la zone %s",
                        zone.id,
                    )

                    # Ne pas interrompre le traitement
                    # des autres zones.
                    continue

                if decisions:

                    total += 1

                    log.info(
                        "Zone %s expirée : "
                        "%d décision(s)",
                        zone.id,
                        len(decisions),
                    )

        return total

    # ======================================
    # EXECUTION PERIODIQUE
    # ======================================

    def run_forever(
        self,
        stop: threading.Event,
    ) -> None:
        """Exécute périodiquement le worker."""

        intervalle = (
            self.settings
            .DEV2_EXPIRATION_INTERVAL_SECONDS
        )

        if not 0 < intervalle < float("inf"):
            raise ValueError(
                "Intervalle d'expiration invalide"
            )

        log.info(
            "Worker d'expiration démarré "
            "(intervalle %s secondes)",
            intervalle,
        )

        try:

            while not stop.is_set():

                try:

                    total = self.poll_once(stop=stop)

                    if total:

                        log.info(
                            "%d zone(s) expirée(s)",
                            total,
                        )

                except Exception:

                    log.exception(
                        "Erreur du worker d'expiration"
                    )

                stop.wait(intervalle)

        finally:

            log.info(
                "Worker d'expiration arrêté"
            )
