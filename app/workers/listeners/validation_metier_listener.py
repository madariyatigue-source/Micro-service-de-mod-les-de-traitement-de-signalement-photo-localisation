"""Listener de validation métier du Dév 2.

Surveille les signalements prévalidés et déclenche
leur traitement transactionnel dans l'ordre de réception.

Une seule instance doit être active pour la V1.
"""

import logging
import threading

from datetime import datetime, timezone

from pymongo import ASCENDING

from app.config import get_settings
from app.db import get_db

from app.repositories import signalements as repo_signalements

from app.services.orchestrateur import (
    traiter_prochain_signalement,
)


log = logging.getLogger("oro.validation_metier_listener")


STATUTS_NON_TERMINES = (
    "nouveau",
    "en_cours_dev1",
    "pre_valide",
    "en_cours_dev2",
)


# Verrou partagé avec le futur worker des 24 heures.
VERROU_METIER = threading.Lock()


class ValidationMetierListener:
    """Déclenche automatiquement la validation métier."""

    def __init__(self):

        self.settings = get_settings()

        self.collection = get_db()[
            self.settings.COL_SIGNALEMENTS
        ]

    @staticmethod
    def _maintenant() -> datetime:
        """Retourne la date UTC actuelle."""

        return datetime.now(timezone.utc)

    # ======================================
    # ORDRE CHRONOLOGIQUE
    # ======================================

    def _plus_ancien_non_termine(
        self,
        maintenant: datetime,
    ) -> dict | None:
        """
        Recherche le plus ancien signalement
        dont le pipeline n'est pas terminé.
        """

        return self.collection.find_one(
            {
                "date_creation": {
                    "$type": "date",
                    "$lte": maintenant,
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
            projection={
                "_id": 1,
                "statut_pipeline": 1,
                "date_creation": 1,
            },
            sort=[
                ("date_creation", ASCENDING),
                ("_id", ASCENDING),
            ],
        )

    def _traitement_autorise(
        self,
        maintenant: datetime,
    ) -> bool:
        """
        Autorise le traitement uniquement si
        le premier signalement est prévalidé.
        """

        document = self._plus_ancien_non_termine(
            maintenant
        )

        if document is None:
            return False

        statut = document.get(
            "statut_pipeline",
            "nouveau",
        )

        if statut != "pre_valide":

            log.debug(
                "FIFO : attente du signalement %s (%s)",
                document["_id"],
                statut,
            )

            return False

        return True

    # ======================================
    # REPRISE DES RESERVATIONS
    # ======================================

    def liberer_reservations_expirees(self) -> int:
        """Récupère les traitements Dev 2 abandonnés."""

        total = (
            repo_signalements.liberer_reservations_expirees(
                maintenant=self._maintenant(),
            )
        )

        if total:

            log.warning(
                "%d réservation(s) Dev 2 récupérée(s)",
                total,
            )

        return total

    # ======================================
    # TRAITEMENT D'UN LOT
    # ======================================

    def poll_once(
        self,
        limit: int | None = None,
    ) -> int:
        """
        Traite un lot de signalements prévalidés.

        Retourne le nombre de nouvelles arrivées
        traitées avec succès, et non le nombre
        total de décisions produites.
        """

        if limit is None:
            limit = self.settings.DEV2_BATCH_SIZE

        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or limit < 1
        ):
            raise ValueError(
                "Taille du lot Dev 2 invalide"
            )

        total = 0

        with VERROU_METIER:

            self.liberer_reservations_expirees()

            for _ in range(limit):

                maintenant = self._maintenant()

                if not self._traitement_autorise(
                    maintenant
                ):
                    break

                try:

                    decisions = (
                        traiter_prochain_signalement(
                            maintenant=maintenant,
                        )
                    )

                except Exception:

                    log.exception(
                        "Echec du traitement Dev 2"
                    )

                    # Ne pas passer immédiatement
                    # au signalement suivant.
                    break

                if decisions is None:
                    break

                total += 1

                log.info(
                    "Dev 2 : %d décision(s) produite(s)",
                    len(decisions),
                )

        return total

    # ======================================
    # BOUCLE PRINCIPALE
    # ======================================

    def run_forever(
        self,
        stop: threading.Event,
    ) -> None:
        """Exécute le listener jusqu'à son arrêt."""

        intervalle = (
            self.settings.DEV2_POLL_SECONDS
        )

        if not 0 < intervalle < float("inf"):
            raise ValueError(
                "Intervalle de polling invalide"
            )

        log.info(
            "Listener Dev 2 démarré "
            "(intervalle %.1f s)",
            intervalle,
        )

        try:

            while not stop.is_set():

                try:

                    total = self.poll_once()

                    if total == 0:
                        stop.wait(intervalle)

                except Exception:

                    log.exception(
                        "Erreur de polling Dev 2"
                    )

                    stop.wait(intervalle)

        finally:

            log.info(
                "Listener Dev 2 arrêté"
            )
