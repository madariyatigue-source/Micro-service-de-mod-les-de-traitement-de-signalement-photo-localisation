"""Listener de récupération et de prévalidation ORO."""

import logging
import threading

from datetime import timedelta

from pymongo.database import Database

from ...config import Settings, get_settings
from ...ml.predictor import BasePredictor
from ...models.signalement import utcnow
from ...services.maps import MapsClient
from ...services.storage import StorageBackend

from ...services.intake import (
    reserver_prevalidation,
    traiter_prevalidation_reservee,
    liberer_prevalidation,
    NOUVEAU,
    EN_COURS,
    ERREUR,
)


log = logging.getLogger("oro.listener")


class SignalementListener:

    def __init__(
        self,
        db: Database,
        predictor: BasePredictor,
        maps: MapsClient,
        settings: Settings | None = None,
        storage: StorageBackend | None = None,
    ):

        self.db = db
        self.predictor = predictor
        self.maps = maps
        self.storage = storage

        self.s = settings or get_settings()

        self.col = db[self.s.COL_SIGNALEMENTS]

    def release_stale_claims(self) -> int:
        """Récupère les réservations abandonnées."""

        limite = utcnow() - timedelta(
            minutes=self.s.CLAIM_TIMEOUT_MINUTES
        )

        filtre = {
            "statut_pipeline": EN_COURS,
            "claimed_at": {
                "$lt": limite,
            },
        }

        total = 0

        for document in self.col.find(filtre):

            statut = (
                ERREUR
                if document.get("attempts", 0)
                >= self.s.MAX_ATTEMPTS
                else NOUVEAU
            )

            resultat = self.col.update_one(
                {
                    "_id": document["_id"],
                    "statut_pipeline": EN_COURS,
                    "claimed_at": document["claimed_at"],
                    "claim_id": document.get("claim_id"),
                },
                {
                    "$set": {
                        "statut_pipeline": statut,
                        "derniere_erreur":
                            "RESERVATION_PREVALIDATION_EXPIREE",
                    },
                    "$unset": {
                        "claimed_at": "",
                        "claim_id": "",
                    },
                },
            )

            total += resultat.modified_count

        return total

    def _claim(self, sig_id=None):

        return reserver_prevalidation(
            self.db,
            self.s,
            sig_id=sig_id,
        )

    def _run(self, doc) -> bool:

        try:

            traiter_prevalidation_reservee(
                db=self.db,
                document=doc,
                predictor=self.predictor,
                maps=self.maps,
                settings=self.s,
                storage=self.storage,
            )

            return True

        except Exception as exc:

            log.exception(
                "Echec de la prévalidation de %s",
                doc["_id"],
            )

            try:

                liberer_prevalidation(
                    self.db,
                    doc,
                    type(exc).__name__,
                    self.s,
                )

            except Exception:

                log.exception(
                    "Impossible de libérer %s",
                    doc["_id"],
                )

            return False

    def process_id(self, sig_id) -> bool:
        """Prévalide un signalement particulier."""

        doc = self._claim(sig_id)

        return (
            False
            if doc is None
            else self._run(doc)
        )

    def poll_once(
        self,
        limit: int | None = None,
    ) -> int:

        self.release_stale_claims()

        if limit is None:
            limit = self.s.LISTENER_BATCH_SIZE

        if limit < 1:
            raise ValueError(
                "Taille du lot invalide"
            )

        done = 0

        for _ in range(limit):

            doc = self._claim()

            if doc is None:
                break

            done += self._run(doc)

        return done

    def run_forever(
        self,
        stop: threading.Event,
    ) -> None:

        log.info(
            "Listener de prévalidation démarré"
        )

        while not stop.is_set():

            try:

                n = self.poll_once()

            except Exception:

                log.exception(
                    "Erreur de polling prévalidation"
                )

                n = 0

            if n == 0:
                stop.wait(
                    self.s.LISTENER_POLL_SECONDS
                ) 
