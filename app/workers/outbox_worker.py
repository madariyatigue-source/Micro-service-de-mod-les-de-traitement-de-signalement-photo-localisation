"""Transmission des événements Outbox aux microservices externes.

Assure les appels HTTP, les nouvelles tentatives
et la transmission des clés d'idempotence.

Aucun appel HTTP ne participe à une transaction MongoDB.
"""

import logging
import threading

from datetime import datetime, timezone
from urllib.parse import quote, urlsplit

import httpx

from app.config import get_settings
from app.repositories import outbox as repo_outbox


log = logging.getLogger("oro.outbox_worker")


class OutboxWorker:
    """Transmet les notifications au service Green Tokens."""

    def __init__(self):

        self.settings = get_settings()

        self._verifier_configuration()

        self.client = httpx.Client(
            timeout=self.settings.GREEN_TOKENS_TIMEOUT_SECONDS,
            follow_redirects=False,
        )

    @staticmethod
    def _maintenant() -> datetime:
        """Retourne la date UTC actuelle."""

        return datetime.now(timezone.utc)

    # ======================================
    # CONFIGURATION
    # ======================================

    def _verifier_configuration(self) -> None:
        """Vérifie les paramètres de communication."""

        template = (
            self.settings.GREEN_TOKENS_URL_TEMPLATE
        )

        if not template:
            raise ValueError(
                "GREEN_TOKENS_URL_TEMPLATE absent"
            )

        if template.count("{utilisateur_id}") != 1:
            raise ValueError(
                "L'URL doit contenir exactement "
                "un paramètre {utilisateur_id}"
            )

        exemple = template.replace(
            "{utilisateur_id}",
            "test",
        )

        if "{" in exemple or "}" in exemple:
            raise ValueError(
                "Paramètre inconnu dans l'URL"
            )

        url = urlsplit(exemple)

        if (
            url.scheme not in ("http", "https")
            or not url.hostname
            or url.username
            or url.password
            or url.fragment
        ):
            raise ValueError(
                "URL Green Tokens invalide"
            )

        if not self.settings.GREEN_TOKENS_SERVICE_TOKEN.strip():
            raise ValueError(
                "Jeton de service Green Tokens absent"
            )

        timeout = (
            self.settings.GREEN_TOKENS_TIMEOUT_SECONDS
        )

        if not 0 < timeout < float("inf"):
            raise ValueError(
                "Timeout HTTP invalide"
            )

        claim_timeout = (
            self.settings.OUTBOX_CLAIM_TIMEOUT_MINUTES
        )

        if claim_timeout <= 0:
            raise ValueError(
                "Durée de réservation Outbox invalide"
            )

        if timeout >= claim_timeout * 60:
            raise ValueError(
                "Le timeout HTTP doit être inférieur "
                "à la durée de réservation"
            )

        if self.settings.OUTBOX_MAX_ATTEMPTS < 1:
            raise ValueError(
                "Nombre maximal de tentatives invalide"
            )

    def _construire_url(
        self,
        utilisateur_id: str,
    ) -> str:
        """Construit l'URL du bénéficiaire."""

        identifiant = quote(
            utilisateur_id,
            safe="",
        )

        return (
            self.settings.GREEN_TOKENS_URL_TEMPLATE
            .replace(
                "{utilisateur_id}",
                identifiant,
            )
        )

    # ======================================
    # GESTION DES ECHECS
    # ======================================

    def _enregistrer_echec(
        self,
        evenement: dict,
        erreur: str,
        *,
        permanent: bool = False,
    ) -> bool:
        """Enregistre l'échec d'une transmission."""

        statut = repo_outbox.enregistrer_echec(
            evenement_id=evenement["_id"],
            claim_id=evenement["claim_id"],
            erreur=erreur,
            maintenant=self._maintenant(),
            permanent=permanent,
        )

        log.warning(
            "Evenement %s : %s (%s)",
            evenement["_id"],
            erreur,
            statut,
        )

        return False

    # ======================================
    # TRANSMISSION HTTP
    # ======================================

    def transmettre_evenement(
        self,
        evenement: dict,
    ) -> bool:
        """
        Transmet un événement réservé.

        Retourne True si le service distant
        confirme le traitement.
        """

        if (
            evenement.get("type")
            != repo_outbox.TYPE_GREEN_TOKENS
        ):
            return self._enregistrer_echec(
                evenement,
                "TYPE_EVENEMENT_INCONNU",
                permanent=True,
            )

        signalement_id = evenement.get(
            "signalement_id"
        )

        utilisateur_id = evenement.get(
            "utilisateur_id"
        )

        payload = evenement.get("payload")

        if (
            not isinstance(signalement_id, str)
            or not signalement_id.strip()
            or len(signalement_id) > 120
            or not isinstance(utilisateur_id, str)
            or not utilisateur_id.strip()
            or not isinstance(payload, dict)
        ):
            return self._enregistrer_echec(
                evenement,
                "EVENEMENT_INVALIDE",
                permanent=True,
            )

        tokens = payload.get("tokens")

        if (
            payload.get("statut") != "VALIDE"
            or isinstance(tokens, bool)
            or not isinstance(tokens, int)
            or not 0 <= tokens <= 1000
        ):
            return self._enregistrer_echec(
                evenement,
                "PAYLOAD_INVALIDE",
                permanent=True,
            )

        url = self._construire_url(
            utilisateur_id
        )

        headers = {
            "Authorization": (
                "Bearer "
                + self.settings.GREEN_TOKENS_SERVICE_TOKEN
            ),

            "Idempotency-Key": evenement["_id"],

            "Accept": "application/json",
        }

        # Ne transmettre que les champs du contrat.
        corps = {
            "tokens": tokens,
            "signalement_id": signalement_id,
            "motif": "SIGNALEMENT_VALIDE",
        }

        try:

            reponse = self.client.post(
                url,
                json=corps,
                headers=headers,
            )

        except httpx.TimeoutException:

            return self._enregistrer_echec(
                evenement,
                "HTTP_TIMEOUT",
            )

        except httpx.RequestError:

            return self._enregistrer_echec(
                evenement,
                "HTTP_ERREUR_RESEAU",
            )

        code = reponse.status_code

        # Le contrat Auth exige une confirmation JSON.
        if code == 200:
            try:
                confirmation = reponse.json()
            except ValueError:
                return self._enregistrer_echec(
                    evenement,
                    "CONFIRMATION_AUTH_JSON_INVALIDE",
                )

            if not isinstance(confirmation, dict):
                return self._enregistrer_echec(
                    evenement,
                    "CONFIRMATION_AUTH_JSON_INVALIDE",
                )

            credit = confirmation.get("tokens_credites")
            solde = confirmation.get("green_tokens")
            transaction_id = confirmation.get(
                "transaction_id"
            )

            if (
                confirmation.get("utilisateur_id")
                != utilisateur_id
                or confirmation.get("signalement_id")
                != signalement_id
                or confirmation.get("motif")
                != "SIGNALEMENT_VALIDE"
                or type(credit) is not int
                or credit != tokens
                or type(solde) is not int
                or solde < 0
                or not isinstance(transaction_id, str)
                or not transaction_id.strip()
                or type(
                    confirmation.get("deja_credite")
                ) is not bool
            ):
                return self._enregistrer_echec(
                    evenement,
                    "CONFIRMATION_AUTH_INCOHERENTE",
                )

            repo_outbox.marquer_envoye(
                evenement_id=evenement["_id"],
                claim_id=evenement["claim_id"],
                maintenant=self._maintenant(),
                transaction_id=transaction_id,
            )

            log.info(
                "Evenement %s transmis avec succès",
                evenement["_id"],
            )

            return True

        if code == 204:
            return self._enregistrer_echec(
                evenement,
                "HTTP_204_CONFIRMATION_ABSENTE",
            )

        # Erreurs potentiellement temporaires.
        if (
            code in (408, 425, 429)
            or 500 <= code <= 599
        ):
            return self._enregistrer_echec(
                evenement,
                f"HTTP_{code}",
            )

        # Une réponse 202 ne garantit pas que
        # les tokens ont effectivement été crédités.
        if code == 202:

            return self._enregistrer_echec(
                evenement,
                "HTTP_202_CONFIRMATION_EN_ATTENTE",
            )

        # Les autres réponses nécessitent
        # une vérification du contrat ou des données.
        return self._enregistrer_echec(
            evenement,
            f"HTTP_{code}",
            permanent=True,
        )

    # ======================================
    # EXECUTION D'UN LOT
    # ======================================

    def poll_once(
        self,
        limit: int = 10,
        *,
        stop: threading.Event | None = None,
    ) -> int:
        """
        Examine un lot d'événements disponibles.

        Retourne le nombre de transmissions réussies.
        """

        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or limit < 1
        ):
            raise ValueError(
                "Taille du lot Outbox invalide"
            )

        repo_outbox.liberer_reservations_expirees(
            maintenant=self._maintenant(),
        )

        total = 0

        for _ in range(limit):

            if stop is not None and stop.is_set():
                break

            evenement = repo_outbox.reserver_evenement(
                maintenant=self._maintenant(),
            )

            if evenement is None:
                break

            try:

                succes = self.transmettre_evenement(
                    evenement
                )

                if succes:
                    total += 1

            except repo_outbox.ReservationOutboxPerdue:

                log.warning(
                    "Reservation Outbox perdue : %s",
                    evenement["_id"],
                )

            except Exception:

                log.exception(
                    "Erreur interne Outbox : %s",
                    evenement["_id"],
                )

                # Ne pas réinitialiser aveuglément
                # une réservation : l'appel HTTP
                # peut avoir déjà réussi.
                # La reprise normale s'en chargera.
                break

        return total

    # ======================================
    # BOUCLE PRINCIPALE
    # ======================================

    def run_forever(
        self,
        stop: threading.Event,
    ) -> None:
        """Exécute périodiquement le worker."""

        try:

            intervalle = (
                self.settings.OUTBOX_POLL_SECONDS
            )

            if not 0 < intervalle < float("inf"):
                raise ValueError(
                    "Intervalle Outbox invalide"
                )

            if not self.settings.OUTBOX_ENABLED:

                log.info(
                    "Worker Outbox désactivé"
                )

                return

            log.info(
                "Worker Outbox démarré"
            )

            while not stop.is_set():

                try:

                    total = self.poll_once(
                        stop=stop,
                    )

                    if total:

                        log.info(
                            "%d evenement(s) transmis",
                            total,
                        )

                except Exception:

                    log.exception(
                        "Erreur de polling Outbox"
                    )

                stop.wait(intervalle)

        finally:

            self.close()

            log.info(
                "Worker Outbox arrêté"
            )

    def close(self) -> None:
        """Ferme proprement le client HTTP."""

        self.client.close()
