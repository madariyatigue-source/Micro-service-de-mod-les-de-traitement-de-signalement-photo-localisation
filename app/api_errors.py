"""Gestion centralisée des erreurs HTTP du microservice ORO."""
import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pymongo.errors import ConnectionFailure, ExecutionTimeout, WTimeoutError

from .services.intake import (
    PrevalidationIndisponible,
    ReservationPrevalidationPerdue,
)
from .repositories.signalements import ReservationPerdue
from .repositories.decisions import DecisionIncoherente
from .repositories.outbox import EvenementIncoherent, ReservationOutboxPerdue

log = logging.getLogger("oro.api_errors")


def _reponse(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"detail": {"code": code, "message": message}},
    )


async def _prevalidation_indisponible(request: Request, exc: Exception):
    return _reponse(409, "PREVALIDATION_INDISPONIBLE",
                    "Le signalement ne peut pas être prévalidé actuellement.")


async def _reservation_perdue(request: Request, exc: Exception):
    return _reponse(409, "RESERVATION_PERDUE",
                    "Le traitement ne possède plus sa réservation. Consultez le suivi.")


async def _base_indisponible(request: Request, exc: Exception):
    log.warning("MongoDB : %s", type(exc).__name__)
    return _reponse(503, "BASE_INDISPONIBLE",
                    "Service de données momentanément indisponible.")


async def _requete_invalide(request: Request, exc: RequestValidationError):
    # Conserver la liste detail de FastAPI, sans les valeurs saisies ni le contexte brut.
    erreurs = [
        {"loc": list(e.get("loc", ())),
         "type": str(e.get("type", "validation_error")),
         "msg": "Champ manquant" if e.get("type") == "missing" else "Valeur invalide"}
        for e in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": erreurs})


async def _erreur_interne(request: Request, exc: Exception):
    # Ne pas journaliser le message brut : il peut contenir des données sensibles.
    log.error("Erreur interne API : %s (%s)", type(exc).__name__, request.method)
    return _reponse(500, "ERREUR_INTERNE", "Une erreur interne est survenue.")


def installer_gestionnaires_erreurs(app: FastAPI) -> None:
    """À appeler une fois après la construction de l'application FastAPI."""
    app.add_exception_handler(PrevalidationIndisponible, _prevalidation_indisponible)
    for classe in (ReservationPrevalidationPerdue, ReservationPerdue, ReservationOutboxPerdue):
        app.add_exception_handler(classe, _reservation_perdue)
    for classe in (ConnectionFailure, ExecutionTimeout, WTimeoutError):
        app.add_exception_handler(classe, _base_indisponible)
    app.add_exception_handler(RequestValidationError, _requete_invalide)
    for classe in (DecisionIncoherente, EvenementIncoherent, Exception):
        app.add_exception_handler(classe, _erreur_interne)
    # HTTPException conserve le traitement FastAPI natif : detail et headers existants.
