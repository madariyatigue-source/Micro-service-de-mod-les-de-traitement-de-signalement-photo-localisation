"""Point d'entrée FastAPI du microservice de validation ORO."""
import asyncio
import logging
import os
import secrets
import threading
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.staticfiles import StaticFiles

from . import db as database
from .config import get_settings
from .api_errors import installer_gestionnaires_erreurs
from .ml.predictor import build_predictor
from .routes.signalements import router as mobile_router
from .routes.suivi import router as suivi_router
from .services.storage import build_storage
from .state import state
from .models.decision import DecisionOut
from .models.signalement import SignalementIn
from .services.intake import get_decision, process_signalement, SignalementIntrouvable
from .services.maps import MapsClient
from .security import require_api_key
from .workers.listeners.signalement_listener import SignalementListener
from .workers.listeners.validation_metier_listener import ValidationMetierListener
from .workers.expiration_worker import ExpirationWorker
from .workers.outbox_worker import OutboxWorker

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("oro.main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise les ressources et pilote le cycle de vie des workers."""
    s = get_settings()
    stop = threading.Event()
    threads: list[threading.Thread] = []
    outbox = None
    outbox_started = False

    def demarrer(worker, nom: str) -> None:
        thread = threading.Thread(
            target=worker.run_forever,
            args=(stop,),
            name=nom,
            daemon=True,
        )
        thread.start()
        threads.append(thread)
        log.info("Worker démarré : %s", nom)

    try:
        state["predictor"] = build_predictor(s)
        state["maps"] = MapsClient(s)
        state["storage"] = build_storage(s)

        if database.ping():
            database.init_indexes()
        else:
            log.warning("MongoDB injoignable au démarrage")
            if s.LISTENER_ENABLED or s.DEV2_LISTENER_ENABLED or s.OUTBOX_ENABLED:
                raise RuntimeError("MongoDB requis pour démarrer les workers actifs")

        # Construire tous les workers avant de lancer les threads.
        workers = []
        if s.LISTENER_ENABLED:
            workers.append((SignalementListener(
                database.get_db(), state["predictor"], state["maps"], s,
                state["storage"],
            ), "prevalidation"))

        if s.DEV2_LISTENER_ENABLED:
            workers.append((ValidationMetierListener(), "validation-metier"))
            workers.append((ExpirationWorker(), "expiration"))

        if s.OUTBOX_ENABLED:
            outbox = OutboxWorker()
            workers.append((outbox, "outbox"))

        for worker, nom in workers:
            demarrer(worker, nom)
            if worker is outbox:
                outbox_started = True

        yield

    finally:
        stop.set()
        # Ne pas bloquer la boucle asyncio pendant la fin des traitements.
        # La connexion MongoDB doit rester ouverte jusqu'à leur arrêt.
        for thread in threads:
            await asyncio.to_thread(thread.join)
            log.info("Worker arrêté : %s", thread.name)

        # Le worker Outbox ferme lui-même son client HTTP dans run_forever.
        # S'il a été construit mais jamais lancé, le fermer ici.
        if outbox is not None and not outbox_started:
            outbox.close()

        database.close_client()
        state.clear()


app = FastAPI(title="ORO - Service de validation des signalements", version="1.0.0",
              lifespan=lifespan)
installer_gestionnaires_erreurs(app)
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")
os.makedirs(get_settings().LOCAL_UPLOAD_DIR, exist_ok=True)
app.mount("/uploads", StaticFiles(directory=get_settings().LOCAL_UPLOAD_DIR), name="uploads")   # photos du stockage local
app.include_router(mobile_router)
app.include_router(suivi_router)


@app.get("/")
def root():
    return {"service": "oro-validation-service", "docs": "/docs", "health": "/health"}


@app.get("/health")
def health():
    return {"status": "ok", "mongodb": database.ping(), "model": state["predictor"].info()}


@app.get("/v1/ml/model-info", dependencies=[Depends(require_api_key)])
def model_info():
    return state["predictor"].info()


@app.post("/v1/signalements/pre-validate", response_model=DecisionOut, dependencies=[Depends(require_api_key)])
def pre_validate_payload(body: SignalementIn):
    """Mode push : ORO envoie le signalement ; il est enregistré (s'il n'existe pas) puis pré-validé."""
    db, s = database.get_db(), get_settings()
    doc = body.to_mongo()
    db[s.COL_SIGNALEMENTS].update_one({"_id": doc["_id"]}, {"$setOnInsert": doc}, upsert=True)
    return process_signalement(db, body.signalement_id, state["predictor"], state["maps"], s, storage=state["storage"])


@app.post("/v1/signalements/{signalement_id}/pre-validate", response_model=DecisionOut,
          dependencies=[Depends(require_api_key)])
def pre_validate_by_id(signalement_id: str, force: bool = False):
    """Mode pull : le signalement existe déjà dans MongoDB (collection signalements)."""
    try:
        return process_signalement(database.get_db(), signalement_id, state["predictor"], state["maps"],
                                   get_settings(), force=force, storage=state["storage"])
    except SignalementIntrouvable:
        raise HTTPException(404, "Signalement introuvable")


@app.get("/v1/signalements/{signalement_id}/decision", response_model=DecisionOut,
         dependencies=[Depends(require_api_key)])
def read_decision(signalement_id: str):
    d = get_decision(database.get_db(), signalement_id)
    if d is None:
        raise HTTPException(404, "Aucune décision pour ce signalement")
    return d


@app.post("/v1/listener/run-once", dependencies=[Depends(require_api_key)])
def run_listener_once(limit: int = 10):
    """Déclenche un cycle de récupération (utile pour les démonstrations et les cron externes)."""
    listener = SignalementListener(database.get_db(), state["predictor"], state["maps"], get_settings(), state["storage"])
    return {"traites": listener.poll_once(limit)}
