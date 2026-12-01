"""Routes consommées par le terminal mobile ORO (contrat « Directives des routes API »).

  POST /api/v1/signalements                       (multipart/form-data) -> 201
  GET  /api/v1/signalements?utilisateur_id={id}   liste des signalements d'un utilisateur

La validation (image, GPS) s'exécute juste après la réponse ; le mobile suit le statut avec le GET.
Le PATCH /api/v1/signalements/{id}/statut et l'attribution des Green Tokens appartiennent au service Green Tokens
(section 3 du contrat) : ils modifient les champs `statut` et `green_token_attribue` du même document MongoDB.
"""
import logging
import math
from datetime import datetime

from bson import ObjectId
from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Query, UploadFile

from .. import db as database
from ..config import get_settings
from ..models.signalement import utcnow
from ..services.photo import PhotoError, decode_photo
from ..services.storage import StorageError
from ..state import state
from ..security import require_user, verifier_proprietaire
from ..workers.listeners.signalement_listener import SignalementListener

log = logging.getLogger("oro.routes")
router = APIRouter(prefix="/api/v1", tags=["Terminal mobile"])
JPEG_MAGIC = b"\xff\xd8\xff"


def _err(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status, detail={"code": code, "message": message})


def _verifier_avis_ia(est_valide: bool | None, classe: str | None, confiance: float | None) -> None:
    """Avis local consultatif (note d'intégration du 29 novembre 2026).

    Compatibilité historique : les trois champs peuvent être absents ensemble.
    Dès qu'un avis est fourni, ses trois champs doivent être cohérents.
    """
    if est_valide is None and classe is None and confiance is None:
        return
    if est_valide is None or classe is None or confiance is None:
        raise _err(422, "IA_AVIS_INCOMPLET", "Les trois champs IA doivent être fournis ensemble")
    if not classe.strip():
        raise _err(422, "IA_CLASSE_INVALIDE", "ia_classe doit être non vide")
    if not math.isfinite(confiance) or not 0 <= confiance <= 1:
        raise _err(422, "IA_CONFIANCE_INVALIDE", "ia_confiance doit appartenir à [0, 1]")
    if est_valide and confiance < 0.65:
        raise _err(422, "IA_AVIS_INCOHERENT", "Un avis positif exige un score supérieur ou égal à 0,65")


def _iso_z(dt: datetime | None) -> str | None:
    return None if dt is None else dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _image(doc: dict) -> dict | None:
    if doc.get("image"):
        return doc["image"]
    if doc.get("photo_url"):                                  # anciens documents
        return {"provider": "external", "file_id": None, "view_url": doc["photo_url"]}
    return None


def serialize(doc: dict, detail: bool = False) -> dict:
    out = {
        "id": str(doc["_id"]),
        "utilisateur_id": doc.get("utilisateur_id", doc.get("user_id")),
        "statut": doc.get("statut", "EN_TRAITEMENT"),
        "green_token_attribue": bool(doc.get("green_token_attribue", False)),
        "image": _image(doc),
        "date_creation": _iso_z(doc.get("date_creation") or doc.get("created_at")),
    }
    if detail:                                                # champs en plus pour l'écran de suivi du mobile
        out.update({"latitude": doc.get("latitude"), "longitude": doc.get("longitude"),
                    "raison_rejet": doc.get("raison_rejet"), "commentaire": doc.get("commentaire")})
    return out


def _validate_in_background(sig_id: str) -> None:
    """Validation immédiate. Si elle échoue, le listener (ou /v1/listener/run-once) reprendra le signalement."""
    try:
        SignalementListener(database.get_db(), state["predictor"], state["maps"], get_settings(),
                            state["storage"]).process_id(sig_id)
    except Exception:  # noqa: BLE001
        log.exception("validation immédiate impossible pour %s", sig_id)


@router.post("/signalements", status_code=201)
def create_signalement(
    background: BackgroundTasks,
    photo: UploadFile = File(..., description="image/jpeg"),
    utilisateur_id: str = Form(...),
    latitude: float = Form(...),
    longitude: float = Form(...),
    ia_est_valide: bool | None = Form(None),
    ia_classe: str | None = Form(None),
    ia_confiance: float | None = Form(None),
    identite: str = Depends(require_user),
):
    s = get_settings()
    uid = utilisateur_id.strip()
    if not uid or len(uid) > 100:
        raise _err(422, "UTILISATEUR_INVALIDE", "utilisateur_id vide ou trop long")
    verifier_proprietaire(uid, identite)
    if not (math.isfinite(latitude) and math.isfinite(longitude)) or not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise _err(422, "COORDONNEES_INVALIDES", "latitude/longitude hors limites")
    _verifier_avis_ia(ia_est_valide, ia_classe, ia_confiance)

    limit = int(s.MAX_PHOTO_MB * 1024 * 1024)
    data = photo.file.read(limit + 1)
    if len(data) > limit:
        raise _err(413, "IMAGE_TROP_GRANDE", f"photo > {s.MAX_PHOTO_MB} Mo")
    if not data.startswith(JPEG_MAGIC):                       # on se fie au contenu, pas au Content-Type déclaré
        raise _err(415, "FORMAT_NON_SUPPORTE", "la photo doit être au format JPEG")
    try:
        decode_photo(data, s)
    except PhotoError as e:
        raise _err(413 if e.reason == "IMAGE_TROP_GRANDE" else 422, e.reason, e.detail or "photo inutilisable")

    oid = ObjectId()
    try:
        image = state["storage"].save(data, f"{oid}.jpg", "image/jpeg")
    except StorageError as exc:
        log.error("stockage indisponible : %s", exc)
        raise _err(502, "STOCKAGE_INDISPONIBLE", "impossible d'enregistrer la photo, réessayez plus tard")

    now = utcnow()
    doc = {
        "_id": oid, "utilisateur_id": uid,
        "latitude": latitude, "longitude": longitude,
        "location": {"type": "Point", "coordinates": [longitude, latitude]},   # GeoJSON : [longitude, latitude]
        "statut": "EN_TRAITEMENT", "green_token_attribue": False,
        "image": image, "date_creation": now,
        "statut_pipeline": "nouveau", "attempts": 0,
    }
    if any(v is not None for v in (ia_est_valide, ia_classe, ia_confiance)):
        doc["ia_embarquee"] = {"est_valide": ia_est_valide, "classe": ia_classe, "confiance": ia_confiance}
    try:
        database.get_db()[s.COL_SIGNALEMENTS].insert_one(doc)
    except Exception as exc:  # noqa: BLE001
        log.exception("insertion MongoDB impossible")
        state["storage"].delete(image)                        # évite une photo orpheline
        raise _err(503, "BASE_INDISPONIBLE", "service momentanément indisponible") from exc

    if s.VALIDATE_ON_UPLOAD:
        background.add_task(_validate_in_background, str(oid))
    return serialize(doc)


@router.get("/signalements")
def list_signalements(
    utilisateur_id: str = Query(..., min_length=1),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    identite: str = Depends(require_user),
):
    verifier_proprietaire(utilisateur_id, identite)
    col = database.get_db()[get_settings().COL_SIGNALEMENTS]
    cursor = (col.find({"$or": [{"utilisateur_id": identite},
                           {"utilisateur_id": {"$exists": False}, "user_id": identite}]})
              .sort([("date_creation", -1), ("_id", -1)]).skip(offset).limit(limit))
    return [serialize(d, detail=True) for d in cursor]
