"""Consultation interne de l'état global d'un signalement ORO."""

from fastapi import APIRouter, Depends, HTTPException

from app.config import get_settings
from app.db import get_db
from app.services.intake import rechercher_signalement
from app.security import require_api_key


router = APIRouter(
    prefix="/v1",
    tags=["Suivi interne"],
    dependencies=[Depends(require_api_key)],
)


@router.get("/signalements/{signalement_id}/suivi")
def suivre_signalement(signalement_id: str) -> dict:
    """Lecture seule : prévalidation, métier, zone et transmission GT."""
    s = get_settings()
    db = get_db()
    try:
        sig = rechercher_signalement(db, signalement_id, s)
    except ValueError as exc:
        raise HTTPException(409, "Identifiant de signalement ambigu") from exc
    if sig is None:
        raise HTTPException(404, "Signalement introuvable")

    sid = str(sig["_id"])
    decision = db[s.COL_DECISIONS].find_one({"signalement_id": sid}) or {}
    zone_id = decision.get("zone_id")
    zone = None
    if zone_id is not None:
        zone = db[s.COL_ZONES].find_one({"_id": zone_id})
    evenement = db[s.COL_OUTBOX].find_one({"_id": f"green_tokens:{sid}"})

    return {
        "signalement_id": sid,
        "statut_pipeline": sig.get("statut_pipeline", "nouveau"),
        "statut_mobile": sig.get("statut", "EN_TRAITEMENT"),
        "date_creation": sig.get("date_creation") or sig.get("created_at"),
        "raison_rejet": sig.get("raison_rejet"),
        "prevalidation": {
            "statut": decision.get("statut"),
            "raison": decision.get("raison"),
            "waste_score": decision.get("waste_score"),
            "model_version": decision.get("model_version"),
            "gps": decision.get("gps"),
            "etapes": decision.get("etapes", []),
        },
        "validation_metier": {
            "statut": decision.get("statut_metier"),
            "raison": decision.get("raison_metier"),
            "zone_id": str(zone_id) if zone_id is not None else None,
            "statut_zone_decision": decision.get("statut_zone"),
        },
        "zone": None if zone is None else {
            "id": str(zone["_id"]),
            "statut_actuel": zone.get("statut"),
            "nb_valides": zone.get("nb_valides"),
        },
        "recompense": {
            "tokens_calcules": decision.get("tokens")
                if decision.get("statut_metier") is not None else None,
            "green_token_attribue": bool(sig.get("green_token_attribue", False)),
            "statut_transmission": evenement.get("statut") if evenement else None,
            "tentatives": evenement.get("tentatives") if evenement else None,
            "sent_at": evenement.get("sent_at") if evenement else None,
        },
    }
