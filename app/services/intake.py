"""Pré-validation d'un signalement : Phase 1 (contrôles), Phase 2 (image), Phase 4 (GPS / Maps).

Statut visible par le mobile (`statut`) : EN_TRAITEMENT à la création ; REJETE si rejeté ici ; VALIDE / TRAITE
sont posés plus tard (Dév 2 / équipe de traitement). Contrat avec le Dév 2 : à la sortie, le signalement a `statut_pipeline` = "pre_valide" (le Dév 2 prend
le relais : zones, temps, tokens) ou "rejete" (traitement terminé). Les phases 3, 5, 6, 7 ne sont pas ici.
"""
import logging
from uuid import uuid4
from pymongo import ReturnDocument
from datetime import datetime, timedelta

from pymongo.database import Database

from ..config import Settings, get_settings
from ..ml.predictor import BasePredictor
from ..models.decision import PRE_VALIDE, REJETE, DecisionOut, Etape, PreValidation
from ..models.signalement import Signalement, to_object_id, utcnow
from .gps import validate_gps
from .maps import MapsClient
from .photo import PhotoError, decode_photo, load_photo
from .storage import StorageBackend, build_storage

log = logging.getLogger("oro.intake")


def validate_signalement(sig: Signalement, predictor: BasePredictor, maps: MapsClient,
                         settings: Settings | None = None, now: datetime | None = None,
                         storage: StorageBackend | None = None) -> PreValidation:
    """Calcul pur (aucun accès base) : retourne la décision de pré-validation."""
    s = settings or get_settings()
    now = now or utcnow()
    etapes: list[Etape] = []

    def reject(reason: str, **extra) -> PreValidation:
        return PreValidation(statut=REJETE, raison=reason, etapes=etapes, **extra)

    # Phase 1 - contrôles des données reçues
    if sig.created_at > now + timedelta(minutes=5):
        etapes.append(Etape(phase=1, nom="Récupération", ok=False, detail="date dans le futur"))
        return reject("DATE_INVALIDE")
    if not sig.photo_url and not sig.image:
        etapes.append(Etape(phase=1, nom="Récupération", ok=False, detail="photo absente"))
        return reject("PHOTO_MANQUANTE")
    etapes.append(Etape(phase=1, nom="Récupération", ok=True))

    # Chargement de la photo
    try:
        if sig.image and sig.image.get("provider"):
            # StorageError (Drive indisponible) n'est volontairement pas attrapée : traitement retenté plus tard
            photo = decode_photo((storage or build_storage(s)).read(sig.image), s)
        else:
            photo = load_photo(sig.photo_url, s)
    except PhotoError as e:
        etapes.append(Etape(phase=2, nom="Image", ok=False, detail=e.detail or e.reason))
        return reject(e.reason)

    # Phase 2 - modèle d'image
    pred = predictor.predict(photo.image)
    meta = {"waste_score": round(pred.score, 4), "model_version": pred.model_version}
    if sig.ia_embarquee:                       # pré-analyse du téléphone : enregistrée, comparée, jamais crue
        ia = dict(sig.ia_embarquee)
        if ia.get("est_valide") is not None:
            ia["concordance"] = bool(ia["est_valide"]) == pred.is_waste
        meta["ia_embarquee"] = ia
    if not pred.is_waste:
        etapes.append(Etape(phase=2, nom="Image", ok=False,
                            detail=f"score {pred.score:.3f} < seuil {pred.threshold:.3f}"))
        return reject("AUCUNE_ORDURE_DETECTEE", **meta)
    etapes.append(Etape(phase=2, nom="Image", ok=True, detail=f"score {pred.score:.3f}"))

    # Phase 4 - GPS + Maps
    gps = validate_gps(sig.latitude, sig.longitude, sig.created_at, photo.exif, maps, s)
    gps_info = {"adresse": gps.address, **gps.details}
    if not gps.ok:
        etapes.append(Etape(phase=4, nom="GPS / Maps", ok=False, detail=gps.reason))
        return reject(gps.reason, gps=gps_info, **meta)
    etapes.append(Etape(phase=4, nom="GPS / Maps", ok=True, detail=gps.address))
    return PreValidation(statut=PRE_VALIDE, raison=None, gps=gps_info, etapes=etapes, **meta)


# ==========================================
# RESERVATION ET PROTECTION DE LA PREVALIDATION
# ==========================================

NOUVEAU = "nouveau"
EN_COURS = "en_cours_dev1"
ERREUR = "erreur"

_IS_NEW = {
    "$or": [
        {"statut_pipeline": NOUVEAU},
        {"statut_pipeline": {"$exists": False}},
    ]
}


class ReservationPrevalidationPerdue(RuntimeError):
    """La réservation n'appartient plus au traitement courant."""


class PrevalidationIndisponible(RuntimeError):
    """Le signalement ne peut pas être prévalidé actuellement."""

class SignalementIntrouvable(LookupError):
    """Le signalement demandé n'existe pas."""

def rechercher_signalement(
    db: Database, sig_id, settings: Settings | None = None,
) -> dict | None:
    """Recherche un signalement sans ambiguïté d'identifiant."""
    s = settings or get_settings()
    documents = list(db[s.COL_SIGNALEMENTS].find({
        "_id": {"$in": [sig_id, str(sig_id), to_object_id(sig_id)]}
    }).limit(2))
    if len(documents) > 1:
        raise ValueError(f"Identifiant ambigu : {sig_id}")
    return documents[0] if documents else None


def reserver_prevalidation(
    db: Database, settings: Settings | None = None, sig_id=None,
) -> dict | None:
    """Réserve atomiquement un nouveau signalement."""
    s = settings or get_settings()
    filtre = {
        "$and": [
            _IS_NEW,
            {"$or": [
                {"attempts": {"$exists": False}},
                {"attempts": {"$lt": s.MAX_ATTEMPTS}},
            ]},
        ]
    }
    if sig_id is not None:
        document = rechercher_signalement(db, sig_id, s)
        if document is None:
            return None
        filtre["_id"] = document["_id"]

    return db[s.COL_SIGNALEMENTS].find_one_and_update(
        filtre,
        {
            "$set": {
                "statut_pipeline": EN_COURS,
                "claimed_at": utcnow(),
                "claim_id": uuid4().hex,
            },
            "$inc": {"attempts": 1},
        },
        sort=[("date_creation", 1), ("created_at", 1), ("_id", 1)],
        return_document=ReturnDocument.AFTER,
    )


def liberer_prevalidation(
    db: Database, document: dict, erreur: str,
    settings: Settings | None = None,
) -> bool:
    """Libère uniquement la réservation encore possédée."""
    s = settings or get_settings()
    statut = ERREUR if document.get("attempts", 0) >= s.MAX_ATTEMPTS else NOUVEAU
    resultat = db[s.COL_SIGNALEMENTS].update_one(
        {
            "_id": document["_id"],
            "statut_pipeline": EN_COURS,
            "claim_id": document["claim_id"],
        },
        {
            "$set": {
                "statut_pipeline": statut,
                "derniere_erreur": str(erreur)[:500],
            },
            "$unset": {"claimed_at": "", "claim_id": ""},
        },
    )
    return resultat.matched_count == 1


# ==========================================
# SAUVEGARDE TRANSACTIONNELLE
# ==========================================


def save_decision(
    db: Database, sig_id, result: PreValidation,
    settings: Settings | None = None, *, claim_id: str,
) -> None:
    """Enregistre atomiquement la prévalidation."""
    s = settings or get_settings()
    if result.statut not in (PRE_VALIDE, REJETE):
        raise ValueError("Statut de prévalidation invalide")
    if not claim_id:
        raise ValueError("Identifiant de réservation obligatoire")
    now = utcnow()

    def transaction(session):
        filtre = {
            "_id": sig_id,
            "statut_pipeline": EN_COURS,
            "claim_id": claim_id,
        }
        document = db[s.COL_SIGNALEMENTS].find_one(filtre, session=session)
        if document is None:
            raise ReservationPrevalidationPerdue(f"Reservation perdue : {sig_id}")

        existante = db[s.COL_DECISIONS].find_one(
            {"signalement_id": str(sig_id)}, session=session,
        )
        if existante is not None and (
            existante.get("statut_metier") is not None
            or existante.get("zone_id") is not None
            or existante.get("statut_zone") is not None
            or existante.get("tokens", 0) != 0
        ):
            raise PrevalidationIndisponible(f"Validation métier déjà engagée : {sig_id}")

        doc = result.model_dump()
        db[s.COL_DECISIONS].update_one(
            {"signalement_id": str(sig_id)},
            {
                "$set": {**doc, "updated_at": now},
                "$setOnInsert": {
                    "signalement_id": str(sig_id),
                    "tokens": 0,
                    "zone_id": None,
                    "created_at": now,
                },
            },
            upsert=True,
            session=session,
        )
        update = {"statut_pipeline": result.statut, "pre_validation_at": now}
        if result.statut == REJETE:
            update.update({"statut": "REJETE", "raison_rejet": result.raison})

        resultat = db[s.COL_SIGNALEMENTS].update_one(
            filtre,
            {
                "$set": update,
                "$unset": {"claim_id": "", "claimed_at": "", "derniere_erreur": ""},
            },
            session=session,
        )
        if resultat.matched_count != 1:
            raise ReservationPrevalidationPerdue(f"Reservation perdue : {sig_id}")

    with db.client.start_session() as session:
        session.with_transaction(transaction)


# ==========================================
# CONSULTATION DES DECISIONS
# ==========================================


def get_decision(db: Database, sig_id, settings: Settings | None = None) -> DecisionOut | None:
    s = settings or get_settings()
    doc = db[s.COL_DECISIONS].find_one({"signalement_id": str(sig_id)})
    if not doc:
        return None
    doc.pop("_id", None)
    if doc.get("zone_id") is not None:
        doc["zone_id"] = str(doc["zone_id"])
    return DecisionOut(**doc)


# ==========================================
# TRAITEMENT D'UNE RESERVATION
# ==========================================


def traiter_prevalidation_reservee(
    db: Database, document: dict, predictor: BasePredictor, maps: MapsClient,
    settings: Settings | None = None, storage: StorageBackend | None = None,
) -> DecisionOut:
    """Prévalide un signalement déjà réservé."""
    s = settings or get_settings()
    claim_id = document["claim_id"]
    courant = db[s.COL_SIGNALEMENTS].find_one({
        "_id": document["_id"],
        "statut_pipeline": EN_COURS,
        "claim_id": claim_id,
    })
    if courant is None:
        raise ReservationPrevalidationPerdue(f"Reservation perdue : {document['_id']}")

    date = courant.get("date_creation")
    if date is None:
        date = courant.get("created_at")
    if not isinstance(date, datetime):
        result = PreValidation(
            statut=REJETE,
            raison="DATE_INVALIDE",
            etapes=[Etape(phase=1, nom="Récupération", ok=False,
                          detail="Date de réception absente ou invalide")],
        )
    else:
        sig = Signalement.from_mongo(courant)
        # Google Drive, IA et GPS restent hors transaction.
        result = validate_signalement(sig, predictor, maps, s, storage=storage)

    save_decision(db, courant["_id"], result, s, claim_id=claim_id)
    decision = get_decision(db, courant["_id"], s)
    if decision is None:
        raise RuntimeError("Décision introuvable après sauvegarde")
    log.info("Signalement %s -> %s (%s)", courant["_id"], result.statut, result.raison)
    return decision


# ==========================================
# POINT D'ENTREE DE L'API
# ==========================================


def process_signalement(
    db: Database, sig_id, predictor: BasePredictor, maps: MapsClient,
    settings: Settings | None = None, force: bool = False,
    storage: StorageBackend | None = None,
) -> DecisionOut:
    """Prévalide un nouveau signalement. force ne contourne plus les protections."""
    s = settings or get_settings()
    document = rechercher_signalement(db, sig_id, s)
    if document is None:
        raise SignalementIntrouvable(f"Signalement introuvable : {sig_id}")

    statut = document.get("statut_pipeline", NOUVEAU)
    if statut != NOUVEAU:
        existing = get_decision(db, document["_id"], s)
        if existing is not None:
            return existing
        raise PrevalidationIndisponible(f"Signalement non disponible : {statut}")

    reservation = reserver_prevalidation(db, s, sig_id=document["_id"])
    if reservation is None:
        existing = get_decision(db, document["_id"], s)
        if existing is not None:
            return existing
        raise PrevalidationIndisponible(f"Signalement déjà réservé : {sig_id}")

    try:
        return traiter_prevalidation_reservee(db, reservation, predictor, maps, s, storage)
    except Exception as exc:
        try:
            liberer_prevalidation(db, reservation, type(exc).__name__, s)
        except Exception:
            log.exception("Impossible de libérer la prévalidation %s", sig_id)
        raise
