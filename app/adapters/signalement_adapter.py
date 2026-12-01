"""Adaptation réception -> métier, reconstituée depuis la revue validée."""
from app.models.signalement import Signalement
from app.models.signalement_metier import SignalementMetier, StatutSignalement
from app.services.temps import normaliser_utc

RAISON_UTILISATEUR_ABSENT = "UTILISATEUR_ABSENT"
_PIPELINE_VERS_STATUT = {
    "pre_valide": StatutSignalement.EN_ATTENTE,
    "en_cours_dev2": StatutSignalement.EN_ATTENTE,
    "en_attente": StatutSignalement.EN_ATTENTE,
    "valide": StatutSignalement.VALIDE,
    "rejete": StatutSignalement.NON_VALIDE,
}

class SignalementInvalide(ValueError):
    def __init__(self, raison: str, message: str):
        super().__init__(message)
        self.raison = raison


def _lire_tokens(sig_id: str, decision: dict) -> int:
    tokens = decision.get("tokens")
    if tokens is None:
        return 0
    if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0:
        raise ValueError(f"Signalement {sig_id} : tokens invalides ({tokens!r})")
    return tokens


def vers_metier(sig: Signalement, decision: dict | None = None) -> SignalementMetier:
    decision = decision or {}
    pipeline = sig.statut_pipeline
    statut = _PIPELINE_VERS_STATUT.get(pipeline)
    if statut is None:
        raise ValueError(f"Signalement {sig.id} : statut_pipeline {pipeline!r} non éligible")
    if decision and str(decision.get("signalement_id")) != sig.id:
        raise ValueError(f"Signalement {sig.id} : décision incompatible")
    utilisateur = (sig.user_id or "").strip()
    if not utilisateur:
        raise SignalementInvalide(RAISON_UTILISATEUR_ABSENT, f"Signalement {sig.id} : utilisateur absent")
    zone_id = decision.get("zone_id")
    zone_id = None if zone_id is None else str(zone_id)
    if zone_id is not None and not zone_id.strip():
        raise ValueError(f"Signalement {sig.id} : zone_id vide")
    if pipeline in ("pre_valide", "en_cours_dev2") and zone_id is not None:
        raise ValueError(f"Signalement {sig.id} : nouvelle arrivée déjà rattachée")
    if pipeline in ("en_attente", "valide") and not zone_id:
        raise ValueError(f"Signalement {sig.id} ({pipeline}) sans zone_id")
    tokens = _lire_tokens(sig.id, decision)
    if tokens and statut != StatutSignalement.VALIDE:
        raise ValueError(f"Signalement {sig.id} : tokens sans validation")
    raison_rejet = None
    if statut == StatutSignalement.NON_VALIDE:
        raison_rejet = decision.get("raison_metier") or decision.get("raison")
    image = sig.image or {}
    return SignalementMetier(
        id=sig.id, utilisateur_id=utilisateur,
        image_url=image.get("view_url") or sig.photo_url,
        latitude=sig.latitude, longitude=sig.longitude,
        date_creation=normaliser_utc(sig.created_at), statut=statut,
        raison_rejet=raison_rejet, zone_id=zone_id, tokens=tokens,
    )
