from datetime import datetime, timezone
from uuid import uuid4

from app.models.decision import Decision
from app.models.signalement_metier import SignalementMetier as Signalement, StatutSignalement
from app.models.zone import StatutZone, Zone
from app.services.parametres import SEUIL_CONFIRMATION, SEUIL_ZONE_DEJA_SIGNALEE
from app.services.temps import est_expiree, normaliser_utc
from app.services.tokens import calculer_tokens
from app.services.zones import trouver_zone

RAISON_ZONE_DEJA_SIGNALEE = "zone_deja_signalee"
RAISON_DOUBLON_UTILISATEUR = "doublon_utilisateur"
RAISON_COORDONNEES_INVALIDES = "coordonnees_invalides"
RAISON_SEUL_24H = "seul_depuis_24h"


def _decision(s: Signalement, zone: Zone, statut: StatutSignalement,
              raison: str | None = None, tokens: int = 0) -> Decision:
    return Decision(
        signalement_id=s.id,
        statut=statut,
        raison_rejet=raison,
        tokens=tokens,
        zone_id=zone.id,
        statut_zone=zone.statut,
    )


def _rejeter(s: Signalement, zone: Zone, raison: str) -> Decision:
    return _decision(s, zone, StatutSignalement.NON_VALIDE, raison)


def _valider(s: Signalement, zone: Zone) -> Decision:
    zone.nb_valides += 1
    tokens = calculer_tokens(zone.nb_valides)
    if zone.nb_valides >= SEUIL_ZONE_DEJA_SIGNALEE:
        zone.statut = StatutZone.DEJA_SIGNALEE
    return _decision(s, zone, StatutSignalement.VALIDE, tokens=tokens)


def _verifier_signalement(s: Signalement, zone: Zone) -> None:
    """Contrôle du signalement courant."""
    if s.statut != StatutSignalement.EN_ATTENTE:
        raise ValueError(f"Signalement {s.id} déjà traité ({s.statut.value})")
    if s.zone_id not in (None, zone.id):
        raise ValueError(
            f"Signalement {s.id} rattaché à une autre zone ({s.zone_id})"
        )


def _verifier_en_attente(zone: Zone, en_attente: list[Signalement]) -> None:
    """Contrôle de cohérence des signalements en attente d'une zone."""
    ids: set[str] = set()
    utilisateurs: set[str] = set()
    for item in en_attente:
        if item.id in ids:
            raise ValueError(f"Signalement {item.id} en double")
        ids.add(item.id)
        if item.utilisateur_id in utilisateurs:
            raise ValueError(
                f"Utilisateur {item.utilisateur_id} en double "
                "dans les signalements en attente"
            )
        utilisateurs.add(item.utilisateur_id)
        if item.statut != StatutSignalement.EN_ATTENTE:
            raise ValueError(f"Signalement {item.id} n'est pas en attente")
        if item.zone_id != zone.id:
            raise ValueError(
                f"Signalement {item.id} n'appartient pas à la zone {zone.id}"
            )

    if zone.statut == StatutZone.EN_ATTENTE:
        if utilisateurs != set(zone.utilisateurs_distincts):
            raise ValueError(
                f"Zone {zone.id} : utilisateurs en attente et "
                "utilisateurs_distincts incohérents"
            )
    elif en_attente:
        raise ValueError(
            f"Zone {zone.id} ({zone.statut.value}) ne peut pas "
            "avoir de signalements en attente"
        )


def rejeter_coordonnees_invalides(s: Signalement) -> Decision:
    """À appeler quand trouver_zone lève une ValueError."""
    return Decision(s.id, StatutSignalement.NON_VALIDE,
                    RAISON_COORDONNEES_INVALIDES, 0, None, None)


def trouver_ou_creer_zone(s: Signalement, zones: list[Zone]) -> Zone:
    """Phase 3 : rattache le signalement à une zone, ou en crée une."""
    zone = trouver_zone(s.latitude, s.longitude, zones)
    if zone is None:
        zone = Zone(id=uuid4().hex, latitude=s.latitude, longitude=s.longitude,
                    date_creation=normaliser_utc(s.date_creation))
    return zone


def expirer_zone(zone: Zone, en_attente: list[Signalement],
                 maintenant: datetime) -> list[Decision]:
    """Phase 5 : une zone restée seule au-delà du délai passe en
    faible_confiance et ses signalements en attente sont rejetés.
    Réutilisée par traiter_signalement et par le worker des 24h."""
    _verifier_en_attente(zone, en_attente)
    if zone.statut != StatutZone.EN_ATTENTE:
        return []
    if not est_expiree(zone.date_creation, maintenant):
        return []
    zone.statut = StatutZone.FAIBLE_CONFIANCE
    zone.date_modification = normaliser_utc(maintenant)
    return [_rejeter(item, zone, RAISON_SEUL_24H) for item in en_attente]


def _rouvrir_cycle(zone: Zone, s: Signalement) -> None:
    """Nouveau cycle de 24h ; date_creation = début du cycle courant."""
    if zone.nb_valides != 0:
        raise ValueError(
            f"Zone {zone.id} expirée avec {zone.nb_valides} signalement(s) "
            "validé(s) : incohérence"
        )
    zone.statut = StatutZone.EN_ATTENTE
    zone.utilisateurs_distincts = []
    zone.date_creation = normaliser_utc(s.date_creation)


def traiter_signalement(s: Signalement, zone: Zone,
                        en_attente: list[Signalement] | None = None,
                        maintenant: datetime | None = None) -> list[Decision]:
    """Phases 5, 6 et 7 pour un signalement qui arrive dans une zone.

    Précondition (orchestrateur) : le signalement a passé les Phases 2 et 4,
    et les signalements arrivent dans l'ordre chronologique de réception.
    `en_attente` = signalements en attente dans cette zone.
    `maintenant` ne sert qu'à date_modification (testabilité) ; le délai
    de 24h se mesure sur la date d'arrivée du signalement.
    Modifie `zone` et `s.zone_id` en place. En cas d'exception, l'appelant
    ne sauvegarde rien. Retourne une décision par signalement concerné.
    """
    en_attente = en_attente or []
    maintenant = normaliser_utc(maintenant or datetime.now(timezone.utc))
    _verifier_signalement(s, zone)
    _verifier_en_attente(zone, en_attente)

    # Retraitement : s est déjà en attente dans cette zone. On restitue
    # son état sans toucher à la zone ni attribuer de tokens.
    deja = next((item for item in en_attente if item.id == s.id), None)
    if deja is not None:
        if deja.utilisateur_id != s.utilisateur_id:
            raise ValueError(
                f"Signalement {s.id} : utilisateur différent de celui "
                "déjà en attente"
            )
        return [_decision(s, zone, StatutSignalement.EN_ATTENTE)]
    # Fin du retraitement

    # Phase 5 : le cycle précédent a-t-il expiré avant l'arrivée de s ?
    decisions = expirer_zone(zone, en_attente, normaliser_utc(s.date_creation))
    if zone.statut == StatutZone.FAIBLE_CONFIANCE:
        _rouvrir_cycle(zone, s)
        en_attente = []
    s.zone_id = zone.id

    # Phase 6 : zone saturée
    if zone.statut == StatutZone.DEJA_SIGNALEE:
        return decisions + [_rejeter(s, zone, RAISON_ZONE_DEJA_SIGNALEE)]

    # Prévention des doubles récompenses
    if s.utilisateur_id in zone.utilisateurs_distincts:
        return decisions + [_rejeter(s, zone, RAISON_DOUBLON_UTILISATEUR)]

    zone.utilisateurs_distincts.append(s.utilisateur_id)
    zone.date_modification = maintenant

    if len(zone.utilisateurs_distincts) < SEUIL_CONFIRMATION:
        return decisions + [_decision(s, zone, StatutSignalement.EN_ATTENTE)]

    zone.statut = StatutZone.CONFIRMEE

    # Validation dans l'ordre d'arrivée : le plus ancien a le rang 1
    a_traiter = sorted(
        en_attente + [s],
        key=lambda x: (normaliser_utc(x.date_creation), x.id),
    )
    confirmations = []
    for item in a_traiter:
        if zone.statut == StatutZone.DEJA_SIGNALEE:
            confirmations.append(_rejeter(item, zone, RAISON_ZONE_DEJA_SIGNALEE))
        else:
            confirmations.append(_valider(item, zone))

    for d in confirmations:      # ORO reçoit l'état final de la zone
        d.statut_zone = zone.statut
    return decisions + confirmations
