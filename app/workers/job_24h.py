from datetime import datetime

from app.models.decision import Decision
from app.models.signalement_metier import SignalementMetier as Signalement, StatutSignalement
from app.models.zone import StatutZone, Zone
from app.services.decision import expirer_zone, traiter_signalement
from app.services.temps import est_expiree, normaliser_utc


def _tenir_a_jour(en_attente: list[Signalement],
                  s: Signalement | None,
                  decisions: list[Decision]) -> None:
    """Met à jour la liste des signalements en attente d'après les décisions."""
    for d in decisions:
        if d.statut == StatutSignalement.EN_ATTENTE:
            if any(x.id == d.signalement_id for x in en_attente):
                continue                      # retraitement : déjà présent
            if s is None or s.id != d.signalement_id:
                raise ValueError(
                    f"Décision en attente pour {d.signalement_id} : "
                    "signalement absent ou incohérent"
                )
            en_attente.append(s)
        else:
            en_attente[:] = [x for x in en_attente if x.id != d.signalement_id]

def executer_cycle(zones: list[Zone],
                   en_attente_par_zone: dict[str, list[Signalement]],
                   arrivees_par_zone: dict[str, list[Signalement]],
                   maintenant: datetime) -> list[Decision]:
    """Un passage du worker des 24h (Phase 5).

    - zones : zones à examiner ; seules celles en attente et expirées
      sont traitées.
    - en_attente_par_zone : signalements déjà en attente, par id de zone.
    - arrivees_par_zone : signalements reçus mais pas encore traités ;
      seuls ceux dont date_creation <= maintenant sont traités, et seuls
      les identifiants traités sont retirés de la liste.
    Précondition : les arrivées ont réussi les Phases 2 et 4.
    Modifie zones et listes en place ; l'appelant sauvegarde le tout de
    façon atomique. En cas d'exception, il doit abandonner les objets
    modifiés en mémoire et les recharger avant une nouvelle tentative.
    Retourne les décisions à renvoyer à ORO (Phase 8).
    """
    maintenant = normaliser_utc(maintenant)
    decisions: list[Decision] = []

    for zone in zones:
        if zone.statut != StatutZone.EN_ATTENTE:
            continue
        if not est_expiree(zone.date_creation, maintenant):
            continue

        attente = en_attente_par_zone.setdefault(zone.id, [])

        # 1. Les arrivées non traitées d'abord, dans l'ordre chronologique :
        #    une confirmation reçue avant l'échéance doit compter.
        toutes = arrivees_par_zone.get(zone.id, [])
        a_traiter = sorted(
            (x for x in toutes if normaliser_utc(x.date_creation) <= maintenant),
            key=lambda x: (normaliser_utc(x.date_creation), x.id),
        )
        traites: set[str] = set()
        for s in a_traiter:
            resultat = traiter_signalement(s, zone, attente, maintenant)
            _tenir_a_jour(attente, s, resultat)
            decisions.extend(resultat)
            traites.add(s.id)
        if zone.id in arrivees_par_zone:
            arrivees_par_zone[zone.id] = [
                x for x in toutes if x.id not in traites
            ]

        # 2. Puis l'expiration, si la zone est toujours seule.
        expirees = expirer_zone(zone, attente, maintenant)
        _tenir_a_jour(attente, None, expirees)
        decisions.extend(expirees)

    return decisions
