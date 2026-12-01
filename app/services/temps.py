from datetime import datetime, timezone

from app.services.parametres import DELAI_ATTENTE


def normaliser_utc(date: datetime) -> datetime:
    """Normalise une date au format UTC."""

    if date.utcoffset() is None:
        return date.replace(tzinfo=timezone.utc)

    return date.astimezone(timezone.utc)


def date_expiration(date_creation: datetime) -> datetime:
    """Calcule la date limite de confirmation."""

    return normaliser_utc(date_creation) + DELAI_ATTENTE


def est_expiree(
    date_creation: datetime,
    maintenant: datetime | None = None
) -> bool:
    """Vérifie si le délai de confirmation est dépassé."""

    if maintenant is None:
        maintenant = datetime.now(timezone.utc)

    maintenant = normaliser_utc(maintenant)

    return maintenant >= date_expiration(date_creation)
