from app.services.parametres import (
    MAX_CONFIRMATEURS_RECOMPENSES,
    TOKENS_CONFIRMATION,
    TOKENS_PREMIER,
    TOKENS_ZONE_DEJA_SIGNALEE,
)


def calculer_tokens(rang: int) -> int:
    """rang = position du signalement validé dans la zone (1 = premier)."""

    if rang < 1:
        raise ValueError("Le rang commence à 1")

    if rang == 1:
        return TOKENS_PREMIER

    if rang <= 1 + MAX_CONFIRMATEURS_RECOMPENSES:
        return TOKENS_CONFIRMATION

    return TOKENS_ZONE_DEJA_SIGNALEE
