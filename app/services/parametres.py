from datetime import timedelta

# Validation géographique
RAYON_ZONE_M = 100

# Validation collaborative
SEUIL_CONFIRMATION = 2
SEUIL_ZONE_DEJA_SIGNALEE = 5

# Validation temporelle
DELAI_ATTENTE = timedelta(hours=24)

# Green Tokens
TOKENS_PREMIER = 10
TOKENS_CONFIRMATION = 2
TOKENS_ZONE_DEJA_SIGNALEE = 0
MAX_CONFIRMATEURS_RECOMPENSES = 4  # indépendant du seuil de saturation
