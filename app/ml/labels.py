"""Classes du modèle. Les noms de dossiers du dataset sont ces valeurs."""
WASTE = "dechets"   # ordures / pollution visibles
CLEAN = "propre"    # rien à signaler (rue propre, selfie, intérieur, véhicule...)
CLASSES = (WASTE, CLEAN)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
