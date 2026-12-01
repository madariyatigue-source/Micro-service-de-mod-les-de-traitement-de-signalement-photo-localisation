"""Objets partagés créés au démarrage (modèle, Maps, stockage) : évite les imports circulaires."""
state: dict = {}
