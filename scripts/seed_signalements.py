"""Insère des signalements de démonstration dans MongoDB (collection `signalements`).

  python scripts/seed_signalements.py            # insère 8 signalements « nouveaux »
  python scripts/seed_signalements.py --reset    # vide signalements + décisions avant
Puis : POST /v1/listener/run-once (ou LISTENER_ENABLED=true) pour les faire pré-valider.
Les photos sont servies par l'API : http://127.0.0.1:8000/static/dechets_N.jpg
"""
import argparse
import sys
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import db as database  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.models.signalement import utcnow  # noqa: E402

BASE = "http://127.0.0.1:8000/static"
# (identifiant, latitude, longitude, photo, âge en heures, commentaire)
CASES = [
    ("demo-ekounou-1", 3.8200, 11.5380, "dechets_1.jpg", 3.0, "valide attendu"),
    ("demo-ekounou-2", 3.8201, 11.5381, "dechets_2.jpg", 2.5, "valide attendu"),
    ("demo-mokolo-1", 3.8727, 11.5042, "dechets_3.jpg", 2.0, "valide attendu"),
    ("demo-douala", 4.0511, 9.7679, "dechets_1.jpg", 1.0, "rejet : hors Yaoundé"),
    ("demo-zero", 0.0, 0.0, "dechets_2.jpg", 1.0, "rejet : coordonnées invalides"),
    ("demo-photo-absente", 3.8480, 11.5021, "inexistante.jpg", 1.0, "rejet : image illisible"),
    ("demo-futur", 3.8480, 11.5021, "dechets_3.jpg", -48.0, "rejet : date dans le futur"),
    ("demo-bastos", 3.8940, 11.5130, "dechets_1.jpg", 0.5, "valide attendu"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true")
    a = ap.parse_args()
    s, db = get_settings(), database.get_db()
    database.init_indexes(db)
    if a.reset:
        db[s.COL_SIGNALEMENTS].delete_many({"_id": {"$regex": "^demo-"}})
        db[s.COL_DECISIONS].delete_many({"signalement_id": {"$regex": "^demo-"}})
    now = utcnow()
    for sid, lat, lon, photo, age_h, note in CASES:
        db[s.COL_SIGNALEMENTS].update_one({"_id": sid}, {"$setOnInsert": {
            "_id": sid, "utilisateur_id": f"user-{sid}", "photo_url": f"{BASE}/{photo}", "latitude": lat, "longitude": lon,
            "location": {"type": "Point", "coordinates": [lon, lat]},   # GeoJSON : [longitude, latitude]
            "date_creation": now - timedelta(hours=age_h), "statut": "EN_TRAITEMENT", "green_token_attribue": False,
            "statut_pipeline": "nouveau", "attempts": 0}}, upsert=True)
        print(f"{sid:20} {note}")
    print(f"\n{len(CASES)} signalements dans {s.MONGODB_DB}.{s.COL_SIGNALEMENTS}")


if __name__ == "__main__":
    main()
