# ORO - Microservice Réception & Validation des signalements (partie Développeur 1)

Récupération des signalements (MongoDB Atlas), validation de l'image (modèle ML) et validation GPS / Maps.
Le Dév 2 prend le relais pour les zones, la validation temporelle et les Green Tokens (voir `docs/CONTRAT_DEV1_DEV2.md`).

## Structure
```
oro-validation-service/
├── app/
│   ├── main.py                 API FastAPI (routes, démarrage, clé d'API)
│   ├── config.py               lecture de .env
│   ├── db.py                   connexion MongoDB Atlas + index
│   ├── routes/signalements.py  routes du terminal mobile : POST/GET /api/v1/signalements (docs/CONTRAT_MOBILE.md)
│   ├── models/                 signalement.py, decision.py  (zone.py : contrat minimal, propriété du Dév 2)
│   ├── services/
│   │   ├── intake.py           pré-validation : phases 1, 2, 4 + écriture de la décision
│   │   ├── gps.py, geo.py      validation GPS, distances
│   │   ├── maps.py             API Maps (Google / OpenStreetMap), cache, limite de débit
│   │   ├── storage.py          stockage des photos : local ou Google Drive
│   │   ├── exif.py, photo.py   lecture EXIF, chargement sécurisé de la photo
│   ├── ml/
│   │   ├── dataset.py          préparation du dataset (vérification, doublons, séparation)
│   │   ├── train.py            entraînement MobileNetV2 (transfert d'apprentissage)
│   │   ├── evaluate.py         évaluation sur le jeu de test
│   │   ├── predictor.py        inférence (mock / mobilenet / clip)
│   │   └── metrics.py          précision, rappel, F1, AUC, choix du seuil
│   └── workers/listeners/      signalement_listener.py : récupération des nouveaux signalements
├── tests/                      88 tests (pytest)
├── scripts/seed_signalements.py   données de démonstration dans MongoDB
├── docs/                       CONTRAT_MOBILE.md, CONTRAT_DEV1_DEV2.md, DATASET.md
├── static/                     images de démonstration
├── .env.example  .gitignore  requirements*.txt  Dockerfile
```

## Installation
```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt              # API seule (mode mock)
pip install -r requirements-ml.txt           # + PyTorch : entraînement et modèle réel
pip install -r requirements-dev.txt          # + tests
cp .env.example .env                         # puis remplir MONGODB_URI
```

## MongoDB Atlas
1. Créer un cluster gratuit (M0). 2. *Database Access* : créer un utilisateur et un mot de passe.
3. *Network Access* : autoriser votre adresse IP. 4. *Connect > Drivers* : copier l'URI `mongodb+srv://...` dans `MONGODB_URI`.
Au démarrage, le service vérifie la connexion et crée les index. Si le mot de passe contient `@ : /`, l'encoder (`%40`...).

## Lancer
```bash
MAPS_OFFLINE=true uvicorn app.main:app --reload     # documentation : http://127.0.0.1:8000/docs
python scripts/seed_signalements.py --reset         # 8 signalements de démonstration dans Atlas
curl -X POST http://127.0.0.1:8000/v1/listener/run-once
```
`LISTENER_ENABLED=true` lance la récupération automatique (toutes les `LISTENER_POLL_SECONDS` secondes).
Les corps de requêtes à coller dans `/docs` sont dans `exemples_requetes.json`.

## Routes du terminal mobile (contrat du PDF)
```bash
curl -X POST http://127.0.0.1:8000/api/v1/signalements \
  -F "photo=@static/dechets_1.jpg;type=image/jpeg" -F utilisateur_id=usr_987654321 \
  -F latitude=3.8480 -F longitude=11.5021 -F ia_est_valide=true -F ia_classe=dechets -F ia_confiance=0.82
curl "http://127.0.0.1:8000/api/v1/signalements?utilisateur_id=usr_987654321"
```
`POST` répond **201** tout de suite avec `statut: EN_TRAITEMENT` ; la validation (image, GPS) tourne juste après, et le
mobile voit le résultat avec le `GET` (`REJETE` + `raison_rejet`, ou `EN_TRAITEMENT` si pré-validé). Détails : `docs/CONTRAT_MOBILE.md`.

## Google Drive (stockage des photos)
`STORAGE_BACKEND=local` (défaut) range les photos dans `uploads/`. Pour Google Drive : `STORAGE_BACKEND=google_drive`, `GDRIVE_FOLDER_ID`
(identifiant du dossier, dans son URL) et **l'un** des deux modes d'authentification :
- **compte de service** (`GDRIVE_SERVICE_ACCOUNT_FILE` ou `..._JSON`) : le dossier doit être dans un **Drive partagé** et le compte de service
  doit en être membre (un compte de service n'a pas de quota sur un « Mon Drive » classique) ;
- **OAuth** d'un vrai compte (`GDRIVE_OAUTH_CLIENT_ID`, `_SECRET`, `_REFRESH_TOKEN`).
Activer l'API Google Drive dans Google Cloud Console. Le service refuse de démarrer si la configuration est incomplète.
Non testé contre le vrai Google Drive.

## Routes internes (Dév 1 / Dév 2)
| Méthode | Route | Rôle |
|---|---|---|
| POST | `/v1/signalements/pre-validate` | ORO envoie le signalement (push) |
| POST | `/v1/signalements/{id}/pre-validate` | signalement déjà dans MongoDB (pull) ; `?force=true` pour retraiter |
| GET | `/v1/signalements/{id}/decision` | lire la décision |
| POST | `/v1/listener/run-once` | un cycle de récupération |
| GET | `/health`, `/v1/ml/model-info` | état du service et du modèle |
Si `API_KEY` est défini, les routes `/v1/...` exigent l'en-tête `X-API-Key`.

## Modèle ML : de la photo au service
```bash
python -m app.ml.dataset prepare --raw data/raw --out data/processed        # 1. dataset (voir docs/DATASET.md)
python -m app.ml.train --data data/processed                                # 2. entraînement -> models/waste_mobilenetv2.pt
python -m app.ml.evaluate --tune-on-val --min-recall 0.9 --update-checkpoint # 3. évaluation sur le test + seuil
python -m app.ml.evaluate --backend clip                                    #    comparaison avec CLIP (zero-shot)
MODEL_BACKEND=mobilenet uvicorn app.main:app                                # 4. utilisation dans l'API
python -m app.ml.evaluate --backend fusion --weights 0.6,0.4                #    fusion MobileNet + CLIP (MODEL_BACKEND=fusion)
```
Sans carte graphique, l'entraînement fonctionne sur CPU (plus lent). Les poids ImageNet sont téléchargés au premier lancement.

## Tests
```bash
pytest -q          # 84 tests sans PyTorch, 88 avec (les tests ML sont ignorés s'il est absent)
```
Les tests utilisent `mongomock` (MongoDB simulé), un faux modèle et un faux service Maps : aucun accès réseau.

## Limites connues
- Testé avec MongoDB simulé, jamais contre un vrai cluster Atlas : à valider à la première connexion.
- Google Drive testé avec un service simulé uniquement.
- Le GET du mobile n'est pas authentifié (voir `docs/CONTRAT_MOBILE.md`, points ouverts).
- Le modèle n'est entraîné sur aucune photo réelle tant que le dataset n'est pas constitué ; en mode `mock` toutes les photos sont acceptées.
- Les appels réels à Google Maps / OpenStreetMap n'ont pas été testés (réponses simulées).
- Les coordonnées de Yaoundé (`YAOUNDE_BBOX`) sont une emprise approximative.

## Intégration Dév 1 / Dév 2

Voir [le rapport de fusion](docs/FUSION_DEV1_DEV2.md) pour les modifications, tests et limites. La persistance et le déclenchement du Dév 2 restent à intégrer.
