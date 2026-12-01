# Fusion Dev 1 / Dev 2 — 29 novembre 2026

Base : archive Dev 1. Neuf fichiers métier non vides copiés de l'archive Dev 2 (models/signalement_metier.py, models/decision.py, models/zone.py, services/{parametres,zones,tokens,temps,decision}.py, workers/job_24h.py). Les fichiers vides main.py, config.py, db.py et les placeholders de tests du Dev 2 n'ont pas écrasé le Dev 1.

Adaptateur absent du ZIP Dev 2 : reconstitué depuis la dernière proposition validée dans la conversation, avec prise en charge de en_cours_dev2 et refus des zone_id vides. Imports adaptés dans services/decision.py et workers/job_24h.py. DecisionOut enrichi des trois champs facultatifs convenus (statut_metier, raison_metier, statut_zone). MAX_CONFIRMATEURS_RECOMPENSES fixé indépendamment à 4 conformément à l'arbitrage initial.

Les tests Dev 2 annoncés par Claude ne figurent pas dans son archive. Deux nouveaux fichiers de tests ont été ajoutés : test_metier_fusion.py et test_signalement_adapter_fusion.py. Les tests Dev 1 sont conservés.

## Vérifications
- Compilation Python app/, tests/, scripts/ : réussie.
- `python -m pytest --noconftest tests/test_metier_fusion.py -q` : 15 réussis.
- Suite complète : bloquée par mongomock absent ; installation de dépendances indisponible dans l'environnement de fusion. Tests adaptateur non exécutés.

## Lancement local
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pytest tests/ -q
cp -n .env.example .env
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
Configurer .env pour le cluster de test, ne jamais committer les secrets. Le mode mock ne constitue pas une validation IA réelle.

## Restant à faire avant livraison
- Repositories et orchestration transactionnelle Dev 2, réservation/reprise, coordination du listener et du job 24 h, outbox.
- Vérifier la date originale brute avant from_mongo et corriger le fallback utcnow côté réception ; garantir une date serveur.
- Empêcher le retraitement Dev 1 des décisions finales, sécuriser les routes et le téléchargement des photos.
- Contrat Green Tokens 10/2/0, authentification et idempotence de l'attribution.
- Tests complets sur le dépôt et Atlas, entraînement/évaluation IA, appels Maps réels.

Cette archive est une base de fusion, pas une API de validation des huit phases opérationnelle. Aucun push GitHub effectué.
