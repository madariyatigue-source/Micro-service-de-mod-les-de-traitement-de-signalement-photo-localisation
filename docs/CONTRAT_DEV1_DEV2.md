# Contrat entre le Dév 1 et le Dév 2

Le Dév 1 prépare le signalement (phases 1, 2, 4) ; le Dév 2 prend le relais (phases 3, 5, 6, 7).

## Flux
```
ORO écrit dans `signalements` (statut_pipeline = "nouveau")
  -> [Dév 1] listener : réserve le signalement ("en_cours_dev1") puis le pré-valide
       image (phase 2) + GPS/Maps (phase 4)
  -> statut_pipeline = "rejete"      : fin (raison dans `decisions`)
  -> statut_pipeline = "pre_valide"  : le Dév 2 le prend en charge
       regroupement par zone, validation 24 h, saturation, tokens
  -> [Dév 2] statut_pipeline = "valide" | "rejete" | "en_attente"
```
Les phases 3 (zone) viennent **après** la phase 4 : on ne crée une zone que pour un signalement dont la position est valide.

## Collection `signalements` (ORO écrit, Dév 1 lit)
| Champ | Type | Remarque |
|---|---|---|
| `_id` | ObjectId ou texte | identifiant du signalement |
| `utilisateur_id` | texte | utile au Dév 2 (un utilisateur ne compte qu'une fois par zone). Ancien nom lu aussi : `user_id` |
| `image` | `{provider, file_id, view_url}` | photo stockée (Google Drive / local) ; ancien champ : `photo_url` |
| `statut` | texte | visible du mobile : EN_TRAITEMENT, VALIDE, REJETE, TRAITE (voir CONTRAT_MOBILE.md) |
| `green_token_attribue` | booléen | géré par le service Green Tokens |
| `ia_embarquee` | objet | pré-analyse du téléphone (informative) |
| `latitude`, `longitude` | nombre | **ou** `location` GeoJSON |
| `location` | `{"type":"Point","coordinates":[LONGITUDE, LATITUDE]}` | GeoJSON : longitude en premier |
| `date_creation` | date UTC | ancien nom lu aussi : `created_at` |
| `statut_pipeline` | texte | `nouveau` (défaut), `en_cours_dev1`, `pre_valide`, `rejete`, `erreur` |

Le Dév 1 ajoute : `attempts`, `claimed_at`, `pre_validation_at`, `derniere_erreur`.

## Collection `decisions` (un document par signalement)
Écrit par le **Dév 1** : `signalement_id`, `statut` (`pre_valide`/`rejete`), `raison`, `waste_score`,
`model_version`, `gps` (adresse, distances), `etapes` (journal phase par phase), `created_at`, `updated_at`.

Complété par le **Dév 2** : `tokens`, `zone_id`, et le statut final. Le Dév 1 initialise `tokens: 0` et `zone_id: null`
à la création **et ne les modifie jamais ensuite** (`$setOnInsert`) ; le Dév 2 ne doit pas toucher aux champs du Dév 1.

## Codes de rejet du Dév 1
`DATE_INVALIDE`, `PHOTO_MANQUANTE`, `IMAGE_ILLISIBLE`, `IMAGE_TROP_GRANDE`, `IMAGE_TROP_PETITE`,
`AUCUNE_ORDURE_DETECTEE`, `COORDONNEES_INVALIDES`, `POSITION_HORS_YAOUNDE`, `GPS_INCOHERENT_AVEC_PHOTO`,
`PHOTO_ANCIENNE`, `DATE_PHOTO_FUTURE`, `MAPS_INDISPONIBLE` (seulement si `MAPS_STRICT=true`).

## Ce que le Dév 2 lit
```python
db.signalements.find({"statut_pipeline": "pre_valide"}).sort("date_creation", 1)
```
Fonctions partagées : `app.services.geo.haversine_m` (distance en mètres) et `Signalement.from_mongo` (modèle).
`app/models/zone.py` n'est qu'un contrat minimal : à remplacer par le Dév 2.

## À décider ensemble
- **Qui passe `statut` à VALIDE** une fois la zone confirmée : le Dév 2 ou le service Green Tokens (voir `CONTRAT_MOBILE.md`) ? Le Dév 1 ne pose que `REJETE`.
- **Règle des tokens** : contrat mobile = +1 par signalement VALIDE/TRAITE ; énoncé initial = 10 / 2 / 0 selon le rang dans la zone.
- Le Dév 2 écrit-il le statut final dans `signalements.statut_pipeline`, dans `decisions`, ou les deux ?
- Format de `zone_id` (ObjectId ou texte) dans `decisions`.
- Qui déclenche le Dév 2 : il interroge `pre_valide` en boucle (comme le listener du Dév 1) ou on appelle son service depuis le listener ?
