# Contrat avec le terminal mobile (microservice « Réception & Validation »)

Source : document « Directives des routes API - Projet ORO ». Ce service implémente la section 2.

## POST /api/v1/signalements  (multipart/form-data)
| Champ | Type | Obligatoire | Remarque |
|---|---|---|---|
| `photo` | fichier JPEG | oui | contrôlé sur le **contenu** (pas le Content-Type) ; max `MAX_PHOTO_MB` (10 Mo) |
| `utilisateur_id` | texte | oui | doit correspondre à l’identité issue du JWT vérifié |
| `latitude`, `longitude` | nombre | oui | -90..90 / -180..180 |
| `ia_est_valide`, `ia_classe`, `ia_confiance` | booléen, texte non vide, nombre de 0 à 1 | ensemble, si avis fourni | avis consultatif ; `true` exige un score ≥ 0,65 ; `false` accepté quel que soit le score valide |

Réponse **201** (exactement les champs du contrat) :
```json
{ "id": "6748a9f1c2b3e4d5f6a7b8c9", "utilisateur_id": "usr_987654321", "statut": "EN_TRAITEMENT",
  "green_token_attribue": false,
  "image": {"provider": "google_drive", "file_id": "1B2c3D...", "view_url": "https://drive.google.com/file/d/1B2c3D.../view"},
  "date_creation": "2026-11-28T15:45:00Z" }
```
Erreurs : `415 FORMAT_NON_SUPPORTE`, `413 IMAGE_TROP_GRANDE`, `422` (`IMAGE_ILLISIBLE`, `IMAGE_TROP_PETITE`,
`COORDONNEES_INVALIDES`, `UTILISATEUR_INVALIDE`, `IA_CONFIANCE_INVALIDE`, champ manquant), `502 STOCKAGE_INDISPONIBLE`,
`503 BASE_INDISPONIBLE`. Corps d'erreur : `{"detail": {"code": "...", "message": "..."}}` (422 de champ manquant : format FastAPI standard).

## GET /api/v1/signalements?utilisateur_id={id}
Tableau JSON du plus récent au plus ancien. Chaque élément : les champs du POST + `latitude`, `longitude`,
`raison_rejet` (rempli si REJETE) et `commentaire`. Options : `limit` (50, max 200), `offset`.

## Statuts visibles par le mobile (`statut`)
| Statut | Posé par |
|---|---|
| `EN_TRAITEMENT` | ce service, à la création (et tant que la validation n'est pas terminée) |
| `REJETE` | ce service si l'image ou le GPS est rejeté (`raison_rejet` renseignée) ; ou l'équipe externe |
| `VALIDE`, `TRAITE` | **pas ce service** : Dév 2 (après zones/temps) ou équipe de traitement, via `PATCH .../statut` du service Green Tokens |

La validation s'exécute juste après la réponse 201 (`VALIDATE_ON_UPLOAD=true`) ; si elle échoue, le listener reprend le signalement.

## Hors de ce service (section 3 du contrat)
`PATCH /api/v1/signalements/{id}/statut` et l'incrément de +1 Green Token (champ `green_token_attribue`) appartiennent au
service Green Tokens. Ils lisent/écrivent le même document MongoDB (collection `signalements`) : champs `statut`,
`commentaire`, `green_token_attribue`, `utilisateur_id`.

## Points ouverts
1. **Règle des tokens** : le contrat dit « +1 token au passage à VALIDE ou TRAITE ». L'énoncé initial du groupe disait
   10 / 2 / 0 selon le rang dans la zone. À trancher avec le Dév 2 et l'équipe mobile.
2. **Authentification** : les routes mobiles exigent un JWT Bearer ; la configuration RS256, issuer, audience et claim utilisateur reste à confirmer avec le service Auth.
3. **`ia_confiance`** : échelle [0, 1] confirmée par la note du 29 novembre 2026 (commit mobile ae48e25).
4. **Google Drive** : un compte de service n'a pas de quota sur un « Mon Drive » classique. Utiliser un **Drive partagé**
   (Google Workspace) ou les identifiants OAuth d'un vrai compte. Jamais testé ici contre le vrai Drive.

## Complément du 29 novembre 2026 — avis IA incertains

Source : ORO_Note_Equipe_Reception(1).pdf, pages 1–2.

L'avis local ne décide jamais du rejet métier. Les trois champs sont conservés tels que reçus dans `ia_embarquee` (après conversion des types multipart). Un avis positif nécessite un score ≥ 0,65 ; un avis négatif accepte tout score fini de 0 à 1. La classe doit être non vide. Pour préserver l'ancien contrat, l'absence simultanée des trois champs reste acceptée ; un avis partiel est refusé en 422 (choix d'implémentation à confirmer).

| Avis | Classe | Score | Résultat attendu (autres données conformes) |
|---|---|---|---|
| false | bucket | 0.078 | 201 EN_TRAITEMENT |
| false | bucket | 0.90 | 201 EN_TRAITEMENT |
| true | ashcan | 0.65 | 201 EN_TRAITEMENT |
| true | ashcan | 0.64 | 422 IA_AVIS_INCOHERENT |
| false | bucket | 1.1 | 422 IA_CONFIANCE_INVALIDE |
| false | espaces uniquement | 0.5 | 422 IA_CLASSE_INVALIDE |

La réception ne crédite aucun token. La recette sur les services déployés reste à effectuer. Le contrat Green Tokens (+1 historique contre 10/2/0 proposé) demeure ouvert.
