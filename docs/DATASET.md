# Dataset d'images : guide

Le modèle répond à une question : **« y a-t-il des ordures ou une pollution visibles sur cette photo ? »**
Deux classes (noms de dossiers imposés) : `dechets` et `propre`.

## Organisation
```
data/raw/
  dechets/   photos de tas d'ordures, bacs débordants, plastiques au sol, dépôts sauvages, eau polluée...
  propre/    rues propres, caniveaux propres, MAIS AUSSI selfies, intérieurs, véhicules, bâtiments, paysages
```
La classe `propre` doit contenir ce que des citoyens envoient **à tort** (photos hors sujet) : sinon le modèle ne saura pas les rejeter.

## Quantité conseillée
Minimum utilisable : une centaine d'images par classe. Pour un résultat fiable : plusieurs centaines à milliers par classe,
variées (quartiers, heures, météo, angles, qualité de téléphone). Gardez des proportions pas trop déséquilibrées
(l'entraînement compense en partie avec des poids de classes).

## Préparation
```bash
python -m app.ml.dataset prepare --raw data/raw --out data/processed
python -m app.ml.dataset stats --root data/processed
```
Le script écarte les fichiers corrompus ou trop petits, supprime les doublons (empreinte perceptuelle, **avant** la séparation
pour qu'une même photo ne se retrouve pas en entraînement et en test), sépare 70 % / 15 % / 15 % par classe avec une graine fixe,
et écrit `data/processed/manifest.json`.

## Éthique et droit
- Floutez ou excluez les visages et plaques d'immatriculation.
- Utilisez vos propres photos, des photos libres de droits, ou des images avec autorisation. Notez la source de chaque lot.
- Ne mettez pas les photos dans Git (le `.gitignore` exclut `data/raw` et `data/processed`).

## Choisir le seuil
Deux erreurs possibles : **faux négatif** (un vrai signalement rejeté : le citoyen est pénalisé) et **faux positif**
(une fausse photo acceptée : tokens distribués à tort). `evaluate.py --tune-on-val --min-recall 0.9` choisit un seuil qui
limite les faux négatifs ; les métriques sont ensuite mesurées sur le jeu de test, jamais utilisé pour choisir.

## Amélioration continue (MLOps)
Chaque décision enregistre `waste_score` et `model_version` dans `decisions`. Les photos mal classées (rejets contestés,
validations frauduleuses repérées par le Dév 2) peuvent être ajoutées à `data/raw` pour ré-entraîner une nouvelle version.
