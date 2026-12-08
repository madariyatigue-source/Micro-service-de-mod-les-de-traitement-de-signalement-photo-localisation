# ORO — Evolution des modeles de classification

## Architecture

- MobileNetV2
- Classification binaire : dechets / propre
- Resolution : 224 x 224
- Framework : PyTorch
- Inference sur CPU

## Evolution des donnees

| Version | Sources | Images train |
|---|---|---:|
| V1 | Bangladesh | 611 |
| V2 | Bangladesh + Outdoor Garbage | 681 |
| V3 | V2 + Kaggle | 885 |
| V4 | V3 + StreetView-Waste | 1485 |

## Evaluation finale

### Test historique (102 images)

| Metrique | V3 | V4 |
|---|---:|---:|
| Accuracy | 79.41% | 87.25% |
| Precision | 72.13% | 92.68% |
| Rappel | 91.67% | 79.17% |
| F1-score | 80.73% | 85.39% |
| Specificite | 68.52% | 94.44% |
| ROC-AUC | 0.9271 | 0.9209 |

### Test StreetView-Waste (1413 images)

| Metrique | V3 | V4 |
|---|---:|---:|
| Accuracy | 36.52% | 39.77% |
| Precision | 23.85% | 49.36% |
| Rappel | 3.10% | 50.83% |
| F1-score | 5.48% | 50.09% |
| Specificite | 85.51% | 23.56% |
| Balanced accuracy | 44.31% | 37.20% |
| ROC-AUC | 0.3537 | 0.3885 |

### Test negatif externe Kaggle (196 images)

| Metrique | V3 | V4 |
|---|---:|---:|
| Specificite | 97.45% | 99.49% |
| Faux positifs | 5 | 1 |

## Modele retenu

MobileNetV2 V4 est retenu comme candidat a l'integration.

- Version : mobilenetv2-v4-20261207-1751
- Checkpoint : waste_mobilenetv2_v4.pt
- Seuil : 0.34
- Dataset fusionne : 1846 images
- Entrainement : 1485 images
- Validation : 259 images
- Duree : 841.42 secondes
- Meilleure epoque : 4

V3 est conserve comme modele alternatif.

## Limites

V4 ameliore la precision et le F1-score sur le test
historique, mais reduit le rappel.

Les performances sur les panoramas StreetView restent
insuffisantes. Les annotations originales peuvent
egalement differer de la definition metier des dechets
dans ORO.

V4 ne constitue donc pas encore un modele valide
definitivement pour la production.

Une evaluation sur des photographies reelles prises
par les utilisateurs ORO reste necessaire.

## Reproductibilite

Preparation :

    python -m scripts.prepare_oro_v4

Entrainement :

    python -m app.ml.train_v4

Evaluation :

    python -m scripts.evaluate_final_v4

Rapport :

    reports/ml/final_v4/comparison_v3_v4.json

Les datasets et les poids des modeles ne sont pas
redistribues dans ce commit. Leur utilisation reste
soumise aux conditions des licences correspondantes.
