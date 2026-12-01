import json
import time

from pathlib import Path
from collections import defaultdict

from PIL import Image

from app.ml.predictor import MobileNetPredictor
from app.ml.metrics import (
    compute_metrics,
    best_threshold,
    roc_auc
)

DATA = Path("data/processed_bangladesh_v1")

MODEL = Path("models/waste_mobilenetv2_pilot.pt")

OUTPUT = Path("reports/ml/evaluation_pilot_val.json")


def main():

    manifest = json.loads(
        (DATA / "manifest.json").read_text()
    )

    predictor = MobileNetPredictor(str(MODEL))

    images = [
        item for item in manifest["images"]
        if item["split"] == "val"
    ]

    if not images:
        raise ValueError("Validation vide")

    results = []
    durations = []

    # Echauffement du modele.
    with Image.open(images[0]["processed_path"]) as im:
        predictor.predict_score(im.convert("RGB"))

    print("Images de validation :", len(images))
    print("Seuil actuel :", predictor.threshold)

    for item in images:

        path = Path(item["processed_path"])

        label = int(
            item["target_class"] == "dechets"
        )

        with Image.open(path) as im:

            image = im.convert("RGB")

            start = time.perf_counter()

            score = float(
                predictor.predict_score(image)
            )

            duration = (
                time.perf_counter() - start
            ) * 1000

        durations.append(duration)

        results.append({
            "file": str(path),
            "source": item["source"],
            "original_class": item["original_class"],
            "label": label,
            "score": score,
            "inference_ms": duration
        })

    y = [r["label"] for r in results]
    scores = [r["score"] for r in results]

    # Evaluation au seuil du checkpoint.
    metrics = compute_metrics(
        y, scores, predictor.threshold
    ).as_dict()

    # Recherche du meilleur seuil F1.
    tuned = best_threshold(
        y, scores, None
    ).as_dict()

    # Recherche avec contrainte de rappel.
    tuned_recall = best_threshold(
        y, scores, 0.90
    ).as_dict()

    # Analyse des categories originales.
    categories = defaultdict(list)

    for item in results:
        categories[item["original_class"]].append(item)

    category_metrics = {}

    for category, items in categories.items():

        correct = sum(
            (item["score"] >= predictor.threshold)
            == bool(item["label"])
            for item in items
        )

        category_metrics[category] = {
            "total": len(items),
            "correct": correct,
            "errors": len(items) - correct,
            "accuracy": correct / len(items)
        }

    errors = [
        item for item in results
        if (
            item["score"] >= predictor.threshold
        ) != bool(item["label"])
    ]

    durations.sort()

    latency = {
        "mean_ms": sum(durations) / len(durations),
        "min_ms": min(durations),
        "max_ms": max(durations),
        "p50_ms": durations[len(durations) // 2],
        "p95_ms": durations[
            int(0.95 * (len(durations) - 1))
        ]
    }

    report = {
        "model": predictor.info(),
        "split": "val",
        "total_images": len(images),
        "threshold": predictor.threshold,
        "metrics": metrics,
        "roc_auc": roc_auc(y, scores),
        "best_threshold_f1": tuned,
        "threshold_min_recall_90": tuned_recall,
        "category_metrics": category_metrics,
        "latency": latency,
        "errors": errors,
        "predictions": results
    }

    OUTPUT.parent.mkdir(
        parents=True, exist_ok=True
    )

    OUTPUT.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    summary = {
        key: value
        for key, value in report.items()
        if key != "predictions"
    }

    print("\n===== RESULTATS =====")

    print(json.dumps(
        summary,
        indent=2,
        ensure_ascii=False
    ))

    print("\nRapport :", OUTPUT)


if __name__ == "__main__":
    main()
