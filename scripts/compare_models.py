import argparse
import json
import time
import statistics

from pathlib import Path

from PIL import Image

from app.ml.predictor import MobileNetPredictor
from app.ml.metrics import compute_metrics, roc_auc


DATA = Path("data/processed_oro_v2")

MODELS = {
    "v1": "models/waste_mobilenetv2_pilot.pt",
    "v2": "models/waste_mobilenetv2_v2.pt"
}


def calculate_metrics(results, threshold):

    y = [r["label"] for r in results]
    scores = [r["score"] for r in results]

    metrics = compute_metrics(
        y, scores, threshold
    ).as_dict()

    fp = metrics["fp"]
    tn = metrics["tn"]
    fn = metrics["fn"]
    tp = metrics["tp"]

    metrics["false_positive_rate"] = (
        fp / (fp + tn) if fp + tn else None
    )

    metrics["false_negative_rate"] = (
        fn / (fn + tp) if fn + tp else None
    )

    metrics["specificity"] = (
        tn / (tn + fp) if tn + fp else None
    )

    metrics["roc_auc"] = (
        roc_auc(y, scores)
        if len(set(y)) == 2 else None
    )

    metrics["total_images"] = len(results)

    return metrics


def evaluate_model(path, images):

    predictor = MobileNetPredictor(path)

    results = []

    # Echauffement du modele
    with Image.open(
        images[0]["processed_path"]
    ) as im:

        for _ in range(3):
            predictor.predict_score(
                im.convert("RGB")
            )

    for item in images:

        with Image.open(
            item["processed_path"]
        ) as im:

            image = im.convert("RGB")

            start = time.perf_counter()

            score = float(
                predictor.predict_score(image)
            )

            duration = (
                time.perf_counter() - start
            ) * 1000

        label = int(
            item["target_class"] == "dechets"
        )

        predicted = int(
            score >= predictor.threshold
        )

        results.append({
            "file": item["processed_path"],
            "dataset": item["dataset"],
            "original_class": item["original_class"],
            "label": label,
            "score": score,
            "predicted": predicted,
            "correct": predicted == label,
            "inference_ms": duration
        })

    durations = sorted(
        r["inference_ms"] for r in results
    )

    report = {
        "model": predictor.info(),
        "threshold": predictor.threshold,

        "global": calculate_metrics(
            results, predictor.threshold
        ),

        "metrics_at_0.5": calculate_metrics(
            results, 0.5
        ),

        "by_dataset": {},
        "by_category": {},

        "latency": {
            "mean_ms": statistics.mean(durations),
            "median_ms": statistics.median(durations),
            "min_ms": min(durations),
            "max_ms": max(durations),
            "p95_ms": durations[
                int(0.95 * (len(durations) - 1))
            ]
        },

        "errors": [
            r for r in results
            if not r["correct"]
        ],

        "predictions": results
    }

    for dataset in sorted({
        r["dataset"] for r in results
    }):

        subset = [
            r for r in results
            if r["dataset"] == dataset
        ]

        report["by_dataset"][dataset] = (
            calculate_metrics(
                subset, predictor.threshold
            )
        )

    # Analyse detaillee par categorie originale
    categories = sorted({
        (r["dataset"], r["original_class"])
        for r in results
    })

    for dataset, category in categories:

        subset = [
            r for r in results
            if r["dataset"] == dataset
            and r["original_class"] == category
        ]

        correct = sum(
            r["correct"] for r in subset
        )

        report["by_category"][
            f"{dataset}/{category}"
        ] = {
            "total": len(subset),
            "correct": correct,
            "errors": len(subset) - correct,
            "accuracy": correct / len(subset)
        }

    return report


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="val"
    )

    args = parser.parse_args()

    manifest = json.loads(
        (DATA / "manifest.json").read_text()
    )

    images = [
        item for item in manifest["images"]
        if item["split"] == args.split
    ]

    if not images:
        raise ValueError("Ensemble vide")

    print("Ensemble :", args.split)
    print("Images communes :", len(images))

    report = {
        "split": args.split,
        "total_images": len(images),
        "models": {}
    }

    for name, path in MODELS.items():

        print(f"\nEvaluation {name}...")

        result = evaluate_model(path, images)

        report["models"][name] = result

        summary = {
            k: v for k, v in result.items()
            if k != "predictions"
        }

        print(json.dumps(summary, indent=2))

    # Comparaison image par image
    p1 = report["models"]["v1"]["predictions"]
    p2 = report["models"]["v2"]["predictions"]

    comparison = {
        "both_correct": 0,
        "both_wrong": 0,
        "v1_wrong_v2_correct": 0,
        "v1_correct_v2_wrong": 0
    }

    for a, b in zip(p1, p2):

        assert a["file"] == b["file"]

        if a["correct"] and b["correct"]:
            comparison["both_correct"] += 1

        elif not a["correct"] and not b["correct"]:
            comparison["both_wrong"] += 1

        elif not a["correct"] and b["correct"]:
            comparison["v1_wrong_v2_correct"] += 1

        else:
            comparison["v1_correct_v2_wrong"] += 1

    report["comparison"] = comparison

    output = Path(
        f"reports/ml/comparison_v1_v2_{args.split}.json"
    )

    output.parent.mkdir(
        parents=True, exist_ok=True
    )

    output.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\n===== COMPARAISON DIRECTE =====")

    print(json.dumps(comparison, indent=2))

    print("\nRapport :", output)


if __name__ == "__main__":
    main()
