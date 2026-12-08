
import argparse
import csv
import json
import random
import time
import math
from pathlib import Path
from collections import defaultdict, Counter

import torch
from PIL import Image

from app.ml.predictor import MobileNetPredictor
from app.ml.metrics import compute_metrics, roc_auc

ROOT = Path(__file__).resolve().parents[1]

MODEL = ROOT / "models/waste_mobilenetv2_v3.pt"
MANIFEST = ROOT / "data/streetview_audit/development_valid.csv"
OUTPUT = ROOT / "reports/ml/streetview"

EXPECTED_THRESHOLD = 0.34529706835746765


def calculate_metrics(rows, threshold):

    targets = [int(r["target"]) for r in rows]
    scores = [float(r["score"]) for r in rows]

    metrics = compute_metrics(
        targets, scores, threshold
    ).as_dict()

    tn = metrics["tn"]
    fp = metrics["fp"]

    metrics["specificity"] = (
        tn / (tn + fp) if tn + fp else None
    )

    metrics["roc_auc"] = roc_auc(targets, scores)

    return metrics


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0)

    args = parser.parse_args()

    if args.batch_size < 1 or args.threads < 1:
        parser.error("Batch-size et threads doivent etre positifs")

    if args.limit < 0:
        parser.error("Limit doit etre positif ou nul")

    torch.set_num_threads(args.threads)

    OUTPUT.mkdir(parents=True, exist_ok=True)

    print("\n=== CHARGEMENT DU MODELE V3 ===")

    predictor = MobileNetPredictor(str(MODEL))

    print(json.dumps(predictor.info(), indent=2))

    assert math.isclose(
        predictor.threshold,
        EXPECTED_THRESHOLD,
        rel_tol=0,
        abs_tol=1e-8
    ), "Seuil inattendu dans le checkpoint"

    with open(MANIFEST, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 5648
    assert all(r["target"] in ("0", "1") for r in rows)

    if args.limit:
        rng = random.Random(42)
        rows = rng.sample(rows, min(args.limit, len(rows)))

    total = len(rows)

    print("\n=== CONFIGURATION ===")
    print("Images :", total)
    print("Classes :", Counter(r["label"] for r in rows))
    print("Batch size :", args.batch_size)
    print("Threads :", args.threads)
    print("Seuil :", predictor.threshold)

    predictions = []
    skipped = []
    started = time.perf_counter()

    print("\n=== EVALUATION EN COURS ===")

    with torch.inference_mode():

        for start in range(0, total, args.batch_size):

            batch = rows[start:start + args.batch_size]
            tensors = []

            valid_batch = []

            for row in batch:

                try:
                    with Image.open(ROOT / row["path"]) as img:
                        tensor = predictor.tf(img.convert("RGB"))

                    tensors.append(tensor)
                    valid_batch.append(row)

                except (OSError, ValueError) as exc:
                    skipped.append({
                        **row,
                        "error": str(exc)
                    })

                    print(
                        f"IMAGE EXCLUE : {row['file_name']} | {exc}",
                        flush=True
                    )

            batch = valid_batch

            if not tensors:
                continue

            inputs = torch.stack(tensors)

            logits = predictor.model(inputs)

            scores = torch.softmax(
                logits, dim=1
            )[:, predictor.waste_index].tolist()

            for row, score in zip(batch, scores):

                target = int(row["target"])

                pred = int(
                    score >= predictor.threshold
                )

                if target == 1 and pred == 1:
                    outcome = "TP"
                elif target == 0 and pred == 0:
                    outcome = "TN"
                elif target == 0 and pred == 1:
                    outcome = "FP"
                else:
                    outcome = "FN"

                predictions.append({
                    **row,
                    "score": score,
                    "prediction": pred,
                    "correct": int(pred == target),
                    "outcome": outcome
                })

            done = len(predictions)

            if (
                start // args.batch_size % 25 == 0
                or done == total
            ):

                elapsed = time.perf_counter() - started
                speed = done / max(elapsed, 0.001)
                remaining = (total - done) / speed

                print(
                    f"[{done}/{total}] "
                    f"{100 * done / total:.1f}% | "
                    f"{speed:.1f} img/s | "
                    f"ETA {remaining / 60:.1f} min",
                    flush=True
                )

    elapsed = time.perf_counter() - started

    assert len(predictions) + len(skipped) == total
    assert predictions, 'Aucune prediction disponible'

    metrics = calculate_metrics(
        predictions, predictor.threshold
    )

    # Analyse par groupe de scenes

    groups = defaultdict(list)

    for row in predictions:
        groups[row["group"]].append(row)

    group_metrics = {
        group: {
            "images": len(samples),
            **calculate_metrics(samples, predictor.threshold)
        }
        for group, samples in sorted(groups.items())
    }

    # Analyse selon la surface annotee des dechets

    area_groups = defaultdict(list)

    for row in predictions:

        if int(row["target"]) != 1:
            continue

        ratio = float(row["overflow_area_ratio"]) * 100

        if ratio < 0.1:
            name = "moins_de_0.1_pct"
        elif ratio < 0.5:
            name = "0.1_a_0.5_pct"
        elif ratio < 1:
            name = "0.5_a_1_pct"
        else:
            name = "1_pct_et_plus"

        area_groups[name].append(row)

    area_report = {}

    for name, samples in area_groups.items():

        tp = sum(r["outcome"] == "TP" for r in samples)
        fn = sum(r["outcome"] == "FN" for r in samples)

        area_report[name] = {
            "images": len(samples),
            "tp": tp,
            "fn": fn,
            "recall": tp / (tp + fn)
        }

    # Rapport final

    report = {
        "dataset": "StreetView-Waste",
        "split": "development",
        "experiment": "full_image",
        "model": predictor.info(),
        "images": len(predictions),
        "attempted_images": total,
        "skipped_count": len(skipped),
        "skipped_images": skipped,
        "sampling_limit": args.limit,
        "duration_seconds": round(elapsed, 2),
        "images_per_second": round(len(predictions) / elapsed, 2),
        "global": metrics,
        "by_group": group_metrics,
        "by_overflow_area": area_report
    }

    suffix = f"_pilot_{args.limit}" if args.limit else ""

    csv_path = OUTPUT / f"v3_full_predictions{suffix}.csv"
    json_path = OUTPUT / f"v3_full_report{suffix}.json"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:

        writer = csv.DictWriter(
            f, fieldnames=list(predictions[0].keys())
        )

        writer.writeheader()
        writer.writerows(predictions)

    with open(json_path, "w", encoding="utf-8") as f:

        json.dump(report, f, indent=2)

    print("\n=== METRIQUES GLOBALES ===")
    print(json.dumps(metrics, indent=2))

    print("\n=== RAPPEL SELON LA SURFACE DES DECHETS ===")
    print(json.dumps(area_report, indent=2))

    print("\n=== PERFORMANCE DE CALCUL ===")
    print("Duree :", round(elapsed, 2), "secondes")
    print("Debit :", round(len(predictions) / elapsed, 2), "images/s")

    print("\nPredictions :", csv_path)
    print("Rapport :", json_path)


if __name__ == "__main__":
    main()
