
import argparse
import csv
import json
import math
import random
import time

from pathlib import Path
from collections import defaultdict

import torch
from PIL import Image

from app.ml.predictor import MobileNetPredictor
from app.ml.metrics import compute_metrics, roc_auc

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "data/raw/streetview_waste/Segmentation Task"
AUDIT = ROOT / "data/streetview_audit"
OUTPUT = ROOT / "reports/ml/streetview"

MODEL = ROOT / "models/waste_mobilenetv2_v3.pt"

THRESHOLD = 0.34529706835746765
CROP_SIZE = 640


def make_crop(image, bbox):

    x, y, w, h = bbox
    width, height = image.size

    side = min(CROP_SIZE, width, height)

    cx = x + w / 2
    cy = y + h / 2

    left = max(
        0, min(round(cx - side / 2), width - side)
    )

    top = max(
        0, min(round(cy - side / 2), height - side)
    )

    box = (
        left,
        top,
        left + side,
        top + side
    )

    return image.crop(box), box


def metrics_for(rows, score_key, threshold):

    targets = [int(r["target"]) for r in rows]
    scores = [float(r[score_key]) for r in rows]

    result = compute_metrics(
        targets, scores, threshold
    ).as_dict()

    tn, fp = result["tn"], result["fp"]

    result["specificity"] = (
        tn / (tn + fp) if tn + fp else None
    )

    result["roc_auc"] = roc_auc(targets, scores)

    return result


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=2)

    args = parser.parse_args()

    if args.limit < 0 or args.batch_size < 1 or args.threads < 1:
        parser.error("Parametres invalides")

    torch.set_num_threads(args.threads)

    OUTPUT.mkdir(parents=True, exist_ok=True)

    with open(SOURCE / "labels.json", encoding="utf-8") as f:
        data = json.load(f)

    overflow_id = next(
        c["id"] for c in data["categories"]
        if c["name"].lower() == "overflow"
    )

    container_ids = {
        c["id"] for c in data["categories"]
        if c["name"].startswith("container_")
    }

    annotations = defaultdict(list)

    for ann in data["annotations"]:
        annotations[ann["image_id"]].append(ann)

    with open(
        AUDIT / "development_valid.csv",
        encoding="utf-8"
    ) as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 5648

    # Predictions de l'experimentation A.

    with open(
        OUTPUT / "v3_full_predictions.csv",
        encoding="utf-8"
    ) as f:
        full_predictions = {
            r["image_id"]: r
            for r in csv.DictReader(f)
        }

    assert len(full_predictions) == len(rows)

    if args.limit:
        rows = random.Random(42).sample(
            rows, min(args.limit, len(rows))
        )

    predictor = MobileNetPredictor(str(MODEL))

    assert math.isclose(
        predictor.threshold,
        THRESHOLD,
        rel_tol=0,
        abs_tol=1e-8
    )

    print("Modele :", predictor.version)
    print("Seuil :", predictor.threshold)
    print("Images :", len(rows))
    print("Taille du crop :", CROP_SIZE)

    predictions = []
    skipped = []

    started = time.perf_counter()

    with torch.inference_mode():

        for start in range(
            0, len(rows), args.batch_size
        ):

            batch = rows[
                start:start + args.batch_size
            ]

            tensors = []
            metadata = []

            for row in batch:

                image_id = int(row["image_id"])
                target = int(row["target"])

                allowed = (
                    {overflow_id}
                    if target == 1
                    else container_ids
                )

                candidates = [
                    a for a in annotations[image_id]
                    if a["category_id"] in allowed
                    and len(a.get("bbox", [])) == 4
                    and a["bbox"][2] > 0
                    and a["bbox"][3] > 0
                ]

                if not candidates:

                    skipped.append({
                        **row,
                        "error": "Annotation absente ou invalide"
                    })

                    continue

                anchor = max(
                    candidates,
                    key=lambda a: a.get("area", 0)
                )

                try:

                    with Image.open(
                        ROOT / row["path"]
                    ) as source:

                        image = source.convert("RGB")

                        crop, crop_box = make_crop(
                            image, anchor["bbox"]
                        )

                        tensor = predictor.tf(crop)

                    original = full_predictions[
                        row["image_id"]
                    ]

                    assert int(original["target"]) == target

                    tensors.append(tensor)

                    metadata.append({
                        **row,
                        "full_score": float(original["score"]),
                        "crop_bbox": json.dumps(crop_box),
                        "anchor_bbox": json.dumps(anchor["bbox"]),
                        "anchor_category": anchor["category_id"]
                    })

                except (OSError, ValueError) as exc:

                    skipped.append({
                        **row,
                        "error": str(exc)
                    })

            if tensors:

                inputs = torch.stack(tensors)

                logits = predictor.model(inputs)

                scores = torch.softmax(
                    logits, dim=1
                )[:, predictor.waste_index].tolist()

                for row, score in zip(metadata, scores):

                    target = int(row["target"])

                    full_pred = int(
                        row["full_score"] >= THRESHOLD
                    )

                    crop_pred = int(
                        score >= THRESHOLD
                    )

                    predictions.append({
                        **row,
                        "crop_score": score,
                        "full_prediction": full_pred,
                        "crop_prediction": crop_pred,
                        "full_correct": int(full_pred == target),
                        "crop_correct": int(crop_pred == target)
                    })

            done = len(predictions) + len(skipped)

            if start // args.batch_size % 25 == 0 or done == len(rows):

                elapsed = time.perf_counter() - started

                speed = done / max(elapsed, 0.001)

                print(
                    f"[{done}/{len(rows)}] "
                    f"{100 * done / len(rows):.1f}% | "
                    f"{speed:.2f} img/s | "
                    f"Exclues : {len(skipped)}",
                    flush=True
                )

    assert len(predictions) + len(skipped) == len(rows)
    assert predictions

    duration = time.perf_counter() - started

    full_metrics = metrics_for(
        predictions, "full_score", THRESHOLD
    )

    crop_metrics = metrics_for(
        predictions, "crop_score", THRESHOLD
    )

    corrected = sum(
        not r["full_correct"] and r["crop_correct"]
        for r in predictions
    )

    new_errors = sum(
        r["full_correct"] and not r["crop_correct"]
        for r in predictions
    )

    report = {
        "dataset": "StreetView-Waste",
        "split": "development",
        "experiment": "annotation_guided_crop",
        "model": predictor.info(),
        "crop_size": CROP_SIZE,
        "attempted_images": len(rows),
        "evaluated_images": len(predictions),
        "skipped_count": len(skipped),
        "skipped_images": skipped,
        "duration_seconds": round(duration, 2),
        "images_per_second": round(
            len(predictions) / duration, 2
        ),
        "full_image": full_metrics,
        "cropped_image": crop_metrics,
        "comparison": {
            "errors_corrected": corrected,
            "new_errors": new_errors
        }
    }

    suffix = f"_pilot_{args.limit}" if args.limit else ""

    csv_path = OUTPUT / f"v3_crop_predictions{suffix}.csv"
    json_path = OUTPUT / f"v3_crop_report{suffix}.json"

    with open(
        csv_path, "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(predictions[0].keys())
        )

        writer.writeheader()
        writer.writerows(predictions)

    json_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\n=== COMPARAISON ===")

    print(
        f"{'Metrique':<15}"
        f"{'Full':>12}"
        f"{'Crop':>12}"
    )

    for key in (
        "accuracy",
        "precision",
        "recall",
        "f1",
        "specificity",
        "roc_auc"
    ):

        a = full_metrics[key]
        b = crop_metrics[key]

        a_text = f"{a:.4f}" if a is not None else "N/A"
        b_text = f"{b:.4f}" if b is not None else "N/A"

        print(f"{key:<15}{a_text:>12}{b_text:>12}")

    print("\nErreurs corrigees :", corrected)
    print("Nouvelles erreurs :", new_errors)
    print("Images exclues :", len(skipped))
    print("Duree :", round(duration, 2), "secondes")

    print("\n=== MATRICE DE CONFUSION CROP ===")
    print(json.dumps(crop_metrics, indent=2))

    print("\nPredictions :", csv_path)
    print("Rapport :", json_path)


if __name__ == "__main__":
    main()
