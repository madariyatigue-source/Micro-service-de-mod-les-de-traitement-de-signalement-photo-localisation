
import csv
import json
import time
import hashlib

from pathlib import Path

import torch
from PIL import Image

from app.ml.predictor import MobileNetPredictor
from app.ml.metrics import compute_metrics, roc_auc

ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "reports/ml/final_v4"

MODELS = {
    "v3": ROOT / "models/waste_mobilenetv2_v3.pt",
    "v4": ROOT / "models/waste_mobilenetv2_v4.pt"
}

BATCH = 8
THREADS = 2

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp"
}


def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def load_historical():

    manifest = json.loads(
        (
            ROOT /
            "data/processed_oro_v4/manifest.json"
        ).read_text()
    )

    rows = []

    for item in manifest["images"]:

        if item["split"] != "test":
            continue

        path = ROOT / item["processed_path"]

        assert sha256(path) == item["processed_sha256"]

        rows.append({
            "path": str(path.relative_to(ROOT)),
            "target": int(
                item["target_class"] == "dechets"
            ),
            "group": item["group_id"]
        })

    assert len(rows) == 102
    assert sum(r["target"] for r in rows) == 48

    return rows


def load_streetview():

    manifest = (
        ROOT /
        "data/streetview_audit/test_valid.csv"
    )

    with open(manifest, encoding="utf-8") as f:

        rows = [
            {
                "path": r["path"],
                "target": int(r["target"]),
                "group": r["group"]
            }
            for r in csv.DictReader(f)
        ]

    assert len(rows) == 1413
    assert sum(r["target"] for r in rows) == 840

    return rows


def load_kaggle():

    folder = ROOT / "data/kaggle_evaluation"

    paths = sorted(
        p for p in folder.rglob("*")
        if p.is_file()
        and p.suffix.lower() in EXTENSIONS
    )

    if len(paths) != 196:

        print(
            "Kaggle : structure a verifier.",
            "Images trouvees :", len(paths)
        )

        return None

    return [
        {
            "path": str(p.relative_to(ROOT)),
            "target": 0,
            "group": "kaggle_external"
        }
        for p in paths
    ]


def evaluate(predictor, rows):

    results = []

    started = time.perf_counter()

    with torch.inference_mode():

        for start in range(0, len(rows), BATCH):

            batch = rows[start:start + BATCH]

            tensors = []

            for row in batch:

                with Image.open(
                    ROOT / row["path"]
                ) as image:

                    tensor = predictor.tf(
                        image.convert("RGB")
                    )

                tensors.append(tensor)

            logits = predictor.model(
                torch.stack(tensors)
            )

            scores = torch.softmax(
                logits, dim=1
            )[:, predictor.waste_index].tolist()

            for row, score in zip(batch, scores):

                prediction = int(
                    score >= predictor.threshold
                )

                target = row["target"]

                if target == 1:
                    outcome = "TP" if prediction else "FN"
                else:
                    outcome = "FP" if prediction else "TN"

                results.append({
                    **row,
                    "score": score,
                    "prediction": prediction,
                    "correct": int(prediction == target),
                    "outcome": outcome
                })

            done = len(results)

            if (
                start // BATCH % 25 == 0
                or done == len(rows)
            ):

                print(
                    f"[{done}/{len(rows)}]",
                    flush=True
                )

    targets = [r["target"] for r in results]
    scores = [r["score"] for r in results]

    m = compute_metrics(
        targets,
        scores,
        predictor.threshold
    ).as_dict()

    tn, fp = m["tn"], m["fp"]

    m["specificity"] = (
        tn / (tn + fp) if tn + fp else None
    )

    m["roc_auc"] = roc_auc(targets, scores)

    if len(set(targets)) == 2:

        m["balanced_accuracy"] = (
            m["recall"] + m["specificity"]
        ) / 2

    else:

        m["recall"] = None
        m["precision"] = None
        m["f1"] = None
        m["balanced_accuracy"] = None

    m["images"] = len(results)

    m["duration_seconds"] = round(
        time.perf_counter() - started, 2
    )

    return m, results


def save_csv(path, rows):

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


def main():

    torch.set_num_threads(THREADS)

    OUTPUT.mkdir(parents=True, exist_ok=True)

    domains = {
        "historical": load_historical(),
        "streetview": load_streetview()
    }

    kaggle = load_kaggle()

    if kaggle is not None:
        domains["kaggle_external"] = kaggle

    report = {
        "protocol": "fixed_checkpoint_threshold",
        "models": {},
        "comparisons": {}
    }

    all_predictions = {}

    for name, path in MODELS.items():

        predictor = MobileNetPredictor(str(path))

        print(f"\n=== MODELE {name.upper()} ===")
        print(json.dumps(predictor.info(), indent=2))

        report["models"][name] = {
            "info": predictor.info(),
            "checkpoint_sha256": sha256(path),
            "domains": {}
        }

        all_predictions[name] = {}

        for domain, rows in domains.items():

            print(
                f"\n--- {name.upper()} / {domain} ---"
            )

            metrics, predictions = evaluate(
                predictor, rows
            )

            report["models"][name]["domains"][
                domain
            ] = metrics

            all_predictions[name][domain] = predictions

            save_csv(
                OUTPUT / f"{name}_{domain}_predictions.csv",
                predictions
            )

            print(json.dumps(metrics, indent=2))

    # Comparaison sur les memes images.

    for domain in domains:

        first = all_predictions["v3"][domain]
        second = all_predictions["v4"][domain]

        assert len(first) == len(second)

        for a, b in zip(first, second):

            assert a["path"] == b["path"]
            assert a["target"] == b["target"]

        report["comparisons"][domain] = {
            "both_correct": sum(
                a["correct"] and b["correct"]
                for a, b in zip(first, second)
            ),
            "both_wrong": sum(
                not a["correct"] and not b["correct"]
                for a, b in zip(first, second)
            ),
            "errors_corrected": sum(
                not a["correct"] and b["correct"]
                for a, b in zip(first, second)
            ),
            "new_errors": sum(
                a["correct"] and not b["correct"]
                for a, b in zip(first, second)
            )
        }

    output = OUTPUT / "comparison_v3_v4.json"

    output.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\n=== SYNTHESE FINALE ===")

    for domain in domains:

        print(f"\n{domain.upper()}")

        print(
            f"{'Metrique':<22}"
            f"{'V3':>12}"
            f"{'V4':>12}"
        )

        for key in (
            "accuracy",
            "precision",
            "recall",
            "f1",
            "specificity",
            "balanced_accuracy",
            "roc_auc",
            "tp", "tn", "fp", "fn"
        ):

            a = report["models"]["v3"]["domains"][domain][key]
            b = report["models"]["v4"]["domains"][domain][key]

            a_text = (
                f"{a:.4f}" if a is not None else "N/A"
            )

            b_text = (
                f"{b:.4f}" if b is not None else "N/A"
            )

            print(
                f"{key:<22}{a_text:>12}{b_text:>12}"
            )

        print(
            json.dumps(
                report["comparisons"][domain],
                indent=2
            )
        )

    print("\nRapport final :", output)


if __name__ == "__main__":
    main()
