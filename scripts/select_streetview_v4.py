
import csv
import json
import random

from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[1]

AUDIT = ROOT / "data/streetview_audit"
OUTPUT = ROOT / "data/streetview_v4_selection"
PREDICTIONS = (
    ROOT / "reports/ml/streetview/v3_crop_predictions.csv"
)

SEED = 42
RNG = random.Random(SEED)

TRAIN_PER_CLASS = 300
VAL_PER_CLASS = 100

MIN_FRAME_GAP = 5


def read_csv(path):

    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):

    if not rows:
        raise RuntimeError("Selection vide")

    with open(
        path, "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


def frame_number(row):

    return int(
        Path(row["file_name"]).stem.rsplit("_", 1)[-1]
    )


def select_diverse(rows, count, selected=None, gap=MIN_FRAME_GAP):

    selected = list(selected or [])
    chosen = []

    used_ids = {
        r["image_id"] for r in selected
    }

    frames = defaultdict(list)
    group_counts = Counter()

    for row in selected:

        frames[row["sequence"]].append(
            frame_number(row)
        )

        group_counts[row["group"]] += 1

    pools = defaultdict(list)

    for row in rows:

        if row["image_id"] not in used_ids:
            pools[row["group"]].append(row)

    for pool in pools.values():
        RNG.shuffle(pool)

    while len(chosen) < count:

        progress = False

        groups = list(pools)
        RNG.shuffle(groups)

        groups.sort(
            key=lambda g: group_counts[g]
        )

        for group in groups:

            pool = pools[group]

            while pool:

                row = pool.pop()

                frame = frame_number(row)
                sequence = row["sequence"]

                too_close = any(
                    abs(frame - previous) < gap
                    for previous in frames[sequence]
                )

                if too_close:
                    continue

                chosen.append(row)

                frames[sequence].append(frame)
                group_counts[group] += 1

                progress = True
                break

            if len(chosen) >= count:
                break

        if not progress:
            break

    return chosen


def main():

    OUTPUT.mkdir(parents=True, exist_ok=True)

    development = read_csv(
        AUDIT / "development_valid.csv"
    )

    test = read_csv(
        AUDIT / "test_valid.csv"
    )

    predictions = {
        r["image_id"]: r
        for r in read_csv(PREDICTIONS)
    }

    assert len(development) == 5648
    assert len(test) == 1413

    assert set(predictions) == {
        r["image_id"] for r in development
    }

    groups = defaultdict(list)

    for row in development:
        groups[row["group"]].append(row)

    test_groups = {
        r["group"] for r in test
    }

    assert not set(groups) & test_groups

    # Reservation de six groupes de validation.
    # Choix base sur les classes, pas sur les scores V3.

    group_names = sorted(groups)

    totals = Counter(
        r["label"] for r in development
    )

    best_score = float("inf")
    val_groups = None

    for _ in range(10000):

        candidate = set(
            RNG.sample(group_names, 6)
        )

        counts = Counter(
            r["label"]
            for g in candidate
            for r in groups[g]
        )

        if min(
            counts["waste"], counts["clean"]
        ) < VAL_PER_CLASS * 2:
            continue

        score = sum(
            abs(counts[c] / totals[c] - 0.20)
            for c in ("waste", "clean")
        )

        if score < best_score:

            best_score = score
            val_groups = candidate

    if val_groups is None:
        raise RuntimeError(
            "Partition de validation introuvable"
        )

    train_groups = set(groups) - val_groups

    assert not train_groups & val_groups
    assert not train_groups & test_groups
    assert not val_groups & test_groups

    train_pool = [
        r for r in development
        if r["group"] in train_groups
    ]

    val_pool = [
        r for r in development
        if r["group"] in val_groups
    ]

    training = []
    validation = []

    # Validation : choix diversifie,
    # sans utiliser les erreurs du modele.

    for label in ("waste", "clean"):

        candidates = [
            r for r in val_pool
            if r["label"] == label
        ]

        selected = select_diverse(
            candidates,
            VAL_PER_CLASS,
            selected=validation,
            gap=3
        )

        validation.extend(selected)

    # Entrainement :
    # jusqu'a 60 % d'exemples difficiles.
    # Le reste est choisi dans les exemples faciles.

    for label in ("waste", "clean"):

        candidates = [
            r for r in train_pool
            if r["label"] == label
        ]

        hard = []
        easy = []

        for row in candidates:

            pred = predictions[row["image_id"]]

            target = int(row["target"])

            error = (
                int(pred["full_prediction"]) != target
                or int(pred["crop_prediction"]) != target
            )

            item = {
                **row,
                "difficulty": "hard" if error else "easy",
                "v3_full_score": pred["full_score"],
                "v3_crop_score": pred["crop_score"]
            }

            if error:
                hard.append(item)
            else:
                easy.append(item)

        hard_selected = select_diverse(
            hard,
            int(TRAIN_PER_CLASS * 0.60),
            selected=training
        )

        easy_selected = select_diverse(
            easy,
            TRAIN_PER_CLASS - len(hard_selected),
            selected=training + hard_selected
        )

        selected = hard_selected + easy_selected

        if len(selected) < TRAIN_PER_CLASS:

            fallback = select_diverse(
                hard + easy,
                TRAIN_PER_CLASS - len(selected),
                selected=training + selected
            )

            selected.extend(fallback)

        training.extend(selected)

    assert len(training) == TRAIN_PER_CLASS * 2, (
        "Nombre insuffisant d'images train diversifiees"
    )

    print("Validation selectionnee :", len(validation))
    print("Distribution validation :", Counter(r["label"] for r in validation))
    print("Groupes validation :", sorted(val_groups))

    assert len(validation) == VAL_PER_CLASS * 2, (
        "Nombre insuffisant d'images val diversifiees"
    )

    train_ids = {
        r["image_id"] for r in training
    }

    val_ids = {
        r["image_id"] for r in validation
    }

    test_ids = {
        r["image_id"] for r in test
    }

    assert len(train_ids) == len(training)
    assert len(val_ids) == len(validation)

    assert not train_ids & val_ids
    assert not train_ids & test_ids
    assert not val_ids & test_ids

    write_csv(
        OUTPUT / "train_candidates.csv",
        training
    )

    write_csv(
        OUTPUT / "val_candidates.csv",
        validation
    )

    report = {
        "seed": SEED,
        "minimum_frame_gap": MIN_FRAME_GAP,
        "validation_minimum_frame_gap": 3,
        "train_groups": sorted(train_groups),
        "val_groups": sorted(val_groups),
        "test_groups": sorted(test_groups),
        "train_distribution": dict(
            Counter(r["label"] for r in training)
        ),
        "val_distribution": dict(
            Counter(r["label"] for r in validation)
        ),
        "difficulty_distribution": dict(
            Counter(
                (r["difficulty"])
                for r in training
            )
        ),
        "train_by_group": dict(
            Counter(r["group"] for r in training)
        ),
        "val_by_group": dict(
            Counter(r["group"] for r in validation)
        ),
        "test_images": len(test),
        "visual_review_completed": False
    }

    (OUTPUT / "selection_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\n=== SELECTION V4 ===")
    print(json.dumps(report, indent=2))

    print("\nTrain :", len(training))
    print("Validation :", len(validation))
    print("Test reserve :", len(test))
    print("Aucune intersection entre les groupes.")

    print("\nSelection provisoire :", OUTPUT)


if __name__ == "__main__":
    main()
