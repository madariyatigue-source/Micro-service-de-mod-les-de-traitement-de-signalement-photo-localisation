import json
import random
import shutil
import hashlib

from pathlib import Path
from collections import Counter, defaultdict

BANGLADESH = Path(
    "data/processed_bangladesh_v1/manifest.json"
)

OUTDOOR = Path(
    "reports/ml/import_outdoor_garbage.json"
)

AUDIT = Path(
    "reports/ml/audit_outdoor.json"
)

OUTPUT = Path("data/processed_oro_v2")

SEED = 42

CLASSES = ("dechets", "propre")

RATIOS = {
    "train": 0.70,
    "val": 0.15,
    "test": 0.15
}


def load_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def main():

    old = load_json(BANGLADESH)["images"]
    new = load_json(OUTDOOR)["images"]

    audit = load_json(AUDIT)["summary"]

    if audit["internal_pairs"] or audit["cross_pairs"]:
        raise ValueError(
            "Doublons potentiels a traiter avant fusion"
        )

    if OUTPUT.exists():
        raise FileExistsError(
            f"Dataset deja present : {OUTPUT}"
        )

    print("Bangladesh :", len(old))
    print("Outdoor :", len(new))

    # Regroupement approximatif par series
    # de dix numeros consecutifs.
    groups = defaultdict(list)

    for item in new:

        number = int(
            Path(item["source"]).stem
        )

        group_id = f"outdoor_{number // 10:03d}"

        groups[group_id].append(item)

    group_ids = sorted(groups)

    group_counts = {
        gid: Counter(
            item["target_class"]
            for item in groups[gid]
        )
        for gid in group_ids
    }

    totals = Counter(
        item["target_class"]
        for item in new
    )

    print("\n===== GROUPES OUTDOOR =====")

    for gid in group_ids:
        print(gid, dict(group_counts[gid]))

    # Recherche d'une separation equilibree.
    rng = random.Random(SEED)

    splits = list(RATIOS)

    best_score = float("inf")
    best_assignment = None

    for _ in range(30000):

        assignment = rng.choices(
            splits,
            weights=list(RATIOS.values()),
            k=len(group_ids)
        )

        counts = {
            s: Counter()
            for s in splits
        }

        for gid, split in zip(
            group_ids, assignment
        ):
            counts[split].update(
                group_counts[gid]
            )

        valid = all(
            counts[s][cls] > 0
            for s in splits
            for cls in CLASSES
        )

        if not valid:
            continue

        score = 0.0

        for split in splits:
            for cls in CLASSES:

                target = totals[cls] * RATIOS[split]

                score += (
                    (counts[split][cls] - target)
                    / max(target, 1)
                ) ** 2

        if score < best_score:
            best_score = score
            best_assignment = assignment[:]

    if best_assignment is None:
        raise RuntimeError(
            "Separation Outdoor impossible"
        )

    assignments = dict(
        zip(group_ids, best_assignment)
    )

    # Creation des repertoires.
    for split in splits:
        for cls in CLASSES:
            (OUTPUT / split / cls).mkdir(
                parents=True, exist_ok=True
            )

    records = []

    # Copie Bangladesh sans changer les splits.
    for item in old:

        records.append({
            **item,
            "dataset": "bangladesh",
            "input_path": item["processed_path"],
            "group_id": (
                "bangladesh_" + item["group_id"]
            )
        })

    # Affectation des nouvelles images Outdoor.
    for gid, items in groups.items():

        for item in items:

            records.append({
                **item,
                "dataset": "outdoor_garbage",
                "input_path": item["destination"],
                "group_id": gid,
                "split": assignments[gid]
            })

    manifest = {
        "version": "oro_dataset_v2",
        "seed": SEED,
        "outdoor_ratios": RATIOS,
        "outdoor_annotations_reviewed": False,
        "outdoor_grouping": "filename_number_blocks",
        "sources": [
            "bangladesh",
            "outdoor_garbage"
        ],
        "images": [],
        "splits": {
            s: {c: 0 for c in CLASSES}
            for s in splits
        },
        "source_splits": {}
    }

    hash_splits = defaultdict(set)
    group_splits = defaultdict(set)

    for item in records:

        split = item["split"]
        cls = item["target_class"]
        dataset = item["dataset"]

        src = Path(item["input_path"])

        dst = OUTPUT / split / cls / src.name

        if dst.exists():
            raise FileExistsError(dst)

        shutil.copy2(src, dst)

        # Empreinte du fichier effectivement utilise.
        processed_hash = hashlib.sha256(
            dst.read_bytes()
        ).hexdigest()

        manifest["images"].append({
            **item,
            "processed_path": str(dst),
            "processed_sha256": processed_hash
        })

        manifest["splits"][split][cls] += 1

        source_counts = manifest[
            "source_splits"
        ].setdefault(
            dataset,
            {
                s: {c: 0 for c in CLASSES}
                for s in splits
            }
        )

        source_counts[split][cls] += 1

        hash_splits[item["sha256"]].add(split)
        hash_splits[processed_hash].add(split)
        group_splits[item["group_id"]].add(split)

    # Controles d'integrite.
    assert len(records) == len(old) + len(new)

    assert all(
        len(s) == 1
        for s in hash_splits.values()
    ), "Fuite entre empreintes"

    assert all(
        len(s) == 1
        for s in group_splits.values()
    ), "Fuite entre groupes"

    original_splits = {
        item["sha256"]: item["split"]
        for item in old
    }

    for item in manifest["images"]:

        if item["dataset"] == "bangladesh":

            assert (
                item["split"]
                == original_splits[item["sha256"]]
            )

    manifest["checks"] = {
        "group_leakage": 0,
        "exact_hash_leakage": 0,
        "bangladesh_splits_preserved": True
    }

    manifest["total_images"] = len(records)

    (OUTPUT / "manifest.json").write_text(
        json.dumps(
            manifest,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\n===== REPARTITION PAR SOURCE =====")

    print(json.dumps(
        manifest["source_splits"],
        indent=2
    ))

    print("\n===== REPARTITION GLOBALE =====")

    for split, counts in manifest["splits"].items():

        print(
            split,
            counts,
            "Total :", sum(counts.values())
        )

    print("\nTotal :", len(records))
    print("Fuites SHA-256 : 0")
    print("Fuites entre groupes construits : 0")
    print("Splits Bangladesh preserves : OUI")
    print("Dataset :", OUTPUT)


if __name__ == "__main__":
    main()
