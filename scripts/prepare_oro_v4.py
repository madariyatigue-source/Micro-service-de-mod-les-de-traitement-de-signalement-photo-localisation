
import csv
import json
import shutil
import hashlib

from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[1]

OLD = ROOT / "data/processed_oro_v3"
OUTPUT = ROOT / "data/processed_oro_v4"
TEMP = ROOT / "data/processed_oro_v4_build"

SELECTION = ROOT / "data/streetview_v4_selection"
AUDIT = ROOT / "data/streetview_audit"

CLASSES = ("dechets", "propre")
SPLITS = ("train", "val", "test")

LABEL_MAP = {
    "waste": "dechets",
    "clean": "propre"
}


def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)

    return h.hexdigest()


def read_csv(path):

    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():

    if OUTPUT.exists() or TEMP.exists():
        raise FileExistsError(
            "Dataset V4 ou dossier temporaire deja present"
        )

    old_manifest = json.loads(
        (OLD / "manifest.json").read_text()
    )

    old = old_manifest["images"]

    train = read_csv(
        SELECTION / "train_candidates.csv"
    )

    val = read_csv(
        SELECTION / "val_candidates.csv"
    )

    test = read_csv(
        AUDIT / "test_valid.csv"
    )

    assert len(old) == 1046
    assert len(train) == 600
    assert len(val) == 200
    assert len(test) == 1413

    train_groups = {r["group"] for r in train}
    val_groups = {r["group"] for r in val}
    test_groups = {r["group"] for r in test}

    assert not train_groups & val_groups
    assert not train_groups & test_groups
    assert not val_groups & test_groups

    print("Separation des groupes : OK")

    records = []
    hash_splits = defaultdict(set)
    group_splits = defaultdict(set)

    # Preservation exacte du dataset V3.

    print("\nVerification du dataset V3...")

    for item in old:

        src = ROOT / item["processed_path"]

        assert src.is_file(), f"Absent : {src}"

        digest = sha256(src)

        assert digest == item["processed_sha256"], (
            f"Image V3 modifiee : {src}"
        )

        split = item["split"]

        hash_splits[item["sha256"]].add(split)
        hash_splits[digest].add(split)

        group_splits[item["group_id"]].add(split)

        records.append({
            **item,
            "input_path": str(src),
            "output_name": src.name
        })

    # Protection du test StreetView.
    # Lecture des empreintes seulement, sans inference.

    print("\nCalcul des empreintes du test reserve...")

    for i, row in enumerate(test, 1):

        digest = sha256(ROOT / row["path"])
        hash_splits[digest].add("test")

        if i % 250 == 0 or i == len(test):
            print(f"[{i}/{len(test)}]", flush=True)

    # Integration des candidats StreetView.

    for split, rows in [
        ("train", train),
        ("val", val)
    ]:

        print(f"\nPreparation StreetView {split}...")

        for row in rows:

            src = ROOT / row["path"]

            assert src.is_file(), f"Absent : {src}"

            cls = LABEL_MAP[row["label"]]
            digest = sha256(src)

            group_id = "streetview_" + row["group"]

            hash_splits[digest].add(split)
            group_splits[group_id].add(split)

            records.append({
                "source": row["path"],
                "input_path": str(src),
                "output_name": "sv_" + src.name,
                "dataset": "streetview_waste",
                "image_id": row["image_id"],
                "original_class": row["label"],
                "target_class": cls,
                "split": split,
                "group_id": group_id,
                "sequence": row["sequence"],
                "sha256": digest,
                "processed_sha256": digest,
                "overflow_area_ratio":
                    float(row["overflow_area_ratio"]),
                "annotation_source": "original_coco",
                "visual_review_completed": False,
                "difficulty": row.get(
                    "difficulty", "not_applicable"
                )
            })

    # Detection des fuites exactes avant copie.

    conflicts = {
        digest: sorted(splits)
        for digest, splits in hash_splits.items()
        if len(splits) > 1
    }

    assert not conflicts, (
        f"Fuites SHA-256 detectees : {conflicts}"
    )

    assert all(
        len(splits) == 1
        for splits in group_splits.values()
    ), "Fuite entre groupes"

    destinations = set()

    for row in records:

        dst = (
            row["split"],
            row["target_class"],
            row["output_name"]
        )

        assert dst not in destinations, (
            f"Destination dupliquee : {dst}"
        )

        destinations.add(dst)

    print("\nControles avant copie : OK")

    # Construction dans un dossier temporaire.

    for split in SPLITS:
        for cls in CLASSES:

            (TEMP / split / cls).mkdir(
                parents=True,
                exist_ok=True
            )

    manifest = {
        "version": "oro_dataset_v4",
        "parent_version": "oro_dataset_v3",
        "seed": 42,
        "parent_manifest_sha256":
            sha256(OLD / "manifest.json"),
        "streetview_train_sha256":
            sha256(SELECTION / "train_candidates.csv"),
        "streetview_val_sha256":
            sha256(SELECTION / "val_candidates.csv"),
        "streetview_test_sha256":
            sha256(AUDIT / "test_valid.csv"),
        "streetview_annotations": "original_coco",
        "visual_review_completed": False,
        "images": [],
        "splits": {
            s: {c: 0 for c in CLASSES}
            for s in SPLITS
        },
        "source_splits": {}
    }

    for i, row in enumerate(records, 1):

        split = row["split"]
        cls = row["target_class"]

        src = Path(row["input_path"])

        relative = (
            Path(split) / cls / row["output_name"]
        )

        dst = TEMP / relative

        shutil.copy2(src, dst)

        digest = sha256(dst)

        assert digest == row["processed_sha256"]

        item = {
            **row,
            "processed_path": str(
                (OUTPUT / relative).relative_to(ROOT)
            ),
            "processed_sha256": digest
        }

        manifest["images"].append(item)
        manifest["splits"][split][cls] += 1

        source_counts = manifest[
            "source_splits"
        ].setdefault(
            row["dataset"],
            {
                s: {c: 0 for c in CLASSES}
                for s in SPLITS
            }
        )

        source_counts[split][cls] += 1

        if i % 250 == 0 or i == len(records):
            print(
                f"Copie [{i}/{len(records)}]",
                flush=True
            )

    expected = {
        "train": {
            "dechets": 617,
            "propre": 868
        },
        "val": {
            "dechets": 145,
            "propre": 114
        },
        "test": {
            "dechets": 48,
            "propre": 54
        }
    }

    assert manifest["splits"] == expected

    assert len(manifest["images"]) == 1846

    manifest["total_images"] = 1846

    manifest["checks"] = {
        "exact_hash_leakage": 0,
        "constructed_group_leakage": 0,
        "streetview_test_excluded": True,
        "historical_test_preserved": True,
        "historical_validation_preserved": True
    }

    (TEMP / "manifest.json").write_text(
        json.dumps(
            manifest,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    TEMP.rename(OUTPUT)

    print("\n=== DATASET V4 ===")

    for split, counts in manifest["splits"].items():

        print(
            split,
            counts,
            "Total :", sum(counts.values())
        )

    print("\nImages totales :", manifest["total_images"])
    print("Fuites SHA-256 : 0")
    print("Fuites entre groupes construits : 0")
    print("Test StreetView reserve :", len(test))
    print("Dataset :", OUTPUT)


if __name__ == "__main__":
    main()
