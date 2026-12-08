
import csv
import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "data/streetview_audit"

with open(
    AUDIT / "image_integrity_report.json",
    encoding="utf-8"
) as f:
    integrity = json.load(f)

invalid = {
    row["file_name"]
    for row in integrity["invalid_images"]
}

report = {}
split_groups = {}

for split in ["development", "test"]:

    source = AUDIT / f"{split}.csv"
    destination = AUDIT / f"{split}_valid.csv"

    with open(source, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    valid = [
        row for row in rows
        if row["file_name"] not in invalid
    ]

    removed = [
        row for row in rows
        if row["file_name"] in invalid
    ]

    with open(
        destination, "w",
        newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(valid)

    distribution = Counter(
        row["label"] for row in valid
    )

    split_groups[split] = {
        row["group"] for row in valid
    }

    report[split] = {
        "original": len(rows),
        "valid": len(valid),
        "removed": len(removed),
        "distribution": dict(distribution),
        "removed_files": [
            row["file_name"] for row in removed
        ]
    }

    print(f"\n=== {split.upper()} ===")
    print("Original :", len(rows))
    print("Valides :", len(valid))
    print("Exclues :", len(removed))
    print("Distribution :", dict(distribution))
    print("Fichier :", destination)

assert not (
    split_groups["development"]
    & split_groups["test"]
)

(AUDIT / "clean_split_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nAucune intersection entre les groupes.")
print("Nettoyage termine.")
