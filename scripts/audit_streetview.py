
import csv
import json
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "data/raw/streetview_waste/Segmentation Task"
OUTPUT = ROOT / "data/streetview_audit"

OUTPUT.mkdir(parents=True, exist_ok=True)

with open(SOURCE / "labels.json", encoding="utf-8") as f:
    data = json.load(f)

categories = {
    c["id"]: c["name"]
    for c in data["categories"]
}

overflow_id = next(
    cid for cid, name in categories.items()
    if name.lower() == "overflow"
)

annotations = defaultdict(list)

for ann in data["annotations"]:
    annotations[ann["image_id"]].append(ann)

rows = []
distribution = Counter()
groups = defaultdict(Counter)
missing = []

for img in data["images"]:

    name = img["file_name"]
    path = SOURCE / "images" / name

    if not path.is_file():
        missing.append(name)
        continue

    anns = annotations[img["id"]]

    overflow = [
        a for a in anns
        if a["category_id"] == overflow_id
    ]

    if overflow:
        label = "waste"
        target = 1
    elif anns:
        label = "clean"
        target = 0
    else:
        label = "unknown"
        target = -1

    group = name.split("_")[0]
    sequence = name.rsplit("_", 1)[0]

    overflow_area = sum(
        a.get("area", 0) for a in overflow
    )

    image_area = img["width"] * img["height"]

    row = {
        "image_id": img["id"],
        "file_name": name,
        "path": str(path.relative_to(ROOT)),
        "group": group,
        "sequence": sequence,
        "label": label,
        "target": target,
        "annotations": len(anns),
        "overflow_instances": len(overflow),
        "overflow_area": round(overflow_area, 2),
        "overflow_area_ratio": round(
            overflow_area / image_area, 8
        )
    }

    rows.append(row)
    distribution[label] += 1
    groups[group][label] += 1

manifest = OUTPUT / "manifest.csv"

if not rows:
    raise RuntimeError("Aucune image trouvee")

with open(manifest, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(rows[0].keys())
    )
    writer.writeheader()
    writer.writerows(rows)

print("\n=== DISTRIBUTION DES CLASSES ===")

for label, count in distribution.items():
    print(f"{label:<12} : {count}")

print("\n=== DISTRIBUTION PAR GROUPE ===")

print(
    f"{'Groupe':<10}"
    f"{'Waste':>10}"
    f"{'Clean':>10}"
    f"{'Unknown':>10}"
    f"{'Total':>10}"
)

for group, counts in sorted(groups.items()):

    print(
        f"{group:<10}"
        f"{counts['waste']:>10}"
        f"{counts['clean']:>10}"
        f"{counts['unknown']:>10}"
        f"{sum(counts.values()):>10}"
    )

report = {
    "total_images": len(data["images"]),
    "available_images": len(rows),
    "missing_images": missing,
    "distribution": dict(distribution),
    "number_of_groups": len(groups),
    "groups": {
        group: dict(counts)
        for group, counts in sorted(groups.items())
    }
}

report_path = OUTPUT / "audit_report.json"

with open(report_path, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=4)

print("\n=== BILAN ===")
print("Images disponibles :", len(rows))
print("Images manquantes :", len(missing))
print("Nombre de groupes :", len(groups))
print("Manifeste :", manifest)
print("Rapport :", report_path)
