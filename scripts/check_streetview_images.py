
import csv
import json
from pathlib import Path
from collections import Counter
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "data/streetview_audit"

with open(AUDIT / "manifest.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

bad_images = []
valid_images = []
total = len(rows)

print("Images a verifier :", total)

for i, row in enumerate(rows, 1):

    try:
        with Image.open(ROOT / row["path"]) as img:
            img.load()

        valid_images.append(row)

    except (OSError, ValueError) as exc:

        bad_images.append({
            **row,
            "error": str(exc)
        })

        print(
            f"\nIMAGE INVALIDE : {row['file_name']}"
            f" | {row['label']} | {exc}",
            flush=True
        )

    if i % 250 == 0 or i == total:

        print(
            f"[{i}/{total}] "
            f"Valides : {len(valid_images)} | "
            f"Invalides : {len(bad_images)}",
            flush=True
        )

report = {
    "total": total,
    "valid": len(valid_images),
    "invalid": len(bad_images),
    "invalid_by_class": dict(
        Counter(r["label"] for r in bad_images)
    ),
    "invalid_images": bad_images
}

(AUDIT / "image_integrity_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

with open(
    AUDIT / "manifest_valid.csv",
    "w", newline="", encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f, fieldnames=list(rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(valid_images)

print("\n=== BILAN FINAL ===")
print("Total :", total)
print("Valides :", len(valid_images))
print("Invalides :", len(bad_images))
print("Classes invalides :", report["invalid_by_class"])
print("Rapport :", AUDIT / "image_integrity_report.json")

