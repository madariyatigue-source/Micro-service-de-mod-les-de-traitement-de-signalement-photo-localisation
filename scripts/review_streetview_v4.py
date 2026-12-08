
import csv
import json
import math

from pathlib import Path
from collections import defaultdict

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]

SELECTION = ROOT / "data/streetview_v4_selection"
OUTPUT = SELECTION / "review"

SOURCE = (
    ROOT /
    "data/raw/streetview_waste/Segmentation Task"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

with open(
    SOURCE / "labels.json",
    encoding="utf-8"
) as f:
    data = json.load(f)

overflow_id = next(
    c["id"] for c in data["categories"]
    if c["name"].lower() == "overflow"
)

annotations = defaultdict(list)

for ann in data["annotations"]:
    annotations[ann["image_id"]].append(ann)

COLS = 3
ROWS = 4
PER_PAGE = COLS * ROWS

WIDTH = 400
HEIGHT = 225
CAPTION = 45

review_rows = []

for split in ("train", "val"):

    with open(
        SELECTION / f"{split}_candidates.csv",
        encoding="utf-8"
    ) as f:
        records = list(csv.DictReader(f))

    for label in ("waste", "clean"):

        rows = [
            r for r in records
            if r["label"] == label
        ]

        folder = OUTPUT / split / label
        folder.mkdir(parents=True, exist_ok=True)

        pages = math.ceil(
            len(rows) / PER_PAGE
        )

        for page in range(pages):

            batch = rows[
                page * PER_PAGE:
                (page + 1) * PER_PAGE
            ]

            sheet = Image.new(
                "RGB",
                (COLS * WIDTH, ROWS * (HEIGHT + CAPTION)),
                "white"
            )

            draw = ImageDraw.Draw(sheet)

            for i, row in enumerate(batch):

                x = (i % COLS) * WIDTH
                y = (i // COLS) * (HEIGHT + CAPTION)

                with Image.open(
                    ROOT / row["path"]
                ) as source:

                    image = source.convert("RGB")

                image_width, image_height = image.size

                thumb = image.resize(
                    (WIDTH, HEIGHT),
                    Image.Resampling.LANCZOS
                )

                overlay = ImageDraw.Draw(thumb)

                sx = WIDTH / image_width
                sy = HEIGHT / image_height

                for ann in annotations[
                    int(row["image_id"])
                ]:

                    if ann["category_id"] != overflow_id:
                        continue

                    bx, by, bw, bh = ann["bbox"]

                    overlay.rectangle(
                        (
                            bx * sx,
                            by * sy,
                            (bx + bw) * sx,
                            (by + bh) * sy
                        ),
                        outline="red",
                        width=2
                    )

                sheet.paste(thumb, (x, y))

                draw.text(
                    (x + 5, y + HEIGHT + 4),
                    row["file_name"],
                    fill="black"
                )

                draw.text(
                    (x + 5, y + HEIGHT + 21),
                    f"ID={row['image_id']} | {label}",
                    fill="black"
                )

                review_rows.append({
                    "image_id": row["image_id"],
                    "file_name": row["file_name"],
                    "split": split,
                    "proposed_label": label,
                    "page": page + 1,
                    "decision": "pending",
                    "comment": ""
                })

            sheet.save(
                folder / f"page_{page + 1:03d}.jpg",
                quality=90
            )

        print(
            split, label,
            "| Images :", len(rows),
            "| Planches :", pages
        )

with open(
    SELECTION / "review_decisions.csv",
    "w", newline="", encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f, fieldnames=list(review_rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(review_rows)

print("\nPlanches :", OUTPUT)
print("Fichier de decisions : review_decisions.csv")
