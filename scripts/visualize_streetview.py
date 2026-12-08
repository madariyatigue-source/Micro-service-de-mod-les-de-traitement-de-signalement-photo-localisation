
import csv
import random
from pathlib import Path
from collections import defaultdict
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "data/streetview_audit"

random.seed(42)

with open(AUDIT / "manifest.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

classes = defaultdict(list)

for row in rows:
    classes[row["label"]].append(row)

COLS = 4
ROWS = 3
WIDTH = 320
HEIGHT = 180
CAPTION = 40

for label in ["waste", "clean", "unknown"]:

    candidates = classes[label]

    if not candidates:
        continue

    grouped = defaultdict(list)

    for row in candidates:
        grouped[row["group"]].append(row)

    group_names = list(grouped.keys())

    selected_groups = random.sample(
        group_names,
        min(COLS * ROWS, len(group_names))
    )

    samples = [
        random.choice(grouped[group])
        for group in selected_groups
    ]

    sheet = Image.new(
        "RGB",
        (COLS * WIDTH, ROWS * (HEIGHT + CAPTION)),
        "white"
    )

    draw = ImageDraw.Draw(sheet)

    for i, row in enumerate(samples):

        x = (i % COLS) * WIDTH
        y = (i // COLS) * (HEIGHT + CAPTION)

        with Image.open(ROOT / row["path"]) as source:
            img = source.convert("RGB")
            img.thumbnail((WIDTH, HEIGHT))

        sheet.paste(img, (x, y))

        draw.text(
            (x + 5, y + HEIGHT + 3),
            row["file_name"],
            fill="black"
        )

        draw.text(
            (x + 5, y + HEIGHT + 17),
            f"{label} | overflow={row['overflow_instances']}",
            fill="black"
        )

    output = AUDIT / f"sample_{label}.jpg"
    sheet.save(output, quality=90)

    print("Planche generee :", output)
