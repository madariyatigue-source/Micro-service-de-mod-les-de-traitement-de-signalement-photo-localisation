import json
from pathlib import Path

from PIL import Image, ImageOps, ImageDraw

SOURCE = Path("reports/ml/audit_duplicates.json")
OUTPUT = Path("reports/ml/inspection/duplicates.jpg")

report = json.loads(
    SOURCE.read_text(encoding="utf-8")
)

pairs = report["similar_pairs"]

if not pairs:
    print("Aucune paire a inspecter.")
    raise SystemExit(0)

WIDTH = 1000
ROW_HEIGHT = 350

canvas = Image.new(
    "RGB",
    (WIDTH, ROW_HEIGHT * len(pairs)),
    "white"
)

draw = ImageDraw.Draw(canvas)

for i, pair in enumerate(pairs):

    y = i * ROW_HEIGHT

    draw.text(
        (10, y + 5),
        f"Paire {i+1} - Distance : {pair['distance']}",
        fill="black"
    )

    for j, key in enumerate(("image_a", "image_b")):

        item = pair[key]

        with Image.open(item["destination"]) as img:

            img = ImageOps.contain(
                img.convert("RGB"),
                (480, 290)
            )

            x = j * 500

            canvas.paste(
                img,
                (
                    x + (500 - img.width) // 2,
                    y + 25
                )
            )

            draw.text(
                (x + 10, y + 320),
                item["source"].split("/")[-1],
                fill="black"
            )

    draw.line(
        (0, y + ROW_HEIGHT - 1,
         WIDTH, y + ROW_HEIGHT - 1),
        fill="gray",
        width=2
    )

OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True
)

canvas.save(OUTPUT, quality=92)

print("Planche generee :", OUTPUT)
print("Paires :", len(pairs))

