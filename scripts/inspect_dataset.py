import json
import random
from pathlib import Path
from collections import defaultdict

from PIL import Image, ImageOps, ImageDraw

REPORT = Path("reports/ml/import_bangladesh.json")
OUTPUT = Path("reports/ml/inspection")

SAMPLES = 48
COLUMNS = 6
CELL_WIDTH = 200
CELL_HEIGHT = 180

random.seed(42)


def main():

    OUTPUT.mkdir(parents=True, exist_ok=True)

    report = json.loads(
        REPORT.read_text(encoding="utf-8")
    )

    groups = defaultdict(list)

    for item in report["images"]:
        groups[item["original_class"]].append(item)

    for classe, items in sorted(groups.items()):

        samples = random.sample(
            items, min(SAMPLES, len(items))
        )

        rows = (
            len(samples) + COLUMNS - 1
        ) // COLUMNS

        canvas = Image.new(
            "RGB",
            (
                COLUMNS * CELL_WIDTH,
                rows * CELL_HEIGHT + 40
            ),
            "white"
        )

        draw = ImageDraw.Draw(canvas)

        draw.text(
            (10, 10),
            f"{classe} - {len(samples)}/{len(items)} images",
            fill="black"
        )

        for index, item in enumerate(samples):

            path = Path(item["destination"])

            with Image.open(path) as img:

                img = ImageOps.contain(
                    img.convert("RGB"),
                    (190, 145)
                )

                x = (index % COLUMNS) * CELL_WIDTH
                y = (index // COLUMNS) * CELL_HEIGHT + 40

                canvas.paste(
                    img,
                    (
                        x + (CELL_WIDTH - img.width) // 2,
                        y
                    )
                )

                draw.text(
                    (x + 5, y + 150),
                    f"{index + 1:03d} - {classe}",
                    fill="black"
                )

        destination = OUTPUT / f"{classe}.jpg"

        canvas.save(destination, quality=90)

        mapping = OUTPUT / f"{classe}.json"

        mapping.write_text(
            json.dumps(
                samples,
                indent=2,
                ensure_ascii=False
            ),
            encoding="utf-8"
        )

        print(
            f"{classe}: {len(samples)} images "
            f"selectionnees -> {destination}"
        )


if __name__ == "__main__":
    main()
