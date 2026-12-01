import hashlib
import json
import io
from pathlib import Path
from collections import Counter
from zipfile import ZipFile

from PIL import Image, ImageOps

ARCHIVE = Path("data/sources/bangladesh/bangladesh_v1.zip")
OUTPUT = Path("data/raw")
REPORT = Path("reports/ml/import_bangladesh.json")

MAX_SIDE = 512
MIN_SIDE = 64

CLASS_MAP = {
    "positive": "dechets",
    "negative": "propre",
    "critical_negative": "propre",
}

counts = Counter()
errors = []
ignored = []
manifest = []


def main():

    if not ARCHIVE.is_file():
        raise FileNotFoundError(ARCHIVE)

    for classe in CLASS_MAP.values():
        (OUTPUT / classe).mkdir(
            parents=True, exist_ok=True
        )

    REPORT.parent.mkdir(
        parents=True, exist_ok=True
    )

    with ZipFile(ARCHIVE) as archive:

        entries = [
            item for item in archive.infolist()
            if not item.is_dir()
        ]

        total = len(entries)

        for index, item in enumerate(entries, 1):

            source = Path(item.filename)
            original_class = source.parent.name.lower()

            target_class = CLASS_MAP.get(original_class)

            if target_class is None:
                ignored.append(item.filename)
                continue

            try:
                with archive.open(item) as file:
                    content = file.read()

                with Image.open(io.BytesIO(content)) as image:
                    image.verify()

                with Image.open(io.BytesIO(content)) as image:

                    if min(image.size) < MIN_SIDE:
                        raise ValueError("Image trop petite")

                    original_size = image.size

                    image = ImageOps.exif_transpose(image)
                    image = image.convert("RGB")

                    image.thumbnail(
                        (MAX_SIDE, MAX_SIDE),
                        Image.Resampling.LANCZOS
                    )

                    digest = hashlib.sha256(
                        item.filename.encode("utf-8")
                    ).hexdigest()[:16]

                    filename = (
                        f"bangladesh_{original_class}_{digest}.jpg"
                    )

                    destination = (
                        OUTPUT / target_class / filename
                    )

                    image.save(
                        destination,
                        format="JPEG",
                        quality=90
                    )

                    manifest.append({
                        "source": item.filename,
                        "destination": str(destination),
                        "original_class": original_class,
                        "target_class": target_class,
                        "original_size": original_size,
                        "new_size": image.size,
                        "sha256": hashlib.sha256(
                            content
                        ).hexdigest()
                    })

                    counts[target_class] += 1

            except (OSError, ValueError, Image.DecompressionBombError) as error:

                errors.append({
                    "file": item.filename,
                    "error": str(error)
                })

            if index % 50 == 0 or index == total:

                print(
                    f"[{index}/{total}] "
                    f"Importees : {sum(counts.values())} | "
                    f"Erreurs : {len(errors)}",
                    flush=True
                )

    report = {
        "source_archive": str(ARCHIVE),
        "max_side": MAX_SIDE,
        "counts": dict(counts),
        "total_imported": sum(counts.values()),
        "errors": errors,
        "ignored": ignored,
        "images": manifest
    }

    REPORT.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\n========== RESULTAT ==========")

    for classe, nombre in counts.items():
        print(f"{classe}: {nombre}")

    print("Total :", sum(counts.values()))
    print("Erreurs :", len(errors))
    print("Ignores :", len(ignored))
    print("Rapport :", REPORT)


if __name__ == "__main__":
    main()
