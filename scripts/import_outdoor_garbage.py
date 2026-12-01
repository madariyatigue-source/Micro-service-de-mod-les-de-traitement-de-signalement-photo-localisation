import ast
import csv
import hashlib
import io
import json
import tarfile

from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps

SOURCE = Path("data/sources/outdoor_garbage")
ARCHIVE = SOURCE / "images.tar.gz"
CSV_FILE = SOURCE / "outdoor_garbage.csv"

OUTPUT = Path("data/raw_outdoor_garbage")
REPORT = Path("reports/ml/import_outdoor_garbage.json")

MAX_SIDE = 512
MIN_SIDE = 64


def main():

    annotations = {}

    with CSV_FILE.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        for row in csv.DictReader(f):

            tags = ast.literal_eval(
                row["annotations"]
            )

            labels = sorted({
                tag["label"] for tag in tags
            })

            name = row["image_name"]

            if name in annotations:
                raise ValueError(
                    f"Annotation dupliquee : {name}"
                )

            annotations[name] = labels

    print("Annotations CSV :", len(annotations))

    for cls in ("dechets", "propre"):
        (OUTPUT / cls).mkdir(
            parents=True, exist_ok=True
        )

    images = []
    errors = []
    ignored = []
    encountered = set()
    counts = Counter()
    original_counts = Counter()

    with tarfile.open(ARCHIVE, "r|gz") as archive:

        for member in archive:

            if not member.isfile():
                continue

            name = Path(member.name).name

            if name not in annotations:
                ignored.append(member.name)
                continue

            if name in encountered:
                raise ValueError(
                    f"Image dupliquee dans archive : {name}"
                )

            encountered.add(name)

            labels = annotations[name]

            try:

                if (
                    "is_full" in labels
                    and "is_empty" in labels
                ):
                    raise ValueError(
                        "Annotations contradictoires"
                    )

                if (
                    "is_full" in labels
                    or "is_scattered" in labels
                ):
                    target = "dechets"

                elif "is_empty" in labels:
                    target = "propre"

                else:
                    raise ValueError(
                        f"Labels inconnus : {labels}"
                    )

                with archive.extractfile(member) as f:
                    content = f.read()

                with Image.open(
                    io.BytesIO(content)
                ) as im:
                    im.verify()

                with Image.open(
                    io.BytesIO(content)
                ) as im:

                    original_size = im.size

                    if min(im.size) < MIN_SIDE:
                        raise ValueError(
                            "Image trop petite"
                        )

                    img = ImageOps.exif_transpose(im)
                    img = img.convert("RGB")

                    img.thumbnail(
                        (MAX_SIDE, MAX_SIDE),
                        Image.Resampling.LANCZOS
                    )

                    destination = (
                        OUTPUT
                        / target
                        / f"outdoor_{Path(name).stem}.jpg"
                    )

                    img.save(
                        destination,
                        format="JPEG",
                        quality=90
                    )

                    images.append({
                        "dataset": "outdoor_garbage",
                        "source": member.name,
                        "destination": str(destination),
                        "original_class": "+".join(labels),
                        "labels": labels,
                        "target_class": target,
                        "original_size": original_size,
                        "new_size": img.size,
                        "sha256": hashlib.sha256(
                            content
                        ).hexdigest()
                    })

                    counts[target] += 1
                    original_counts[
                        "+".join(labels)
                    ] += 1

                    print(
                        f"[{len(images)}/{len(annotations)}] "
                        f"{name} -> {target}",
                        flush=True
                    )

            except Exception as exc:

                errors.append({
                    "file": name,
                    "error": str(exc)
                })

    missing = sorted(
        set(annotations) - encountered
    )

    report = {
        "dataset": "outdoor_garbage",
        "source_archive": str(ARCHIVE),
        "source_csv": str(CSV_FILE),
        "max_side": MAX_SIDE,
        "counts": dict(counts),
        "original_counts": dict(original_counts),
        "total_imported": len(images),
        "errors": errors,
        "ignored": ignored,
        "missing": missing,
        "images": images
    }

    REPORT.parent.mkdir(
        parents=True, exist_ok=True
    )

    REPORT.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\n===== RESULTAT =====")
    print("Classes :", dict(counts))
    print("Annotations :", dict(original_counts))
    print("Total :", len(images))
    print("Erreurs :", errors)
    print("Ignores :", ignored)
    print("Images manquantes :", missing)
    print("Rapport :", REPORT)


if __name__ == "__main__":
    main()
