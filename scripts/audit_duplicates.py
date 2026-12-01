import json

from pathlib import Path
from collections import defaultdict, Counter
from itertools import combinations

from PIL import Image

from app.ml.dataset import (
    dhash,
    hamming,
    HASH_DISTANCE,
)

SOURCE = Path(
    "reports/ml/import_bangladesh.json"
)

OUTPUT = Path(
    "reports/ml/audit_duplicates.json"
)


def main():

    report = json.loads(
        SOURCE.read_text(encoding="utf-8")
    )

    images = report["images"]

    # 1. Regroupement des doublons exacts

    exact_groups = defaultdict(list)

    for item in images:
        exact_groups[item["sha256"]].append(item)

    exact_duplicates = []
    exact_conflicts = []
    unique_images = []

    for group in exact_groups.values():

        group = sorted(
            group,
            key=lambda item: item["source"]
        )

        classes = {
            item["target_class"]
            for item in group
        }

        if len(classes) > 1:
            exact_conflicts.append(group)
            continue

        unique_images.append(group[0])

        if len(group) > 1:

            exact_duplicates.append({
                "kept": group[0],
                "redundant": group[1:]
            })

    print("Images initiales :", len(images))
    print("Images uniques :", len(unique_images))
    print("Conflits exacts :", len(exact_conflicts))

    # 2. Calcul des empreintes perceptuelles

    fingerprints = []

    for index, item in enumerate(unique_images, 1):

        path = Path(item["destination"])

        with Image.open(path) as image:

            fingerprint = dhash(
                image.convert("RGB")
            )

        fingerprints.append(
            (item, fingerprint)
        )

        if index % 100 == 0:

            print(
                f"Empreintes : "
                f"{index}/{len(unique_images)}",
                flush=True
            )

    # 3. Comparaison des empreintes

    similar_pairs = []
    conflicts = []
    distances = Counter()

    for first, second in combinations(
        fingerprints, 2
    ):

        image_a, hash_a = first
        image_b, hash_b = second

        distance = hamming(hash_a, hash_b)

        if distance > HASH_DISTANCE:
            continue

        distances[distance] += 1

        pair = {
            "distance": distance,
            "image_a": image_a,
            "image_b": image_b
        }

        if (
            image_a["target_class"]
            != image_b["target_class"]
        ):

            conflicts.append(pair)

        else:

            similar_pairs.append(pair)

    # 4. Identification des images concernees

    concerned = set()

    for pair in similar_pairs:

        concerned.add(
            pair["image_a"]["destination"]
        )

        concerned.add(
            pair["image_b"]["destination"]
        )

    # 5. Generation du rapport

    result = {
        "total_images": len(images),
        "unique_images": len(unique_images),

        "exact_groups": len(exact_duplicates),

        "exact_redundant": sum(
            len(group["redundant"])
            for group in exact_duplicates
        ),

        "exact_conflicts": exact_conflicts,

        "hash_distance_threshold": HASH_DISTANCE,

        "perceptual_pairs": len(similar_pairs),

        "perceptual_images": len(concerned),

        "perceptual_conflicts": len(conflicts),

        "distance_distribution": dict(distances),

        "unique_class_counts": dict(
            Counter(
                item["target_class"]
                for item in unique_images
            )
        ),

        "exact_duplicates": exact_duplicates,

        "similar_pairs": similar_pairs,

        "conflicts": conflicts
    }

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    OUTPUT.write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\n========== RESULTAT ==========")

    print("Images initiales :", len(images))

    print("Images uniques :", len(unique_images))

    print(
        "Doublons exacts :",
        result["exact_redundant"]
    )

    print(
        "Paires perceptuelles :",
        len(similar_pairs)
    )

    print(
        "Images similaires concernees :",
        len(concerned)
    )

    print(
        "Conflits entre classes :",
        len(conflicts)
    )

    print(
        "Distribution des distances :",
        dict(sorted(distances.items()))
    )

    print(
        "Classes uniques :",
        result["unique_class_counts"]
    )

    print("Rapport :", OUTPUT)

    print("\n===== CONFLITS =====")

    for pair in conflicts:

        print(
            pair["distance"],
            pair["image_a"]["source"],
            "<->",
            pair["image_b"]["source"]
        )


if __name__ == "__main__":
    main()
