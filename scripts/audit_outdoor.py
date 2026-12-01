import json

from pathlib import Path
from itertools import combinations
from collections import Counter

from PIL import Image

from app.ml.dataset import dhash, hamming, HASH_DISTANCE

BANGLADESH = Path(
    "data/processed_bangladesh_v1/manifest.json"
)

OUTDOOR = Path(
    "reports/ml/import_outdoor_garbage.json"
)

OUTPUT = Path(
    "reports/ml/audit_outdoor.json"
)


def fingerprint(item, path_key):

    with Image.open(item[path_key]) as im:
        return dhash(im.convert("RGB"))


def main():

    bangladesh = json.loads(
        BANGLADESH.read_text()
    )["images"]

    outdoor = json.loads(
        OUTDOOR.read_text()
    )["images"]

    print("Bangladesh :", len(bangladesh))
    print("Outdoor :", len(outdoor))

    old_hashes = [
        (item, fingerprint(item, "processed_path"))
        for item in bangladesh
    ]

    new_hashes = [
        (item, fingerprint(item, "destination"))
        for item in outdoor
    ]

    internal_pairs = []
    cross_pairs = []

    def compare(first, second):

        a, ha = first
        b, hb = second

        exact = a["sha256"] == b["sha256"]

        distance = hamming(ha, hb)

        if not exact and distance > HASH_DISTANCE:
            return None

        return {
            "image_a": a,
            "image_b": b,
            "distance": distance,
            "exact": exact,
            "conflict": (
                a["target_class"]
                != b["target_class"]
            )
        }

    # Comparaisons internes Outdoor.
    for first, second in combinations(new_hashes, 2):

        pair = compare(first, second)

        if pair is not None:
            internal_pairs.append(pair)

    # Comparaisons Outdoor / Bangladesh.
    for first in new_hashes:

        for second in old_hashes:

            pair = compare(first, second)

            if pair is not None:
                cross_pairs.append(pair)

    all_pairs = internal_pairs + cross_pairs

    summary = {
        "bangladesh_images": len(bangladesh),
        "outdoor_images": len(outdoor),

        "internal_comparisons":
            len(outdoor) * (len(outdoor) - 1) // 2,

        "cross_comparisons":
            len(outdoor) * len(bangladesh),

        "internal_pairs": len(internal_pairs),
        "cross_pairs": len(cross_pairs),

        "internal_exact": sum(
            p["exact"] for p in internal_pairs
        ),

        "cross_exact": sum(
            p["exact"] for p in cross_pairs
        ),

        "conflicts": sum(
            p["conflict"] for p in all_pairs
        ),

        "cross_pairs_by_split": dict(Counter(
            p["image_b"]["split"]
            for p in cross_pairs
        ))
    }

    report = {
        "summary": summary,
        "internal_pairs": internal_pairs,
        "cross_pairs": cross_pairs
    }

    OUTPUT.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\n===== RESULTATS =====")
    print(json.dumps(summary, indent=2))

    for category, pairs in (
        ("INTERNES", internal_pairs),
        ("INTER-DATASETS", cross_pairs)
    ):

        print(f"\n===== {category} =====")

        for i, pair in enumerate(pairs, 1):

            print(
                f"Paire {i} | "
                f"Distance={pair['distance']} | "
                f"Exact={pair['exact']} | "
                f"Conflit={pair['conflict']}"
            )

            print(" A :", pair["image_a"]["source"])
            print(" B :", pair["image_b"]["source"])

    print("\nRapport :", OUTPUT)


if __name__ == "__main__":
    main()

