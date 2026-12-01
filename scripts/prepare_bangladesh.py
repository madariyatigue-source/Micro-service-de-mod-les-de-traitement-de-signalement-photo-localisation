import json
import random
import re
import shutil

from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

SOURCE = Path("reports/ml/import_bangladesh.json")
AUDIT = Path("reports/ml/audit_duplicates.json")
OUTPUT = Path("data/processed_bangladesh_v1")

SEED = 42

RATIOS = {
    "train": 0.70,
    "val": 0.15,
    "test": 0.15,
}

CLASSES = ("dechets", "propre")

ORIGINAL_CLASSES = (
    "positive",
    "negative",
    "critical_negative",
)


def load_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def group_key(item):

    name = Path(item["source"]).name

    # Reconnaissance des dates, y compris WhatsApp.
    match = re.search(r"20\d{6}", name)

    if match:
        date = match.group()

        try:
            datetime.strptime(date, "%Y%m%d")
            return f"date_{date}"
        except ValueError:
            pass

    # Series provenant potentiellement du meme appareil.
    if re.match(r"IMG[_-]?\d{4}(?!\d)", name, re.I):
        return "serie_camera_img"

    # Images numerotees sans date.
    if re.match(r"\d+_", name):
        return "serie_numerique"

    return "origine_inconnue"


def main():

    source = load_json(SOURCE)
    audit = load_json(AUDIT)

    images = {
        item["destination"]: item
        for item in source["images"]
    }

    if audit["exact_conflicts"] or audit["conflicts"]:
        raise ValueError(
            "Conflits d'annotations a traiter."
        )

    # Structure permettant de fusionner les groupes.
    parent = {
        path: path for path in images
    }

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        parent[find(a)] = find(b)

    # Regroupement conservateur par date ou serie.
    sessions = defaultdict(list)

    for path, item in images.items():
        sessions[group_key(item)].append(path)

    for members in sessions.values():
        for path in members[1:]:
            union(members[0], path)

    removed = set()
    exclusions = []

    # Doublons exacts.
    for group in audit["exact_duplicates"]:

        kept = group["kept"]["destination"]

        for item in group["redundant"]:

            path = item["destination"]

            union(kept, path)
            removed.add(path)

            exclusions.append({
                "removed": path,
                "kept": kept,
                "reason": "sha256_duplicate"
            })

    # Doublons perceptuels confirmes visuellement.
    for pair in audit["similar_pairs"]:

        a = pair["image_a"]
        b = pair["image_b"]

        # Paire 4 : conserver l'image sans annotation.
        if Path(b["source"]).name == "31_c41298e2.png":
            a, b = b, a

        kept = a["destination"]
        discarded = b["destination"]

        union(kept, discarded)
        removed.add(discarded)

        exclusions.append({
            "removed": discarded,
            "kept": kept,
            "reason": "confirmed_perceptual_duplicate",
            "distance": pair["distance"]
        })

    # Constitution des groupes definitifs.
    groups = defaultdict(list)

    for path, item in images.items():

        if path in removed:
            continue

        groups[find(path)].append(item)

    groups = list(groups.values())

    print("Images initiales :", len(images))
    print("Images exclues :", len(removed))
    print("Images conservees :", len(images) - len(removed))
    print("Groupes :", len(groups))

    totals = Counter(
        item["original_class"]
        for group in groups
        for item in group
    )

    group_counts = [
        Counter(
            item["original_class"]
            for item in group
        )
        for group in groups
    ]

    print("\n===== GROUPES =====")

    for i, group in enumerate(groups):
        print(
            f"Groupe {i:02d} :",
            len(group),
            "images |",
            dict(group_counts[i])
        )

    # Recherche reproductible d'une repartition
    # respectant au mieux les proportions souhaitees.
    rng = random.Random(SEED)

    splits = list(RATIOS)

    best_assignment = None
    best_score = float("inf")

    for _ in range(20000):

        assignment = rng.choices(
            splits,
            weights=list(RATIOS.values()),
            k=len(groups)
        )

        counts = {
            split: Counter()
            for split in splits
        }

        for i, split in enumerate(assignment):
            counts[split].update(group_counts[i])

        # Chaque ensemble doit contenir les deux
        # classes binaires ORO.
        valid = all(
            counts[s]["positive"] > 0
            and (
                counts[s]["negative"]
                + counts[s]["critical_negative"]
            ) > 0
            for s in splits
        )

        if not valid:
            continue

        score = 0.0

        for split in splits:

            for cls in ORIGINAL_CLASSES:

                target = totals[cls] * RATIOS[split]
                actual = counts[split][cls]

                score += (
                    (actual - target)
                    / max(target, 1)
                ) ** 2

        if score < best_score:
            best_score = score
            best_assignment = assignment[:]

    if best_assignment is None:
        raise RuntimeError(
            "Impossible de trouver une repartition "
            "valide avec ces groupes."
        )

    # Ne jamais ecraser un dataset existant.
    if OUTPUT.exists():
        raise FileExistsError(
            f"{OUTPUT} existe deja."
        )

    manifest = {
        "seed": SEED,
        "ratios": RATIOS,
        "total_initial": len(images),
        "excluded": len(removed),
        "exclusions": exclusions,
        "group_count": len(groups),
        "splits": {},
        "images": [],
    }

    for split in splits:

        manifest["splits"][split] = {
            cls: 0 for cls in CLASSES
        }

        for cls in CLASSES:
            (OUTPUT / split / cls).mkdir(
                parents=True,
                exist_ok=True
            )

    for i, group in enumerate(groups):

        split = best_assignment[i]
        group_id = f"group_{i:03d}"

        for item in group:

            src = Path(item["destination"])
            cls = item["target_class"]

            dst = OUTPUT / split / cls / src.name

            if dst.exists():
                raise FileExistsError(dst)

            shutil.copy2(src, dst)

            manifest["splits"][split][cls] += 1

            manifest["images"].append({
                **item,
                "processed_path": str(dst),
                "split": split,
                "group_id": group_id,
                "group_key": group_key(item)
            })

    # Verification de l'absence de fuite
    # entre les groupes construits.
    group_splits = defaultdict(set)
    hash_splits = defaultdict(set)

    for item in manifest["images"]:

        group_splits[item["group_id"]].add(
            item["split"]
        )

        hash_splits[item["sha256"]].add(
            item["split"]
        )

    assert all(
        len(s) == 1
        for s in group_splits.values()
    )

    assert all(
        len(s) == 1
        for s in hash_splits.values()
    )

    assert len(manifest["images"]) == (
        len(images) - len(removed)
    )

    manifest["kept"] = dict(Counter(
        item["target_class"]
        for item in manifest["images"]
    ))

    manifest["checks"] = {
        "group_leakage": 0,
        "exact_duplicate_leakage": 0
    }

    (OUTPUT / "manifest.json").write_text(
        json.dumps(
            manifest,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\n===== REPARTITION FINALE =====")

    for split, counts in manifest["splits"].items():

        total = sum(counts.values())

        print(
            split,
            counts,
            "| Total :", total
        )

    print("\nImages conservees :", manifest["kept"])
    print("Fuites entre groupes : 0")
    print("Fuites SHA-256 : 0")
    print("Dataset :", OUTPUT)


if __name__ == "__main__":
    main()
