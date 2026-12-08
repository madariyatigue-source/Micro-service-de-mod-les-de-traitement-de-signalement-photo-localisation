
import csv
import random
import json
from pathlib import Path
from collections import defaultdict, Counter

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "data/streetview_audit"

with open(AUDIT / "manifest.csv", encoding="utf-8") as f:
    rows = [
        r for r in csv.DictReader(f)
        if r["label"] in ("waste", "clean")
    ]

groups = defaultdict(list)

for row in rows:
    groups[row["group"]].append(row)

group_names = sorted(groups)
totals = Counter(r["label"] for r in rows)

rng = random.Random(42)

best_score = float("inf")
best_groups = None

# Recherche d'une partition proche de 20 %
# pour chaque classe, sans separer les groupes.

for _ in range(10000):

    selected = set(
        rng.sample(group_names, 8)
    )

    counts = Counter(
        r["label"]
        for g in selected
        for r in groups[g]
    )

    score = sum(
        abs(counts[label] / totals[label] - 0.20)
        for label in ("waste", "clean")
    )

    if score < best_score:
        best_score = score
        best_groups = selected

test = [
    r for r in rows
    if r["group"] in best_groups
]

development = [
    r for r in rows
    if r["group"] not in best_groups
]

assert not (
    {r["group"] for r in test}
    & {r["group"] for r in development}
)

for name, samples in [
    ("test", test),
    ("development", development)
]:

    path = AUDIT / f"{name}.csv"

    with open(
        path, "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(samples)

    counts = Counter(r["label"] for r in samples)

    print(f"\n=== {name.upper()} ===")
    print("Images :", len(samples))
    print("Waste :", counts["waste"])
    print("Clean :", counts["clean"])
    print(
        "Groupes :",
        len({r["group"] for r in samples})
    )
    print("Manifeste :", path)

report = {
    "seed": 42,
    "test_groups": sorted(best_groups),
    "development_groups": sorted(
        set(group_names) - best_groups
    ),
    "test_distribution": dict(
        Counter(r["label"] for r in test)
    ),
    "development_distribution": dict(
        Counter(r["label"] for r in development)
    )
}

with open(
    AUDIT / "split_report.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(report, f, indent=4)

print("\nGroupes de test :", sorted(best_groups))
print("Aucune intersection entre les groupes.")
