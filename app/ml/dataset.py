"""Préparation du dataset : vérification, dédoublonnage, séparation train/val/test.

Entrée  : data/raw/dechets/*.jpg   data/raw/propre/*.jpg   (vos photos étiquetées par dossier)
Sortie  : data/processed/{train,val,test}/{dechets,propre}/*.jpg  + manifest.json

  python -m app.ml.dataset prepare --raw data/raw --out data/processed
  python -m app.ml.dataset stats --root data/processed
"""
import argparse
import json
import random
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageOps

from .labels import CLASSES, IMAGE_EXTENSIONS

SPLITS = ("train", "val", "test")
MAX_SIDE = 512         # réduction des images pour limiter l'espace disque
MIN_SIDE = 64
MIN_IMAGES_PER_CLASS = 3   # en dessous, la séparation train/val/test est impossible
HASH_DISTANCE = 4      # 2 images à <= 4 bits d'écart (sur 64) sont considérées comme doublons


def dhash(img: Image.Image, size: int = 8) -> int:
    """Empreinte perceptuelle 64 bits (differences hash) : robuste au redimensionnement/compression."""
    g = img.convert("L").resize((size + 1, size), Image.LANCZOS)
    px = list(g.tobytes())   # mode "L" : 1 octet par pixel
    bits = 0
    for row in range(size):
        for col in range(size):
            bits = (bits << 1) | (px[row * (size + 1) + col] > px[row * (size + 1) + col + 1])
    return bits


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


@dataclass
class PrepareReport:
    kept: dict = field(default_factory=lambda: {c: 0 for c in CLASSES})
    corrupted: list = field(default_factory=list)
    too_small: list = field(default_factory=list)
    duplicates: list = field(default_factory=list)   # [(fichier_supprimé, doublon_de)]
    splits: dict = field(default_factory=dict)


def scan_class(folder: Path):
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)


def load_valid(path: Path):
    """(image RGB | None, motif d'écart | None)."""
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            img = ImageOps.exif_transpose(im).convert("RGB")
    except Exception:  # noqa: BLE001
        return None, "corrupted"
    if min(img.size) < MIN_SIDE:
        return None, "too_small"
    return img, None


def split_counts(n: int, ratios=(0.7, 0.15, 0.15)) -> tuple[int, int, int]:
    """Effectifs train/val/test. Garantit >=1 image en val et test dès que n >= 3."""
    if n < 3:
        return n, 0, 0
    n_val = max(1, round(n * ratios[1]))
    n_test = max(1, round(n * ratios[2]))
    return n - n_val - n_test, n_val, n_test


def prepare(raw: Path, out: Path, seed: int = 42, ratios=(0.7, 0.15, 0.15)) -> PrepareReport:
    rep = PrepareReport()
    rnd = random.Random(seed)
    seen: list[tuple[int, str]] = []                    # (empreinte, fichier) : dédoublonnage GLOBAL
    kept: dict[str, list[tuple[Image.Image, str]]] = {c: [] for c in CLASSES}

    for cls in CLASSES:
        folder = raw / cls
        if not folder.is_dir():
            raise FileNotFoundError(f"Dossier manquant : {folder}")
        for path in scan_class(folder):
            img, why = load_valid(path)
            if why == "corrupted":
                rep.corrupted.append(str(path))
                continue
            if why == "too_small":
                rep.too_small.append(str(path))
                continue
            h = dhash(img)
            dup = next((name for hh, name in seen if hamming(h, hh) <= HASH_DISTANCE), None)
            if dup:
                rep.duplicates.append((str(path), dup))
                continue
            seen.append((h, str(path)))
            kept[cls].append((img, path.name))

    for cls, items in kept.items():
        if len(items) < MIN_IMAGES_PER_CLASS:
            raise ValueError(
                f"Classe '{cls}' : seulement {len(items)} image(s) utilisable(s) (minimum {MIN_IMAGES_PER_CLASS}). "
                f"Écartées : {len(rep.corrupted)} corrompues, {len(rep.too_small)} trop petites, "
                f"{len(rep.duplicates)} doublons. Ajoutez des photos (idéalement des centaines par classe).")
    if out.exists():
        shutil.rmtree(out)
    for cls, items in kept.items():
        rnd.shuffle(items)                              # séparation stratifiée : par classe
        n_train, n_val, _ = split_counts(len(items), ratios)
        bounds = {"train": items[:n_train], "val": items[n_train:n_train + n_val], "test": items[n_train + n_val:]}
        for split, chunk in bounds.items():
            dest = out / split / cls
            dest.mkdir(parents=True, exist_ok=True)
            for i, (img, name) in enumerate(chunk):
                img = img.copy()
                img.thumbnail((MAX_SIDE, MAX_SIDE))
                img.save(dest / f"{cls}_{split}_{i:05d}.jpg", quality=90)
            rep.splits.setdefault(split, {})[cls] = len(chunk)
        rep.kept[cls] = len(items)

    manifest = {"seed": seed, "ratios": ratios, "kept": rep.kept, "splits": rep.splits,
                "corrupted": rep.corrupted, "too_small": rep.too_small,
                "duplicates_removed": len(rep.duplicates), "duplicates": rep.duplicates}
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    return rep


def stats(root: Path) -> dict:
    return {split: {cls: len(scan_class(root / split / cls)) if (root / split / cls).is_dir() else 0
                    for cls in CLASSES} for split in SPLITS}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--raw", default="data/raw")
    p.add_argument("--out", default="data/processed")
    p.add_argument("--seed", type=int, default=42)
    s = sub.add_parser("stats")
    s.add_argument("--root", default="data/processed")
    a = ap.parse_args()
    if a.cmd == "prepare":
        r = prepare(Path(a.raw), Path(a.out), a.seed)
        print(f"Images conservées : {r.kept}")
        print(f"Corrompues : {len(r.corrupted)} | trop petites : {len(r.too_small)} | doublons : {len(r.duplicates)}")
        print(json.dumps(r.splits, indent=2))
    else:
        print(json.dumps(stats(Path(a.root)), indent=2))


if __name__ == "__main__":
    main()
