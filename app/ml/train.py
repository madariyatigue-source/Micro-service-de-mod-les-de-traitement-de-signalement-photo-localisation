"""Entraînement par transfert d'apprentissage (MobileNetV2 pré-entraîné sur ImageNet).

  python -m app.ml.train --data data/processed --output models/waste_mobilenetv2.pt

Deux phases : (A) seule la tête de classification est entraînée, (B) on dégèle les derniers blocs
du réseau avec un taux d'apprentissage plus faible (fine-tuning). Le meilleur modèle sur la
validation (F1 de la classe « déchets ») est conservé ; le seuil de décision est choisi sur la validation.
"""
import argparse
import copy
import json
import random
from datetime import datetime
from pathlib import Path

from .labels import WASTE
from .metrics import best_threshold, compute_metrics

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_model(num_classes: int = 2, pretrained: bool = True):
    from torch import nn
    from torchvision import models
    weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v2(weights=weights)
    model.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(model.last_channel, num_classes))
    return model


def _run_epoch(model, loader, device, criterion, waste_idx, optimizer=None, frozen_backbone=False):
    import torch
    train = optimizer is not None
    model.train(train)
    if train and frozen_backbone:
        model.features.eval()          # garde les statistiques BatchNorm du réseau pré-entraîné
    total, y_true, scores = 0.0, [], []
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += loss.item() * x.size(0)
            probs = torch.softmax(logits, dim=1)[:, waste_idx]
            scores += probs.detach().cpu().tolist()
            y_true += (y == waste_idx).int().cpu().tolist()
    return total / max(1, len(y_true)), y_true, scores


def train(args) -> dict:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    size, root = args.img_size, Path(args.data)

    norm = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.6, 1.0)), transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10), transforms.ColorJitter(0.3, 0.3, 0.3, 0.05),
        transforms.ToTensor(), norm])
    eval_tf = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(), norm])

    train_ds = datasets.ImageFolder(root / "train", train_tf)
    val_ds = datasets.ImageFolder(root / "val", eval_tf)
    if train_ds.classes != val_ds.classes or WASTE not in train_ds.classes:
        raise ValueError(f"Classes incohérentes ou '{WASTE}' absente : {train_ds.classes} / {val_ds.classes}")
    waste_idx = train_ds.classes.index(WASTE)
    train_dl = DataLoader(train_ds, args.batch_size, shuffle=True, num_workers=args.workers)
    val_dl = DataLoader(val_ds, args.batch_size, shuffle=False, num_workers=args.workers)

    counts = torch.bincount(torch.tensor(train_ds.targets), minlength=len(train_ds.classes)).float()
    weights = (counts.sum() / (len(counts) * counts.clamp(min=1))).to(device)   # classes déséquilibrées
    criterion = nn.CrossEntropyLoss(weight=weights)

    model = build_model(len(train_ds.classes), pretrained=not args.no_pretrained).to(device)
    best = {"f1": -1.0, "state": None, "epoch": -1}
    history = []

    def fit(phase, epochs, lr, frozen):
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.Adam(params, lr=lr)
        stale = 0
        for ep in range(1, epochs + 1):
            tr_loss, ty, ts = _run_epoch(model, train_dl, device, criterion, waste_idx, opt, frozen)
            va_loss, vy, vs = _run_epoch(model, val_dl, device, criterion, waste_idx)
            m = compute_metrics(vy, vs, 0.5)
            history.append({"phase": phase, "epoch": ep, "train_loss": round(tr_loss, 4), "val_loss": round(va_loss, 4),
                            "val_f1": round(m.f1, 4), "val_recall": round(m.recall, 4), "val_precision": round(m.precision, 4)})
            print(f"[{phase}] epoch {ep}/{epochs}  train_loss={tr_loss:.4f}  val_loss={va_loss:.4f}  val_f1={m.f1:.3f}")
            if m.f1 > best["f1"]:
                best.update(f1=m.f1, state=copy.deepcopy(model.state_dict()), epoch=len(history))
                stale = 0
            else:
                stale += 1
                if stale >= args.patience:
                    print(f"[{phase}] arrêt anticipé (pas d'amélioration depuis {args.patience} époques)")
                    break

    # Phase A : tête seule
    for p in model.features.parameters():
        p.requires_grad = False
    fit("A-tete", args.epochs_head, args.lr_head, frozen=True)
    # Phase B : fine-tuning des derniers blocs
    if args.epochs_ft > 0:
        for block in list(model.features)[-args.unfreeze_blocks:]:
            for p in block.parameters():
                p.requires_grad = True
        fit("B-finetuning", args.epochs_ft, args.lr_ft, frozen=False)

    model.load_state_dict(best["state"])
    _, vy, vs = _run_epoch(model, val_dl, device, criterion, waste_idx)
    tuned = best_threshold(vy, vs)                 # seuil choisi sur la VALIDATION (jamais sur le test)
    version = "mobilenetv2-" + datetime.now().strftime("%Y%m%d-%H%M")
    ckpt = {"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "classes": train_ds.classes,
            "waste_class": WASTE, "img_size": size, "mean": IMAGENET_MEAN, "std": IMAGENET_STD,
            "version": version, "trained_at": datetime.now().isoformat(timespec="seconds"),
            "threshold": float(tuned.threshold), "val_metrics": tuned.as_dict(),
            "args": {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v)) for k, v in vars(args).items()}}
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, out)
    log_path = out.with_suffix(".train_log.json")
    log_path.write_text(json.dumps({"version": version, "best_epoch": best["epoch"], "history": history,
                                    "val_metrics": tuned.as_dict(), "train_images": len(train_ds),
                                    "val_images": len(val_ds), "device": str(device)}, indent=2))
    print(f"\nModèle enregistré : {out}  (version {version}, seuil {tuned.threshold:.3f}, val F1 {tuned.f1:.3f})")
    return ckpt


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--output", default="models/waste_mobilenetv2.pt")
    ap.add_argument("--epochs-head", type=int, default=5)
    ap.add_argument("--epochs-ft", type=int, default=10)
    ap.add_argument("--unfreeze-blocks", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-ft", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-pretrained", action="store_true", help="n'utilise pas les poids ImageNet (tests hors-ligne)")
    return ap.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
