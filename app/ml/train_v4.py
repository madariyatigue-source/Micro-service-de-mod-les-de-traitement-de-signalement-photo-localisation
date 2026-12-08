
import copy
import json
import random
import time

from datetime import datetime
from pathlib import Path

import torch

from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from .train import build_model, _run_epoch
from .metrics import compute_metrics, roc_auc

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data/processed_oro_v4"

PARENT = ROOT / "models/waste_mobilenetv2_v3.pt"
OUTPUT = ROOT / "models/waste_mobilenetv2_v4.pt"

SEED = 42
SIZE = 224
BATCH = 8
THREADS = 2

EPOCHS_HEAD = 3
EPOCHS_FT = 15

LR_HEAD = 1e-4
LR_FT = 5e-5

PATIENCE = 4
UNFREEZE_BLOCKS = 4


def metrics(y, scores, threshold):

    m = compute_metrics(
        y, scores, threshold
    ).as_dict()

    tn, fp = m["tn"], m["fp"]

    m["specificity"] = (
        tn / (tn + fp) if tn + fp else 0.0
    )

    m["balanced_accuracy"] = (
        m["recall"] + m["specificity"]
    ) / 2

    return m


def select_threshold(domains):

    best = None

    thresholds = [
        i / 100 for i in range(1, 100)
    ]

    for threshold in thresholds:

        results = {}

        for name, (y, scores) in domains.items():

            results[name] = metrics(
                y, scores, threshold
            )

        objective = sum(
            m["balanced_accuracy"]
            for m in results.values()
        ) / len(results)

        mean_f1 = sum(
            m["f1"]
            for m in results.values()
        ) / len(results)

        candidate = {
            "threshold": threshold,
            "objective": objective,
            "mean_f1": mean_f1,
            "domains": results
        }

        if best is None or (
            objective, mean_f1
        ) > (
            best["objective"], best["mean_f1"]
        ):

            best = candidate

    return best


def main():

    started = time.perf_counter()

    random.seed(SEED)
    torch.manual_seed(SEED)

    torch.set_num_threads(THREADS)

    if OUTPUT.exists():

        raise FileExistsError(
            f"Modele deja present : {OUTPUT}"
        )

    device = torch.device("cpu")

    parent = torch.load(
        PARENT,
        map_location="cpu",
        weights_only=True
    )

    assert parent["img_size"] == SIZE

    mean = parent["mean"]
    std = parent["std"]

    norm = transforms.Normalize(mean, std)

    # Augmentations conservant toute la scene.

    train_tf = transforms.Compose([
        transforms.Resize((SIZE, SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.15
        ),
        transforms.ToTensor(),
        norm
    ])

    eval_tf = transforms.Compose([
        transforms.Resize((SIZE, SIZE)),
        transforms.ToTensor(),
        norm
    ])

    train_ds = datasets.ImageFolder(
        DATA / "train",
        train_tf
    )

    val_ds = datasets.ImageFolder(
        DATA / "val",
        eval_tf
    )

    assert train_ds.classes == parent["classes"]
    assert val_ds.classes == parent["classes"]

    assert len(train_ds) == 1485
    assert len(val_ds) == 259

    waste_idx = train_ds.classes.index(
        parent["waste_class"]
    )

    train_dl = DataLoader(
        train_ds,
        batch_size=BATCH,
        shuffle=True,
        num_workers=0
    )

    # Separation des domaines de validation.

    historical = []
    streetview = []

    for i, (path, _) in enumerate(
        val_ds.samples
    ):

        if Path(path).name.startswith("sv_"):
            streetview.append(i)
        else:
            historical.append(i)

    assert len(historical) == 59
    assert len(streetview) == 200

    val_loaders = {
        "historical": DataLoader(
            Subset(val_ds, historical),
            batch_size=BATCH,
            shuffle=False,
            num_workers=0
        ),
        "streetview": DataLoader(
            Subset(val_ds, streetview),
            batch_size=BATCH,
            shuffle=False,
            num_workers=0
        )
    }

    counts = torch.bincount(
        torch.tensor(train_ds.targets),
        minlength=len(train_ds.classes)
    ).float()

    weights = counts.sum() / (
        len(counts) * counts.clamp(min=1)
    )

    criterion = nn.CrossEntropyLoss(
        weight=weights.to(device)
    )

    # Initialisation depuis V3.

    model = build_model(
        num_classes=len(train_ds.classes),
        pretrained=False
    ).to(device)

    model.load_state_dict(
        parent["state_dict"]
    )

    print("\n=== CONFIGURATION V4 ===")
    print("Modele parent :", parent["version"])
    print("Train :", len(train_ds))
    print("Validation historique :", len(historical))
    print("Validation StreetView :", len(streetview))
    print("Classes :", train_ds.classes)
    print("Poids classes :", weights.tolist())
    print("Device :", device)
    print("Threads :", THREADS)

    history = []

    def evaluate():

        domains = {}
        losses = {}

        for name, loader in val_loaders.items():

            loss, y, scores = _run_epoch(
                model,
                loader,
                device,
                criterion,
                waste_idx
            )

            losses[name] = loss
            domains[name] = (y, scores)

        return domains, losses

    # Evaluation initiale de V3 sur les validations.

    domains, _ = evaluate()

    baseline = select_threshold(domains)

    print("\n=== REFERENCE INITIALE V3 ===")
    print(json.dumps(baseline, indent=2))

    best = {
        "objective": -1.0,
        "mean_f1": -1.0,
        "state": None,
        "epoch": 0,
        "selection": None
    }

    def fit(phase, epochs, lr):

        params = [
            p for p in model.parameters()
            if p.requires_grad
        ]

        optimizer = torch.optim.Adam(
            params, lr=lr
        )

        stale = 0

        for epoch in range(1, epochs + 1):

            epoch_start = time.perf_counter()

            # frozen_backbone=True garde les
            # statistiques BatchNorm fixes.
            # Les blocs degeles restent entrainables.

            train_loss, _, _ = _run_epoch(
                model,
                train_dl,
                device,
                criterion,
                waste_idx,
                optimizer,
                frozen_backbone=True
            )

            domains, val_losses = evaluate()

            result = select_threshold(domains)

            record = {
                "phase": phase,
                "epoch": epoch,
                "train_loss": train_loss,
                "val_losses": val_losses,
                **result,
                "duration_seconds": round(
                    time.perf_counter() - epoch_start,
                    2
                )
            }

            history.append(record)

            h = result["domains"]["historical"]
            s = result["domains"]["streetview"]

            print(
                f"[{phase}] "
                f"epoch {epoch}/{epochs} | "
                f"loss={train_loss:.4f} | "
                f"F1 hist={h['f1']:.4f} | "
                f"F1 SV={s['f1']:.4f} | "
                f"BA hist={h['balanced_accuracy']:.4f} | "
                f"BA SV={s['balanced_accuracy']:.4f} | "
                f"objective={result['objective']:.4f} | "
                f"seuil={result['threshold']:.2f}",
                flush=True
            )

            improved = (
                result["objective"],
                result["mean_f1"]
            ) > (
                best["objective"],
                best["mean_f1"]
            )

            if improved:

                best.update({
                    "objective": result["objective"],
                    "mean_f1": result["mean_f1"],
                    "state": copy.deepcopy(
                        model.state_dict()
                    ),
                    "epoch": len(history),
                    "selection": result
                })

                stale = 0

            else:

                stale += 1

                if stale >= PATIENCE:

                    print("Arret anticipe.")
                    break

    # Phase A : tete de classification.

    for p in model.features.parameters():
        p.requires_grad = False

    print("\n=== PHASE A : TETE ===")

    fit(
        "A-tete",
        EPOCHS_HEAD,
        LR_HEAD
    )

    # Reprise du meilleur etat de la phase A.

    model.load_state_dict(best["state"])

    # Phase B : derniers blocs.

    for block in list(
        model.features
    )[-UNFREEZE_BLOCKS:]:

        for p in block.parameters():
            p.requires_grad = True

    print("\n=== PHASE B : FINE-TUNING ===")

    fit(
        "B-finetuning",
        EPOCHS_FT,
        LR_FT
    )

    model.load_state_dict(best["state"])

    domains, _ = evaluate()

    selected = best["selection"]
    threshold = selected["threshold"]

    all_y = []
    all_scores = []

    final_domains = {}

    for name, (y, scores) in domains.items():

        all_y.extend(y)
        all_scores.extend(scores)

        final_domains[name] = metrics(
            y, scores, threshold
        )

        final_domains[name]["roc_auc"] = roc_auc(
            y, scores
        )

    combined = metrics(
        all_y, all_scores, threshold
    )

    version = (
        "mobilenetv2-v4-"
        + datetime.now().strftime("%Y%m%d-%H%M")
    )

    checkpoint = {
        "state_dict": {
            k: v.cpu()
            for k, v in model.state_dict().items()
        },
        "classes": train_ds.classes,
        "waste_class": parent["waste_class"],
        "img_size": SIZE,
        "mean": mean,
        "std": std,
        "version": version,
        "parent_version": parent["version"],
        "trained_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "threshold": float(threshold),
        "val_metrics": combined,
        "val_domains": final_domains
    }

    torch.save(checkpoint, OUTPUT)

    report = {
        "version": version,
        "parent_version": parent["version"],
        "train_images": len(train_ds),
        "val_images": len(val_ds),
        "best_epoch": best["epoch"],
        "selection_objective":
            "mean_domain_balanced_accuracy",
        "baseline_v3_validation_retuned": baseline,
        "best_objective": best["objective"],
        "threshold": threshold,
        "val_metrics": combined,
        "val_domains": final_domains,
        "history": history,
        "duration_seconds": round(
            time.perf_counter() - started,
            2
        ),
        "device": str(device)
    }

    log = OUTPUT.with_suffix(".train_log.json")

    log.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\n=== RESULTATS V4 ===")
    print(json.dumps(final_domains, indent=2))

    print("\nMeilleure epoque :", best["epoch"])
    print("Seuil V4 :", threshold)
    print("Duree :", report["duration_seconds"])
    print("Modele :", OUTPUT)
    print("Rapport :", log)


if __name__ == "__main__":
    main()

