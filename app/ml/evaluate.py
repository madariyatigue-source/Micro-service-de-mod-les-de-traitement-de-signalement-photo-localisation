"""Évaluation du modèle sur le jeu de TEST (jamais utilisé pendant l'entraînement).

  python -m app.ml.evaluate --backend mobilenet --model models/waste_mobilenetv2.pt
  python -m app.ml.evaluate --backend clip            # référence zero-shot pour comparer
  python -m app.ml.evaluate --backend fusion --weights 0.6,0.4   # MobileNet + CLIP
Options : --tune-on-val (recalcule le seuil sur la validation) --min-recall 0.9 --update-checkpoint
"""
import argparse
import json
from pathlib import Path

from PIL import Image

from .labels import CLEAN, WASTE
from .metrics import best_threshold, compute_metrics, roc_auc
from .predictor import (BasePredictor, ClipPredictor, FusionPredictor, MobileNetPredictor, MockPredictor,
                        parse_weights)
from .dataset import scan_class


def collect(predictor: BasePredictor, root: Path):
    """Scores du prédicteur sur root/{dechets,propre}/*. Retourne (y_true, scores, chemins)."""
    y, scores, paths = [], [], []
    for cls, label in ((WASTE, 1), (CLEAN, 0)):
        for p in scan_class(root / cls):
            with Image.open(p) as im:
                scores.append(predictor.predict_score(im.convert("RGB")))
            y.append(label)
            paths.append(str(p))
    return y, scores, paths


def evaluate(predictor: BasePredictor, data: Path, tune_on_val=False, min_recall=None) -> dict:
    threshold = predictor.threshold
    report = {"model": predictor.info()}
    if tune_on_val:
        vy, vs, _ = collect(predictor, data / "val")
        tuned = best_threshold(vy, vs, min_recall)
        threshold = tuned.threshold
        report["threshold_tuned_on_val"] = tuned.as_dict()
    ty, ts, paths = collect(predictor, data / "test")
    if not ty:
        raise ValueError(f"Aucune image dans {data / 'test'}")
    m = compute_metrics(ty, ts, threshold)
    errors = [{"file": p, "label": "dechets" if y else "propre", "score": round(s, 3)}
              for p, y, s in zip(paths, ty, ts) if (s >= threshold) != bool(y)]
    report.update({"test_images": len(ty), "threshold": threshold, "metrics": m.as_dict(),
                   "metrics_at_0.5": compute_metrics(ty, ts, 0.5).as_dict(), "roc_auc": roc_auc(ty, ts),
                   "errors": sorted(errors, key=lambda e: -abs(e["score"] - threshold))[:30]})
    return report


def print_report(r: dict):
    m = r["metrics"]
    print(f"\nModèle : {r['model']['backend']} {r['model']['version']}  |  images de test : {r['test_images']}")
    print(f"Seuil : {r['threshold']:.3f}   AUC : {r['roc_auc'] if r['roc_auc'] is None else round(r['roc_auc'], 3)}")
    print(f"Accuracy {m['accuracy']:.3f}   Précision {m['precision']:.3f}   Rappel {m['recall']:.3f}   F1 {m['f1']:.3f}")
    print("\nMatrice de confusion (lignes = réel, colonnes = prédit)")
    print(f"              prédit déchets   prédit propre")
    print(f"réel déchets  {m['tp']:>14}   {m['fn']:>13}   (faux négatifs : vrais signalements rejetés)")
    print(f"réel propre   {m['fp']:>14}   {m['tn']:>13}   (faux positifs : fausses photos acceptées)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--backend", choices=["mobilenet", "clip", "fusion", "mock"], default="mobilenet")
    ap.add_argument("--model", default="models/waste_mobilenetv2.pt")
    ap.add_argument("--weights", default="0.6,0.4", help="poids (mobilenet,clip) pour --backend fusion")
    ap.add_argument("--tune-on-val", action="store_true")
    ap.add_argument("--min-recall", type=float, default=None)
    ap.add_argument("--update-checkpoint", action="store_true", help="écrit le seuil choisi dans le checkpoint")
    ap.add_argument("--report", default="models/eval_report.json")
    a = ap.parse_args(argv)

    predictor = {"mobilenet": lambda: MobileNetPredictor(a.model), "clip": ClipPredictor,
                 "fusion": lambda: FusionPredictor([MobileNetPredictor(a.model), ClipPredictor()],
                                                   parse_weights(a.weights, 2)),
                 "mock": MockPredictor}[a.backend]()
    report = evaluate(predictor, Path(a.data), a.tune_on_val, a.min_recall)
    print_report(report)
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nRapport complet : {a.report}")
    if a.update_checkpoint:
        if a.backend != "mobilenet" or not a.tune_on_val:
            raise SystemExit("--update-checkpoint nécessite --backend mobilenet et --tune-on-val")
        import torch
        ck = torch.load(a.model, map_location="cpu", weights_only=True)
        ck["threshold"] = float(report["threshold"])
        torch.save(ck, a.model)
        print(f"Seuil {ck['threshold']:.3f} enregistré dans {a.model}")


if __name__ == "__main__":
    main()
