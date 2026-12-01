"""Test de bout en bout du module ML : préparation -> entraînement -> chargement -> évaluation.
Nécessite PyTorch (pip install -r requirements-ml.txt) ; ignoré sinon. Sans poids ImageNet (hors-ligne)."""
import random
from pathlib import Path

import pytest
from PIL import Image

pytest.importorskip("torch")
pytest.importorskip("torchvision")

from app.ml.dataset import prepare
from app.ml.evaluate import evaluate
from app.ml.predictor import MobileNetPredictor
from app.ml.train import parse_args, train


def synthetic_raw(tmp_path, n=24):
    """'dechets' = images chaudes et très texturées ; 'propre' = images froides et lisses (classes séparables)."""
    raw, seed = tmp_path / "raw", 0
    for cls in ("dechets", "propre"):
        (raw / cls).mkdir(parents=True)
        for i in range(n):
            seed += 1
            r = random.Random(seed)
            if cls == "dechets":
                img = Image.new("RGB", (96, 96))
                img.putdata([(r.randint(150, 255), r.randint(0, 120), r.randint(0, 80)) for _ in range(96 * 96)])
            else:
                base = (r.randint(0, 60), r.randint(60, 120), r.randint(150, 255))
                img = Image.new("RGB", (96, 96))
                img.putdata([(base[0] + r.randint(0, 12), base[1] + r.randint(0, 12), base[2] - r.randint(0, 12))
                             for _ in range(96 * 96)])
            img.save(raw / cls / f"{i}.jpg", quality=95)
    return raw


def _run(tmp_path, extra, n=24):
    out = tmp_path / "processed"
    prepare(synthetic_raw(tmp_path, n), out, seed=1)
    ckpt_path = tmp_path / "model.pt"
    args = parse_args(["--data", str(out), "--output", str(ckpt_path), "--batch-size", "8", "--img-size", "64",
                       "--workers", "0", "--no-pretrained", *extra])
    return out, ckpt_path, train(args)


def test_train_save_load_evaluate_roundtrip(tmp_path):
    """Intégrité de la chaîne complète (la précision réelle se mesure sur de vraies photos, pas ici)."""
    out, ckpt_path, ckpt = _run(tmp_path, ["--epochs-head", "1", "--epochs-ft", "1"])
    assert ckpt_path.exists() and ckpt_path.with_suffix(".train_log.json").exists()
    assert ckpt["classes"] == ["dechets", "propre"] and ckpt["waste_class"] == "dechets"
    assert ckpt["version"].startswith("mobilenetv2-") and 0.0 <= ckpt["threshold"] <= 1.0

    predictor = MobileNetPredictor(str(ckpt_path))
    assert predictor.version == ckpt["version"] and predictor.threshold == ckpt["threshold"]
    img = Image.open(next((out / "test" / "dechets").glob("*.jpg"))).convert("RGB")
    s1, s2 = predictor.predict_score(img), predictor.predict_score(img)
    assert 0.0 <= s1 <= 1.0 and s1 == s2                                   # déterministe en inférence

    report = evaluate(predictor, out, tune_on_val=True)
    m = report["metrics"]
    n_test = len(list((out / "test").rglob("*.jpg")))       # le dédoublonnage peut retirer des images quasi identiques
    assert report["test_images"] == n_test and m["tp"] + m["fp"] + m["tn"] + m["fn"] == n_test
    assert "threshold_tuned_on_val" in report and report["model"]["version"] == ckpt["version"]


def test_optimizer_reduces_training_loss(tmp_path):
    """Le gradient circule et l'optimiseur apprend : la perte d'entraînement baisse nettement."""
    _, ckpt_path, _ = _run(tmp_path, ["--epochs-head", "1", "--epochs-ft", "8", "--unfreeze-blocks", "19",
                                      "--lr-ft", "0.003", "--patience", "10"])
    import json
    hist = json.loads(ckpt_path.with_suffix(".train_log.json").read_text())["history"]
    losses = [h["train_loss"] for h in hist]
    assert min(losses[1:]) < losses[0] - 0.2


def test_threshold_override(tmp_path):
    _, ckpt, _ = _run(tmp_path, ["--epochs-head", "1", "--epochs-ft", "0"], n=12)
    assert MobileNetPredictor(str(ckpt), threshold_override=0.9).threshold == 0.9
