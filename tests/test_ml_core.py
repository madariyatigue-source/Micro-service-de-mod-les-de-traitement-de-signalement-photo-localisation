import json
import random
from pathlib import Path

import pytest
from PIL import Image

from app.ml.dataset import dhash, hamming, prepare, split_counts, stats
from app.ml.labels import CLASSES
from app.ml.metrics import best_threshold, compute_metrics, roc_auc
from app.ml.predictor import MockPredictor, build_predictor
from app.config import get_settings
from tests.conftest import FakePredictor


# ---------- métriques ----------
def test_compute_metrics_known_values():
    y = [1, 1, 1, 0, 0, 0]
    s = [0.9, 0.8, 0.4, 0.6, 0.2, 0.1]
    m = compute_metrics(y, s, 0.5)
    assert (m.tp, m.fp, m.tn, m.fn) == (2, 1, 2, 1)
    assert m.precision == pytest.approx(2 / 3) and m.recall == pytest.approx(2 / 3)
    assert m.f1 == pytest.approx(2 / 3) and m.accuracy == pytest.approx(4 / 6)


def test_metrics_edge_cases():
    m = compute_metrics([0, 0], [0.1, 0.2], 0.5)       # aucun positif : pas de division par zéro
    assert m.precision == 0 and m.recall == 0 and m.f1 == 0
    with pytest.raises(ValueError):
        compute_metrics([1], [0.1, 0.2])


def test_roc_auc():
    assert roc_auc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) == 1.0
    assert roc_auc([1, 1, 0, 0], [0.1, 0.2, 0.8, 0.9]) == 0.0
    assert roc_auc([1, 0], [0.5, 0.5]) == 0.5           # égalités
    assert roc_auc([1, 1], [0.5, 0.6]) is None          # une seule classe


def test_best_threshold_and_min_recall():
    y = [1, 1, 1, 0, 0, 0]
    s = [0.9, 0.7, 0.3, 0.4, 0.2, 0.1]
    m = best_threshold(y, s)
    assert m.f1 >= compute_metrics(y, s, 0.5).f1
    strict = best_threshold(y, s, min_recall=1.0)       # ne rater aucun vrai signalement
    assert strict.recall == 1.0 and strict.threshold <= 0.3


# ---------- dataset ----------
def _img(path: Path, seed: int, size=(120, 100)):
    rnd = random.Random(seed)
    img = Image.new("RGB", size)
    img.putdata([(rnd.randrange(256), rnd.randrange(256), rnd.randrange(256)) for _ in range(size[0] * size[1])])
    img.save(path, "JPEG")
    return img


def build_raw(tmp_path, n=20):
    raw = tmp_path / "raw"
    seed = 0
    for cls in CLASSES:
        (raw / cls).mkdir(parents=True)
        for i in range(n):
            seed += 1
            _img(raw / cls / f"{i}.jpg", seed)
    return raw


def test_dhash_robust_to_resize_and_distinguishes(tmp_path):
    a = _img(tmp_path / "a.jpg", 1, (200, 160))
    assert hamming(dhash(a), dhash(a.resize((100, 80)))) <= 4
    b = _img(tmp_path / "b.jpg", 2, (200, 160))
    assert hamming(dhash(a), dhash(b)) > 4


def test_split_counts():
    assert split_counts(100) == (70, 15, 15)
    assert sum(split_counts(10)) == 10 and min(split_counts(10)) >= 1
    assert split_counts(2) == (2, 0, 0)


def test_prepare_filters_dedupes_and_splits(tmp_path):
    raw = build_raw(tmp_path)
    (raw / "dechets" / "corrompue.jpg").write_bytes(b"pas une image")
    _img(raw / "dechets" / "minuscule.jpg", 99, (20, 20))
    Image.open(raw / "dechets" / "0.jpg").resize((96, 80)).save(raw / "dechets" / "doublon.jpg")
    out = tmp_path / "processed"
    rep = prepare(raw, out, seed=7)
    assert len(rep.corrupted) == 1 and len(rep.too_small) == 1 and len(rep.duplicates) == 1
    assert rep.kept == {"dechets": 20, "propre": 20}
    st = stats(out)
    for cls in CLASSES:
        assert sum(st[sp][cls] for sp in ("train", "val", "test")) == 20
        assert all(st[sp][cls] >= 1 for sp in ("train", "val", "test"))
    # aucune image n'est présente dans deux ensembles (pas de fuite de données)
    names = [p.name for p in out.rglob("*.jpg")]
    assert len(names) == len(set(names)) == 40
    assert json.loads((out / "manifest.json").read_text())["duplicates_removed"] == 1


def test_prepare_is_reproducible(tmp_path):
    raw = build_raw(tmp_path)
    prepare(raw, tmp_path / "p1", seed=3)
    prepare(raw, tmp_path / "p2", seed=3)
    assert stats(tmp_path / "p1") == stats(tmp_path / "p2")


def test_prepare_requires_both_class_folders(tmp_path):
    (tmp_path / "raw" / "dechets").mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        prepare(tmp_path / "raw", tmp_path / "out")


# ---------- prédicteurs ----------
def test_mock_and_fake_predictors():
    from PIL import Image as I
    img = I.new("RGB", (80, 80))
    assert MockPredictor().predict(img).is_waste
    p = FakePredictor(score=0.4, threshold=0.5).predict(img)
    assert not p.is_waste and p.model_version == "fake-1"
    assert FakePredictor(score=0.5, threshold=0.5).predict(img).is_waste     # seuil inclus


def test_build_predictor_mock_and_threshold(monkeypatch):
    assert isinstance(build_predictor(), MockPredictor)
    monkeypatch.setenv("WASTE_THRESHOLD", "0.8")
    get_settings.cache_clear()
    assert build_predictor().threshold == 0.8


def test_mobilenet_backend_missing_model_is_explicit(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    monkeypatch.setenv("MODEL_BACKEND", "mobilenet")
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "absent.pt"))
    get_settings.cache_clear()
    with pytest.raises(FileNotFoundError, match="Modèle introuvable"):
        build_predictor()


def test_prepare_fails_clearly_when_a_class_is_too_small(tmp_path):
    raw = tmp_path / "raw"
    for cls in CLASSES:
        (raw / cls).mkdir(parents=True)
    _img(raw / "dechets" / "a.jpg", 1)
    _img(raw / "propre" / "a.jpg", 2)
    with pytest.raises(ValueError, match="minimum 3"):
        prepare(raw, tmp_path / "out")
