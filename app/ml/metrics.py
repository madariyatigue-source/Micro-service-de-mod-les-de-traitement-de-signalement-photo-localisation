"""Métriques de classification binaire (Python pur, sans numpy). Classe positive = déchets (1)."""
from dataclasses import asdict, dataclass


@dataclass
class Metrics:
    threshold: float
    tp: int
    fp: int
    tn: int
    fn: int
    accuracy: float
    precision: float
    recall: float
    f1: float

    def as_dict(self) -> dict:
        return asdict(self)


def _div(a: float, b: float) -> float:
    return a / b if b else 0.0


def compute_metrics(y_true: list[int], scores: list[float], threshold: float = 0.5) -> Metrics:
    if len(y_true) != len(scores):
        raise ValueError("y_true et scores doivent avoir la même longueur")
    tp = fp = tn = fn = 0
    for y, sc in zip(y_true, scores):
        pred = 1 if sc >= threshold else 0
        if pred and y:
            tp += 1
        elif pred and not y:
            fp += 1
        elif not pred and y:
            fn += 1
        else:
            tn += 1
    precision, recall = _div(tp, tp + fp), _div(tp, tp + fn)
    return Metrics(threshold=threshold, tp=tp, fp=fp, tn=tn, fn=fn,
                   accuracy=_div(tp + tn, len(y_true)), precision=precision, recall=recall,
                   f1=_div(2 * precision * recall, precision + recall))


def roc_auc(y_true: list[int], scores: list[float]) -> float | None:
    """AUC par la statistique de Mann-Whitney (gère les égalités). None si une seule classe."""
    pos = [s for y, s in zip(y_true, scores) if y]
    neg = [s for y, s in zip(y_true, scores) if not y]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            wins += 1.0 if p > n else 0.5 if p == n else 0.0
    return wins / (len(pos) * len(neg))


def best_threshold(y_true: list[int], scores: list[float], min_recall: float | None = None) -> Metrics:
    """Seuil maximisant le F1 (si min_recall est fixé : seulement les seuils qui le respectent)."""
    candidates = sorted(set(scores))
    cuts = [0.5] + [(a + b) / 2 for a, b in zip(candidates, candidates[1:])]
    best: Metrics | None = None
    for t in cuts:
        m = compute_metrics(y_true, scores, t)
        if min_recall is not None and m.recall < min_recall:
            continue
        if best is None or (m.f1, m.recall) > (best.f1, best.recall):
            best = m
    return best or compute_metrics(y_true, scores, 0.5)
