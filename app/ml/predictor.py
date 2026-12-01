"""Prédicteurs d'image (Phase 2). Interface commune : predict(image) -> Prediction.

Backends : mock (accepte tout, développement), mobilenet (modèle entraîné par train.py),
clip (référence zero-shot, sert de point de comparaison).
"""
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from ..config import Settings, get_settings


@dataclass
class Prediction:
    score: float          # probabilité qu'il y ait des déchets visibles
    is_waste: bool
    threshold: float
    model_version: str


class BasePredictor:
    version = "base"
    threshold = 0.5

    def predict_score(self, image: Image.Image) -> float:
        raise NotImplementedError

    def predict(self, image: Image.Image) -> Prediction:
        score = float(self.predict_score(image))
        return Prediction(score=score, is_waste=score >= self.threshold, threshold=self.threshold,
                          model_version=self.version)

    def info(self) -> dict:
        return {"backend": type(self).__name__, "version": self.version, "threshold": self.threshold}


class MockPredictor(BasePredictor):
    """Développement uniquement : tout est accepté. Ne détecte rien."""
    version = "mock-0"

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold

    def predict_score(self, image):
        return 1.0


class MobileNetPredictor(BasePredictor):
    """Charge le checkpoint produit par `python -m app.ml.train`."""

    def __init__(self, path: str, threshold_override: float | None = None):
        import torch  # import tardif : l'API reste utilisable sans PyTorch en mode mock
        from torchvision import transforms
        from .train import build_model

        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Modèle introuvable : {path}. Lancez d'abord l'entraînement (voir README).")
        ckpt = torch.load(p, map_location="cpu", weights_only=True)
        self.torch = torch
        self.model = build_model(num_classes=len(ckpt["classes"]), pretrained=False)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.waste_index = ckpt["classes"].index(ckpt["waste_class"])
        self.version = ckpt["version"]
        self.threshold = threshold_override if threshold_override is not None else float(ckpt.get("threshold", 0.5))
        self.meta = {k: ckpt.get(k) for k in ("trained_at", "val_metrics", "classes")}
        size = ckpt["img_size"]
        self.tf = transforms.Compose([
            transforms.Resize((size, size)), transforms.ToTensor(),
            transforms.Normalize(ckpt["mean"], ckpt["std"])])

    def predict_score(self, image):
        with self.torch.no_grad():
            logits = self.model(self.tf(image.convert("RGB")).unsqueeze(0))
            return float(self.torch.softmax(logits, dim=1)[0, self.waste_index])

    def info(self):
        return {**super().info(), **self.meta}


class ClipPredictor(BasePredictor):
    """Référence zero-shot (aucun entraînement). Utile pour comparer avec le modèle entraîné."""
    version = "clip-vit-b32-zeroshot"
    POSITIVE = ["a photo of a pile of garbage on the street", "a photo of litter and waste on the ground",
                "a photo of an overflowing trash bin", "a photo of illegal dumping of rubbish",
                "a photo of polluted water with plastic waste"]
    NEGATIVE = ["a photo of a clean street", "a photo of a person", "a selfie",
                "a photo of the inside of a house", "a photo of a car", "a photo of a building",
                "a photo of a landscape with nothing on the ground"]

    def __init__(self, threshold: float = 0.55):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self.torch = torch
        self.model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval()
        self.proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        self.threshold = threshold

    def predict_score(self, image):
        inputs = self.proc(text=self.POSITIVE + self.NEGATIVE, images=image.convert("RGB"),
                           return_tensors="pt", padding=True)
        with self.torch.no_grad():
            probs = self.model(**inputs).logits_per_image.softmax(dim=1)[0]
        return float(probs[: len(self.POSITIVE)].sum())


class FusionPredictor(BasePredictor):
    """Fusion (moyenne pondérée des probabilités) de plusieurs prédicteurs, p. ex. MobileNet entraîné + CLIP.

    Les poids et le seuil doivent être choisis sur le jeu de VALIDATION (voir evaluate.py), jamais sur le test.
    """

    def __init__(self, predictors: list[BasePredictor], weights: list[float] | None = None, threshold: float = 0.5):
        if not predictors:
            raise ValueError("au moins un prédicteur est nécessaire")
        weights = weights or [1.0] * len(predictors)
        if len(weights) != len(predictors) or any(w < 0 for w in weights) or sum(weights) <= 0:
            raise ValueError("poids invalides (un par prédicteur, positifs, somme > 0)")
        total = sum(weights)
        self.predictors, self.weights, self.threshold = list(predictors), [w / total for w in weights], threshold
        self.version = "fusion[" + "+".join(p.version for p in predictors) + "]"

    def predict_score(self, image):
        return sum(w * p.predict_score(image) for w, p in zip(self.weights, self.predictors))

    def info(self):
        return {**super().info(), "poids": self.weights, "composants": [p.info() for p in self.predictors]}


def parse_weights(text: str, n: int) -> list[float]:
    try:
        w = [float(x) for x in text.split(",")]
    except ValueError as exc:
        raise ValueError(f"FUSION_WEIGHTS invalide : {text!r}") from exc
    if len(w) != n:
        raise ValueError(f"FUSION_WEIGHTS doit contenir {n} valeurs, reçu {len(w)}")
    return w


def build_predictor(settings: Settings | None = None) -> BasePredictor:
    s = settings or get_settings()
    if s.MODEL_BACKEND == "mobilenet":
        return MobileNetPredictor(s.MODEL_PATH, s.WASTE_THRESHOLD)
    if s.MODEL_BACKEND == "fusion":
        return FusionPredictor([MobileNetPredictor(s.MODEL_PATH), ClipPredictor()], parse_weights(s.FUSION_WEIGHTS, 2),
                               s.WASTE_THRESHOLD if s.WASTE_THRESHOLD is not None else 0.5)
    if s.MODEL_BACKEND == "clip":
        return ClipPredictor(s.WASTE_THRESHOLD if s.WASTE_THRESHOLD is not None else 0.55)
    return MockPredictor(s.WASTE_THRESHOLD if s.WASTE_THRESHOLD is not None else 0.5)
