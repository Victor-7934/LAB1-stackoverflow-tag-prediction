"""Chargement des modèles exportés et prédiction des tags.

Un seul point d'entrée pour l'API (et plus tard l'interface Streamlit) : `load_predictors`,
qui renvoie un `TagPredictor` par modèle exporté trouvé dans le dossier des modèles.
Tous exposent la même méthode `predict(titles, top_k)`, quel que soit le modèle derrière.
"""
from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Le pipeline TF-IDF picklé référence `text_utils.tokenize` : le module doit être importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from text_utils import decide  # noqa: E402

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class TagScore:
    tag: str
    score: float


@dataclass(frozen=True)
class Prediction:
    title: str
    tags: list[str]        # tags retenus : score >= seuil, et toujours au moins le plus probable
    top: list[TagScore]    # les top_k tags les plus probables, avec leur score


class TagPredictor:
    """Modèle exporté prêt à prédire. Les sous-classes n'implémentent que `scores`."""

    description: str

    def __init__(self, tags: list[str], threshold: float):
        self.tags = list(tags)
        self.threshold = float(threshold)

    def scores(self, titles: list[str]) -> np.ndarray:
        """Probabilité de chaque tag, shape (len(titles), len(self.tags))."""
        raise NotImplementedError

    def predict(self, titles: list[str], top_k: int = 3, threshold: float | None = None) -> list[Prediction]:
        """`threshold` remplace le seuil du modèle (choisi sur la validation) pour cet appel seulement."""
        if not titles:
            return []
        s = self.scores(titles)
        chosen = decide(s, self.threshold if threshold is None else threshold)
        order = np.argsort(-s, axis=1)   # tags du plus au moins probable
        return [
            Prediction(
                title=title,
                tags=[self.tags[j] for j in order[i] if chosen[i, j]],
                top=[TagScore(self.tags[j], round(float(s[i, j]), 4)) for j in order[i, :top_k]],
            )
            for i, title in enumerate(titles)
        ]


class TfidfPredictor(TagPredictor):
    description = "TF-IDF (mots + caractères) + régression logistique One-vs-Rest"

    def __init__(self, path: Path):
        import joblib
        bundle = joblib.load(path)
        super().__init__(bundle["tags"], bundle["threshold"])
        self._model = bundle["model"]

    def scores(self, titles: list[str]) -> np.ndarray:
        return self._model.predict_proba(np.asarray(titles, dtype=object))


class DistilbertPredictor(TagPredictor):
    description = "DistilBERT (distilbert-base-uncased) fine-tuné, multi-label"

    def __init__(self, model_dir: Path, batch_size: int = 64):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        cfg = json.loads((model_dir / "inference_config.json").read_text(encoding="utf8"))
        super().__init__(cfg["tags"], cfg["threshold"])
        self._torch, self._max_len, self._batch_size = torch, cfg["max_len"], batch_size
        self._tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self._model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()

    def scores(self, titles: list[str]) -> np.ndarray:
        out = []
        with self._torch.inference_mode():
            for i in range(0, len(titles), self._batch_size):
                enc = self._tokenizer(titles[i:i + self._batch_size], padding=True, truncation=True,
                                      max_length=self._max_len, return_tensors="pt")
                out.append(self._torch.sigmoid(self._model(**enc).logits).numpy())
        return np.concatenate(out)


def load_predictors(models_dir: Path | str = "models") -> dict[str, TagPredictor]:
    """Charge tous les modèles exportés présents dans `models_dir` (au moins un est requis)."""
    models_dir = Path(models_dir)
    candidates = {
        "tfidf": (models_dir / "tfidf_logreg.joblib", TfidfPredictor),
        # Même modèle entraîné sur une partie des questions (train.py)
        "tfidf_75": (models_dir / "tfidf_75.joblib", TfidfPredictor),
        "tfidf_50": (models_dir / "tfidf_50.joblib", TfidfPredictor),
        "tfidf_25": (models_dir / "tfidf_25.joblib", TfidfPredictor),
        "distilbert": (models_dir / "distilbert_tags", DistilbertPredictor),
    }
    predictors = {}
    for name, (path, cls) in candidates.items():
        if path.exists():
            try:
                predictors[name] = cls(path)
                log.info("Modèle %s chargé depuis %s", name, path)
            except ImportError as e:
                log.error("Modèle %s non chargé, dépendance manquante (%s) : pip install -r requirements.txt", name, e)
        else:
            log.warning("Modèle %s absent (%s) : il ne sera pas proposé", name, path)
    if not predictors:
        raise FileNotFoundError(f"Aucun modèle exporté trouvé dans {models_dir.resolve()}")
    return predictors
