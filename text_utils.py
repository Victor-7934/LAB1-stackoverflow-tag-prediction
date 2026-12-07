"""Fonctions partagées entre les notebooks (tokenisation, métriques, style des graphiques)."""
import re

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

# --------------------------------------------------------------------------------------
# Tokenisation adaptée au vocabulaire technique : on garde "c#", "c++", ".net",
# "asp.net", "ruby-on-rails", "utf8_general_ci"... comme un seul token.
# --------------------------------------------------------------------------------------
_TOKEN_RE = re.compile(r"\.?[a-z0-9_#+]+(?:[.\-][a-z0-9_#+]+)*")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(str(text).lower())


# --------------------------------------------------------------------------------------
# Métriques multi-label
# --------------------------------------------------------------------------------------
def decide(scores: np.ndarray, threshold: float, force_top1: bool = True) -> np.ndarray:
    """Transforme des scores (probas) en décisions binaires.

    threshold  : seuil global appliqué à chaque tag.
    force_top1 : on prédit toujours au moins le tag le plus probable (un post SO a
                 toujours au moins un tag, et ici ~80% des posts ont un tag du top-K).
    """
    pred = (scores >= threshold).astype(int)
    if force_top1:
        pred[np.arange(len(scores)), scores.argmax(1)] = 1
    return pred


def precision_at_1(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Le tag jugé le plus probable fait-il partie des vrais tags ?
    Calculé sur les posts ayant au moins un tag du vocabulaire cible."""
    has = y_true.sum(1) > 0
    top = scores[has].argmax(1)
    return float(y_true[has][np.arange(has.sum()), top].mean())


def multilabel_report(y_true: np.ndarray, scores: np.ndarray, threshold: float,
                      force_top1: bool = True) -> dict:
    pred = decide(scores, threshold, force_top1)
    return {
        "precision@1": precision_at_1(y_true, scores),
        "micro_f1": f1_score(y_true, pred, average="micro", zero_division=0),
        "macro_f1": f1_score(y_true, pred, average="macro", zero_division=0),
        "samples_f1": f1_score(y_true, pred, average="samples", zero_division=0),
        "micro_precision": precision_score(y_true, pred, average="micro", zero_division=0),
        "micro_recall": recall_score(y_true, pred, average="micro", zero_division=0),
        "threshold": float(threshold),
    }


def best_threshold(y_true: np.ndarray, scores: np.ndarray, force_top1: bool = True,
                   grid=np.arange(0.05, 0.71, 0.01)) -> float:
    """Seuil global qui maximise le micro-F1 (à chercher sur validation / OOF, jamais sur le test)."""
    f1s = [f1_score(y_true, decide(scores, t, force_top1), average="micro", zero_division=0)
           for t in grid]
    return float(grid[int(np.argmax(f1s))])


# --------------------------------------------------------------------------------------
# Style des graphiques (palette validée, grille discrète)
# --------------------------------------------------------------------------------------
BLUE = "#2a78d6"
ORANGE = "#eb6834"
INK = "#0b0b0b"
INK_2 = "#52514e"
SURFACE = "#fcfcfb"
BLUE_RAMP = ["#f0efec", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def set_style():
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": "#d9d8d3", "axes.labelcolor": INK_2, "axes.titlecolor": INK,
        "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": "#e8e7e2", "grid.linewidth": 0.8,
        "xtick.color": INK_2, "ytick.color": INK_2, "font.size": 10,
        "axes.prop_cycle": plt.cycler(color=[BLUE, ORANGE]),
        "figure.dpi": 100,
    })
    return LinearSegmentedColormap.from_list("blue_seq", BLUE_RAMP)
