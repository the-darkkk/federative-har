"""Shared helpers for the analytics scripts: C core access, evaluation, plot style."""

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from server import config, core_bridge  # noqa: E402

DATA_DIR = REPO_ROOT / "data" / "processed"
OUTPUT_DIR = REPO_ROOT / "analytics" / "output"
CLASS_NAMES = ["Downstairs", "Upstairs", "Walking", "Jogging", "Sitting", "Standing"]
IN_DIM, HID_DIM, OUT_DIM = config.IN_DIM, config.HID_DIM, config.OUT_DIM
DPI = 300


def lib():
    """The C99 core; core_bridge builds it with core/build.py if it's missing."""
    return core_bridge.get_core_lib()


def load_split(path):
    return core_bridge.load_feature_split(path, IN_DIM)


def predict_proba(weights, X):
    """Class probabilities for every row of X, computed by fh_predict."""
    c = lib()
    w = np.ascontiguousarray(weights, dtype=np.float32)
    out = np.empty((len(X), OUT_DIM), dtype=np.float32)
    probs = np.empty(OUT_DIM, dtype=np.float32)
    for i in range(len(X)):
        c.fh_predict(w, np.ascontiguousarray(X[i]), probs, IN_DIM, HID_DIM, OUT_DIM)
        out[i] = probs
    return out


def evaluate(weights, X, y):
    """Return (accuracy, mean cross-entropy, predictions)."""
    p = predict_proba(weights, X)
    pred = p.argmax(axis=1)
    loss = float(-np.mean(np.log(p[np.arange(len(y)), y] + 1e-12)))
    return float(np.mean(pred == y)), loss, pred


def confusion_matrix(y_true, y_pred, n=OUT_DIM):
    cm = np.zeros((n, n), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def per_class_prf(cm):
    tp = np.diag(cm).astype(np.float64)
    precision = np.divide(tp, cm.sum(axis=0), out=np.zeros_like(tp), where=cm.sum(axis=0) > 0)
    recall = np.divide(tp, cm.sum(axis=1), out=np.zeros_like(tp), where=cm.sum(axis=1) > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    return precision, recall, f1


def setup_style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "savefig.dpi": DPI,
            "savefig.bbox": "tight",
        }
    )


def plot_confusion(ax, cm, title):
    """Row-normalised confusion matrix with percentages in each cell."""
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.grid(False)
    ax.set_xticks(range(OUT_DIM), CLASS_NAMES, rotation=35, ha="right")
    ax.set_yticks(range(OUT_DIM), CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(OUT_DIM):
        for j in range(OUT_DIM):
            v = norm[i, j]
            if v >= 0.005:
                ax.text(j, i, f"{100 * v:.1f}%", ha="center", va="center", fontsize=8,
                        color="white" if v > 0.6 else "black")
    return im
