"""Metrics, confusion matrices, constraint checks and latency measurement."""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

from .config import CONSTRAINTS, HIGH_CLASS, RISK_LEVELS


def compute_metrics(y_true, y_pred):
    """Accuracy, macro scores, per-class precision/recall/F1 and the confusion matrix."""
    labels = list(range(len(RISK_LEVELS)))
    p, r, f, sup = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "high_recall": float(r[HIGH_CLASS]),
        "high_precision": float(p[HIGH_CLASS]),
        "high_f1": float(f[HIGH_CLASS]),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
    for i, name in enumerate(RISK_LEVELS):
        out[f"precision_{name}"], out[f"recall_{name}"], out[f"f1_{name}"] = float(p[i]), float(r[i]), float(f[i])
    return out


def check_constraints(accuracy, high_recall, latency_s):
    """Returns pass/fail for the three client constraints."""
    return {
        "recall_ok": bool(high_recall >= CONSTRAINTS["high_recall"]),
        "accuracy_ok": bool(accuracy >= CONSTRAINTS["accuracy"]),
        "latency_ok": bool(latency_s <= CONSTRAINTS["latency_s"]),
    }


def measure_latency(predict_one, rows, n=150):
    """Time a single-patient prediction (seconds). `predict_one` takes a 1-row DataFrame."""
    predict_one(rows.iloc[[0]])  # warm-up
    times = []
    for i in range(n):
        row = rows.iloc[[i % len(rows)]]
        t0 = time.perf_counter()
        predict_one(row)
        times.append(time.perf_counter() - t0)
    times = np.array(times)
    return {"mean_s": float(times.mean()), "p95_s": float(np.percentile(times, 95)), "max_s": float(times.max())}


def plot_confusion(cm, title, path):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3), RISK_LEVELS)
    ax.set_yticks(range(3), RISK_LEVELS)
    ax.set_xlabel("Predicted risk")
    ax.set_ylabel("Actual risk")
    ax.set_title(title, fontsize=10)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
