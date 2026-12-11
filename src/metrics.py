"""Shared evaluation utilities: one implementation for every model (LogReg, trees, MLP)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# Operating-point rule used for EVERY model (fixed before looking at test):
# maximise F1 on the validation set, i.e. the best harmonic balance between
# detection (recall) and alarm quality (precision). Ties -> higher threshold (fewer alarms).
THRESHOLD_RULE = "max F1 on validation"


def pr_auc(y, p) -> float:
    return float(average_precision_score(y, p))


def threshold_sweep(y, p, n_grid: int = 2000) -> pd.DataFrame:
    """Precision / recall / F1 / FPR for a grid of thresholds (score quantiles + fixed grid).
    Vectorised: counts are obtained with searchsorted on the sorted scores."""
    y = np.asarray(y).astype(bool)
    p = np.asarray(p, dtype=np.float64)
    pos = np.sort(p[y])
    neg = np.sort(p[~y])
    grid = np.unique(np.concatenate([
        np.quantile(p, np.linspace(0, 1, n_grid)),
        np.linspace(0, 1, 1001),
    ]))
    # predicted positive  <=>  p >= t
    tp = len(pos) - np.searchsorted(pos, grid, side="left")
    fp = len(neg) - np.searchsorted(neg, grid, side="left")
    fn = len(pos) - tp
    tn = len(neg) - fp
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(tp + fp > 0, tp / (tp + fp), 1.0)
        recall = tp / max(len(pos), 1)
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
        fpr = fp / max(len(neg), 1)
    return pd.DataFrame({"threshold": grid, "precision": precision, "recall": recall,
                         "f1": f1, "fpr": fpr, "tp": tp, "fp": fp, "fn": fn, "tn": tn})


def select_threshold(y, p) -> tuple[float, pd.Series]:
    """Apply THRESHOLD_RULE on validation scores; returns (threshold, row of the sweep)."""
    sw = threshold_sweep(y, p)
    best = sw["f1"].max()
    row = sw[sw["f1"] >= best - 1e-12].iloc[-1]          # highest threshold among ties
    return float(row["threshold"]), row


def operating_points(y, p, fpr_caps=(0.001, 0.01)) -> pd.DataFrame:
    """Alternative operating points for discussion: best recall under an FPR budget."""
    sw = threshold_sweep(y, p)
    rows = []
    for cap in fpr_caps:
        ok = sw[sw.fpr <= cap]
        r = ok.loc[ok.recall.idxmax()] if len(ok) else sw.iloc[-1]
        rows.append({"rule": f"max recall s.t. FPR <= {cap:g}", **r[["threshold", "precision", "recall", "f1", "fpr"]].to_dict()})
    t, r = select_threshold(y, p)
    rows.append({"rule": THRESHOLD_RULE, **r[["threshold", "precision", "recall", "f1", "fpr"]].to_dict()})
    rows.append({"rule": "naive 0.5", **evaluate(y, p, 0.5, as_row=True)})
    return pd.DataFrame(rows)


def evaluate(y, p, threshold: float, as_row: bool = False) -> dict:
    """Threshold-free (PR-AUC, ROC-AUC) + threshold-dependent metrics at `threshold`."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p)
    yhat = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    m = {
        "threshold": float(threshold),
        "precision": precision_score(y, yhat, zero_division=0),
        "recall": recall_score(y, yhat, zero_division=0),
        "f1": f1_score(y, yhat, zero_division=0),
        "fpr": fp / max(fp + tn, 1),
    }
    if as_row:
        return m
    m.update({
        "pr_auc": pr_auc(y, p),
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else np.nan,
        "macro_f1": f1_score(y, yhat, average="macro", zero_division=0),
        "weighted_f1": f1_score(y, yhat, average="weighted", zero_division=0),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    })
    return m


def per_class_recall(labels, y, p, threshold) -> pd.Series:
    """Detection rate per original label (for BENIGN: share flagged = false-alarm rate)."""
    hit = pd.Series(np.asarray(p) >= threshold)
    return hit.groupby(np.asarray(labels)).mean()


METRIC_ORDER = ["pr_auc", "roc_auc", "precision", "recall", "f1", "macro_f1", "weighted_f1", "fpr", "threshold"]
