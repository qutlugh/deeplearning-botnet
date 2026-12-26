"""Metrics and threshold selection. Class 1 = phishing / anomaly."""
import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve


def best_threshold(y_val, score_val) -> float:
    """Threshold with the maximum F1. Call it on validation data only."""
    # precision and recall at every possible threshold
    precision, recall, thresholds = precision_recall_curve(y_val, score_val)
    # the last precision/recall point has no threshold, so drop it
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    # the threshold where F1 is highest
    return float(thresholds[np.argmax(f1)])


def evaluate(y, score, threshold) -> dict:
    """PR-AUC does not depend on the threshold; all other metrics do."""
    # an alert is raised when the score reaches the threshold
    alert = (np.asarray(score) >= threshold).astype(int)
    # labels=[0, 1] keeps the 2x2 shape even if one class is missing
    tn, fp, fn, tp = confusion_matrix(y, alert, labels=[0, 1]).ravel()
    # max(..., 1) avoids a division by zero when there are no alerts
    return {
        "PR-AUC": average_precision_score(y, score),
        "F1": 2 * tp / max(2 * tp + fp + fn, 1),
        "Precision": tp / max(tp + fp, 1),
        "Recall": tp / max(tp + fn, 1),
        "FPR": fp / max(fp + tn, 1),
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
    }
