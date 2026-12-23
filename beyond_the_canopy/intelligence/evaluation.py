"""Model evaluation module: classification metrics, calibration, open-set unknown rejection, and group-aware splits."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit


def expected_calibration_error(y_true_binary: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) on held-out predictions."""
    if len(y_true_binary) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y_true_binary))
    for i in range(n_bins):
        mask = (probs >= bins[i]) & (probs < bins[i + 1] if i < n_bins - 1 else probs <= bins[i + 1])
        if np.any(mask):
            acc = float(np.mean(y_true_binary[mask]))
            conf = float(np.mean(probs[mask]))
            ece += (float(np.sum(mask)) / n) * abs(acc - conf)
    return round(ece, 4)


def group_aware_split(
    sample_ids: list[str],
    groups: list[str],
    test_size: float = 0.2,
    val_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, list[str]]:
    """Leakage-free train/val/test split grouped by recording, location, individual, or camera sequence."""
    idx = np.arange(len(sample_ids))
    g_arr = np.asarray(groups)
    unique_groups = np.unique(g_arr)
    if len(unique_groups) < 3:
        raise ValueError("Need at least 3 distinct groups for group-aware train/val/test splitting.")

    gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_val_idx, test_idx = next(gss_test.split(idx, groups=g_arr))

    rel_val = val_size / max(1e-6, 1.0 - test_size)
    gss_val = GroupShuffleSplit(n_splits=1, test_size=min(0.5, rel_val), random_state=random_state + 1)
    tv_groups = g_arr[train_val_idx]
    tr_sub, val_sub = next(gss_val.split(train_val_idx, groups=tv_groups))
    train_idx = train_val_idx[tr_sub]
    val_idx = train_val_idx[val_sub]

    return {
        "train": [sample_ids[i] for i in train_idx],
        "val": [sample_ids[i] for i in val_idx],
        "test": [sample_ids[i] for i in test_idx],
    }


def evaluate_predictions(
    y_true: list[str],
    y_pred: list[str],
    confidences: list[float] | None = None,
    top_k_predictions: list[list[str]] | None = None,
    unknown_label: str = "UNKNOWN",
    novelty_scores: list[float] | None = None,
    novelty_threshold: float = 0.55,
    latencies_ms: list[float] | None = None,
) -> dict[str, Any]:
    """Evaluate closed-set classification, calibration, and held-out unknown-class rejection."""
    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must be non-empty and have equal length.")

    labels = sorted(set(y_true) | set(y_pred))
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    prec, rec, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()

    per_class = {
        lbl: {
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(support[i]),
        }
        for i, lbl in enumerate(labels)
    }

    top_k_acc = None
    if top_k_predictions and len(top_k_predictions) == len(y_true):
        hits = sum(1 for yt, preds in zip(y_true, top_k_predictions) if yt in preds)
        top_k_acc = round(hits / float(len(y_true)), 4)

    ece = None
    if confidences and len(confidences) == len(y_true):
        correct_bin = np.array([1.0 if a == b else 0.0 for a, b in zip(y_true, y_pred)], dtype=np.float32)
        ece = expected_calibration_error(correct_bin, np.asarray(confidences, dtype=np.float32))

    # Open-set / held-out unknown-class rejection evaluation
    unknown_eval: dict[str, Any] = {}
    is_unknown_true = np.array([1 if y == unknown_label else 0 for y in y_true], dtype=np.int32)
    if np.any(is_unknown_true == 1) and np.any(is_unknown_true == 0):
        if novelty_scores and len(novelty_scores) == len(y_true):
            nov_arr = np.asarray(novelty_scores, dtype=np.float32)
            pred_unk = (nov_arr >= novelty_threshold).astype(np.int32)
            auroc = round(float(roc_auc_score(is_unknown_true, nov_arr)), 4)
        else:
            pred_unk = np.array([1 if p == unknown_label else 0 for p in y_pred], dtype=np.int32)
            auroc = None

        tp = int(np.sum((is_unknown_true == 1) & (pred_unk == 1)))
        fn = int(np.sum((is_unknown_true == 1) & (pred_unk == 0)))
        fp = int(np.sum((is_unknown_true == 0) & (pred_unk == 1)))
        tn = int(np.sum((is_unknown_true == 0) & (pred_unk == 0)))
        unknown_eval = {
            "unknown_rejection_recall": round(tp / max(1, tp + fn), 4),
            "false_positive_rate_on_known": round(fp / max(1, fp + tn), 4),
            "false_negative_rate_on_unknown": round(fn / max(1, tp + fn), 4),
            "unknown_auroc": auroc,
            "threshold_used": novelty_threshold,
        }

    return {
        "sample_count": len(y_true),
        "accuracy": round(acc, 4),
        "macro_precision": round(float(np.mean(prec)), 4),
        "macro_recall": round(float(np.mean(rec)), 4),
        "macro_f1": round(macro_f1, 4),
        "top_k_accuracy": top_k_acc,
        "calibration_ece": ece,
        "labels": labels,
        "per_class": per_class,
        "confusion_matrix": cm,
        "unknown_detection": unknown_eval,
        "mean_latency_ms": round(float(np.mean(latencies_ms)), 2) if latencies_ms else None,
    }
