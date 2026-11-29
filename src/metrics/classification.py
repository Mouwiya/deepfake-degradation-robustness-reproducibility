from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def equal_error_rate(y_true: np.ndarray, y_score: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    return float((fpr[idx] + fnr[idx]) / 2.0)


def select_youden_threshold(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Select a binary decision threshold on validation data using Youden's J.

    The threshold is chosen only on the fixed validation condition and is then
    frozen for every test condition for that trained model.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    if y_true.shape != y_score.shape:
        raise ValueError(f"Shape mismatch: y_true={y_true.shape}, y_score={y_score.shape}")
    if len(np.unique(y_true)) != 2:
        raise ValueError("Threshold selection requires both real and fake labels.")

    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    j = tpr - fpr
    finite = np.isfinite(thresholds)
    if not finite.any():
        return 0.5
    idx_candidates = np.where(finite)[0]
    idx = int(idx_candidates[np.argmax(j[idx_candidates])])
    return float(thresholds[idx])


def binary_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    if y_true.shape != y_score.shape:
        raise ValueError(f"Shape mismatch: y_true={y_true.shape}, y_score={y_score.shape}")
    if len(np.unique(y_true)) != 2:
        raise ValueError("Metrics require both real and fake labels.")

    y_pred = (y_score >= threshold).astype(np.int64)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "average_precision": float(average_precision_score(y_true, y_score)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "eer": equal_error_rate(y_true, y_score),
    }


def aggregate_video_scores(video_ids: list[str], frame_scores: np.ndarray) -> dict[str, float]:
    """Mean frame probability per video, the fixed study aggregation rule."""
    if len(video_ids) != len(frame_scores):
        raise ValueError("video_ids and frame_scores must have equal length")
    buckets: dict[str, list[float]] = {}
    for video_id, score in zip(video_ids, frame_scores, strict=True):
        buckets.setdefault(video_id, []).append(float(score))
    return {video_id: float(np.mean(scores)) for video_id, scores in buckets.items()}
