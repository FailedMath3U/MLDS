"""Macro-averaged F1 score and classification summary helpers."""
from __future__ import annotations
import numpy as np
import torch


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 10) -> np.ndarray:
    """Compute (num_classes, num_classes) confusion matrix via vectorized bincount."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    if yt.ndim != 1 or yp.ndim != 1 or len(yt) != len(yp):
        raise ValueError(f"Mismatched prediction shapes: y_true={yt.shape}, y_pred={yp.shape}")
    if len(yt) == 0:
        return np.zeros((num_classes, num_classes), dtype=np.int64)
    if np.any((yt < 0) | (yt >= num_classes)) or np.any((yp < 0) | (yp >= num_classes)):
        raise ValueError(f"Labels must fall in [0, {num_classes - 1}]")
    counts = np.bincount(yt * num_classes + yp, minlength=num_classes * num_classes)
    return counts.reshape(num_classes, num_classes)


def macro_f1_from_confusion(
    cm: np.ndarray,
    present_only: bool = False,
    zero_division: float = 0.0,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Return macro F1 along with per-class F1, precision, and recall from a confusion matrix."""
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp

    prec_denom = tp + fp
    rec_denom = tp + fn
    f1_denom = 2.0 * tp + fp + fn

    precision = np.where(prec_denom > 0, tp / np.maximum(prec_denom, 1.0), zero_division)
    recall = np.where(rec_denom > 0, tp / np.maximum(rec_denom, 1.0), zero_division)
    per_class_f1 = np.where(f1_denom > 0, (2.0 * tp) / np.maximum(f1_denom, 1.0), zero_division)

    if present_only:
        active = (cm.sum(axis=1) + cm.sum(axis=0)) > 0
        score = float(per_class_f1[active].mean()) if np.any(active) else float(zero_division)
    else:
        score = float(per_class_f1.mean()) if len(per_class_f1) > 0 else float(zero_division)
    return score, per_class_f1, precision, recall


def macro_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = 10,
    present_only: bool = False,
    zero_division: float = 0.0,
) -> float:
    """Compute macro-averaged F1 score safely, handling zero-support classes."""
    cm = confusion_matrix(y_true, y_pred, num_classes=num_classes)
    score, _, _, _ = macro_f1_from_confusion(cm, present_only=present_only, zero_division=zero_division)
    return score


def torch_macro_f1(preds: torch.Tensor, targets: torch.Tensor, num_classes: int = 10) -> float:
    """Compute macro F1 directly from device tensors with a single scalar synchronization."""
    if preds.numel() == 0:
        return 0.0
    idx = targets * num_classes + preds
    cm = torch.bincount(idx, minlength=num_classes * num_classes).reshape(num_classes, num_classes).to(torch.float64)
    tp = torch.diag(cm)
    fp = cm.sum(dim=0) - tp
    fn = cm.sum(dim=1) - tp
    denom = 2.0 * tp + fp + fn
    f1 = torch.where(denom > 0, (2.0 * tp) / torch.clamp(denom, min=1.0), torch.zeros_like(denom))
    return float(f1.mean().item())


def classification_summary(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = 10,
    loss_sum: float | None = None,
) -> dict:
    """Build detailed classification report metrics for JSON serialization."""
    cm = confusion_matrix(y_true, y_pred, num_classes=num_classes)
    score, per_f1, prec, rec = macro_f1_from_confusion(cm, present_only=False, zero_division=0.0)
    total = int(cm.sum())
    correct = int(np.trace(cm))
    summary = {
        "examples": total,
        "correct": correct,
        "accuracy": float(correct / total) if total > 0 else 0.0,
        "macro_f1": score,
        "support": cm.sum(axis=1).astype(int).tolist(),
        "per_class_f1": [float(v) for v in per_f1],
        "per_class_precision": [float(v) for v in prec],
        "per_class_recall": [float(v) for v in rec],
        "confusion_matrix": cm.astype(int).tolist(),
    }
    if loss_sum is not None:
        summary["mean_loss"] = float(loss_sum / total) if total > 0 else 0.0
    return summary
