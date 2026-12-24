"""Closed-set, open-set, and confidence calibration metrics for Stage 1."""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)


def compute_closed_set_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: Optional[np.ndarray] = None,
    class_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Compute closed-set classification metrics including top-3 and per-class breakdown."""
    labels = list(range(len(class_names))) if class_names else sorted(np.unique(y_true).tolist())
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    per_p, per_r, per_f1, per_sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    top3_acc: Optional[float] = None
    if probs is not None and probs.shape[1] >= 3:
        top3_idx = np.argsort(probs, axis=1)[:, -3:]
        top3_acc = float(np.mean([yt in top3_idx[i] for i, yt in enumerate(y_true)]))

    per_class = {}
    for idx, lbl in enumerate(labels):
        name = class_names[idx] if class_names else str(lbl)
        per_class[name] = {
            "precision": round(float(per_p[idx]), 4),
            "recall": round(float(per_r[idx]), 4),
            "f1": round(float(per_f1[idx]), 4),
            "support": int(per_sup[idx]),
        }

    return {
        "num_samples": int(len(y_true)),
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "top3_accuracy": round(top3_acc, 4) if top3_acc is not None else None,
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
    }


def compute_ece_and_brier(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Compute Expected Calibration Error (ECE) and multiclass Brier score."""
    conf = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    acc = (preds == y_true).astype(np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    reliability = []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if mask.sum() > 0:
            bin_acc = float(acc[mask].mean())
            bin_conf = float(conf[mask].mean())
            ece += (mask.sum() / len(y_true)) * abs(bin_acc - bin_conf)
            reliability.append({"bin": [round(lo, 2), round(hi, 2)], "count": int(mask.sum()), "acc": round(bin_acc, 4), "conf": round(bin_conf, 4)})
        else:
            reliability.append({"bin": [round(lo, 2), round(hi, 2)], "count": 0, "acc": None, "conf": None})

    # Multiclass Brier score
    num_classes = probs.shape[1]
    one_hot = np.eye(num_classes)[y_true]
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))
    return {"ece": round(float(ece), 4), "brier_score": round(brier, 4), "reliability_bins": reliability}


def compute_open_set_metrics(
    known_scores: np.ndarray,
    unknown_scores: np.ndarray,
    known_y_true: np.ndarray,
    known_y_pred: np.ndarray,
    threshold: float,
    score_direction: str = "higher_is_known",
) -> Dict[str, Any]:
    """Compute open-set detection, OSCR, and risk-coverage metrics.

    Positive class for AUROC/AUPR/FPR@95TPR is `unknown = 1`, `known = 0`.
    """
    # Convert to unknown_score where higher = more likely unknown
    if score_direction == "higher_is_known":
        unk_score_k = -known_scores
        unk_score_u = -unknown_scores
        accepted_k = known_scores >= threshold
        accepted_u = unknown_scores >= threshold
    else:
        unk_score_k = known_scores
        unk_score_u = unknown_scores
        accepted_k = known_scores <= threshold
        accepted_u = unknown_scores <= threshold

    y_bin = np.concatenate([np.zeros(len(known_scores), dtype=int), np.ones(len(unknown_scores), dtype=int)])
    s_bin = np.concatenate([unk_score_k, unk_score_u])

    unk_auroc = float(roc_auc_score(y_bin, s_bin))
    unk_aupr = float(average_precision_score(y_bin, s_bin))

    # FPR at 95% unknown detection TPR (positive class = unknown)
    fpr_arr, tpr_arr, _ = roc_curve(y_bin, s_bin)
    idx_95 = np.where(tpr_arr >= 0.95)[0]
    fpr_at_95tpr = float(fpr_arr[idx_95[0]]) if len(idx_95) > 0 else 1.0

    # Operating point metrics at frozen threshold
    tp_u = int((~accepted_u).sum())  # unknown correctly rejected
    fn_u = int(accepted_u.sum())     # unknown falsely accepted
    fp_u = int((~accepted_k).sum())  # known falsely rejected
    tn_u = int(accepted_k.sum())     # known correctly accepted

    unk_recall = tp_u / max(1, len(unknown_scores))
    unk_precision = tp_u / max(1, tp_u + fp_u)
    known_frr = fp_u / max(1, len(known_scores))
    unk_far = fn_u / max(1, len(unknown_scores))

    accepted_known_acc = float((known_y_pred[accepted_k] == known_y_true[accepted_k]).mean()) if accepted_k.sum() > 0 else 0.0
    overall_with_rej_as_err = float(((known_y_pred == known_y_true) & accepted_k).mean())

    # OSCR (Open-Set Classification Rate) across thresholds
    all_th = np.sort(np.unique(s_bin))
    ccrs, fprs_oscr = [], []
    for th in all_th:
        acc_k = unk_score_k < th
        ccr = float(((known_y_pred == known_y_true) & acc_k).mean())
        fpr_u = float((unk_score_u < th).mean())  # unknown falsely accepted
        ccrs.append(ccr)
        fprs_oscr.append(fpr_u)
    order = np.argsort(fprs_oscr)
    trapz_fn = getattr(np, "trapezoid", getattr(np, "trapz", None))
    oscr_auc = float(trapz_fn(np.array(ccrs)[order], np.array(fprs_oscr)[order]))

    return {
        "num_known": int(len(known_scores)),
        "num_unknown": int(len(unknown_scores)),
        "unknown_auroc": round(unk_auroc, 4),
        "unknown_aupr": round(unk_aupr, 4),
        "fpr_at_95_unknown_tpr": round(fpr_at_95tpr, 4),
        "oscr_auc": round(oscr_auc, 4),
        "threshold": round(float(threshold), 6),
        "known_vs_unknown_cm": [[tn_u, fp_u], [fn_u, tp_u]],  # rows: known, unknown; cols: accepted, rejected
        "unknown_recall": round(unk_recall, 4),
        "unknown_precision": round(unk_precision, 4),
        "known_false_rejection_rate": round(known_frr, 4),
        "unknown_false_acceptance_rate": round(unk_far, 4),
        "accepted_known_accuracy": round(accepted_known_acc, 4),
        "known_accuracy_rejected_as_error": round(overall_with_rej_as_err, 4),
    }

