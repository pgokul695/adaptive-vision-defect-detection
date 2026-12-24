"""Unified multi-category Stage 2 evaluation framework."""

from collections import defaultdict
from typing import Any, Dict, List, Optional
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import torch

from model.metrics import image_level_auroc, pixel_level_aupro, pixel_level_auroc

OBJECT_CATEGORIES = frozenset({
    "bottle", "cable", "capsule", "hazelnut", "metal_nut",
    "pill", "screw", "toothbrush", "transistor", "zipper",
})
TEXTURE_CATEGORIES = frozenset({"carpet", "grid", "leather", "tile", "wood"})


def compute_stage2_metrics(
    scores: np.ndarray,
    labels: np.ndarray,
    pred_maps: np.ndarray,
    gt_masks: np.ndarray,
    img_threshold: float,
    pix_threshold: float = 0.5,
) -> Dict[str, Any]:
    preds = (scores >= img_threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    img_aupr = float(average_precision_score(labels, scores)) if len(np.unique(labels)) > 1 else 0.5
    pix_aupr = float(average_precision_score(gt_masks.reshape(-1), pred_maps.reshape(-1))) if len(np.unique(gt_masks)) > 1 else 0.5

    pm_bin = (pred_maps >= pix_threshold).astype(np.uint8)
    inter = (pm_bin & gt_masks).sum()
    union = (pm_bin | gt_masks).sum()
    dice = float((2.0 * inter) / (pm_bin.sum() + gt_masks.sum() + 1e-8))
    iou = float(inter / (union + 1e-8))

    return {
        "num_samples": int(len(labels)),
        "image_auroc": round(image_level_auroc(scores, labels), 4),
        "image_aupr": round(img_aupr, 4),
        "pixel_auroc": round(pixel_level_auroc(pred_maps, gt_masks), 4),
        "pixel_aupr": round(pix_aupr, 4),
        "pixel_aupro_0_3": round(pixel_level_aupro(pred_maps, gt_masks, max_fpr=0.3), 4),
        "dice": round(dice, 4),
        "iou": round(iou, 4),
        "image_precision": round(float(precision_score(labels, preds, zero_division=0)), 4),
        "image_recall": round(float(recall_score(labels, preds, zero_division=0)), 4),
        "image_f1": round(float(f1_score(labels, preds, zero_division=0)), 4),
        "fpr": round(float(fp / (fp + tn + 1e-8)), 4),
        "fnr": round(float(fn / (fn + tp + 1e-8)), 4),
    }


def evaluate_stage2_predictions(
    scores: List[float],
    labels: List[int],
    pred_maps: List[np.ndarray],
    gt_masks: List[np.ndarray],
    categories: List[str],
    img_threshold: float = 0.5,
    pix_threshold: float = 0.5,
) -> Dict[str, Any]:
    s_arr = np.asarray(scores, dtype=np.float32)
    l_arr = np.asarray(labels, dtype=np.int32)
    m_arr = np.stack(pred_maps)
    g_arr = (np.stack(gt_masks) > 0.5).astype(np.uint8)
    cats_arr = np.asarray(categories)

    pooled = compute_stage2_metrics(s_arr, l_arr, m_arr, g_arr, img_threshold, pix_threshold)

    per_cat = {}
    for c in sorted(set(categories)):
        mask = cats_arr == c
        per_cat[c] = compute_stage2_metrics(s_arr[mask], l_arr[mask], m_arr[mask], g_arr[mask], img_threshold, pix_threshold)

    def _macro(cat_list):
        if not cat_list:
            return {}
        keys = ["image_auroc", "image_aupr", "pixel_auroc", "pixel_aupr", "pixel_aupro_0_3", "dice", "iou", "image_f1"]
        return {k: round(float(np.mean([per_cat[c][k] for c in cat_list])), 4) for k in keys}

    all_cats = sorted(per_cat.keys())
    obj_cats = [c for c in all_cats if c in OBJECT_CATEGORIES]
    tex_cats = [c for c in all_cats if c in TEXTURE_CATEGORIES]

    return {
        "pooled_micro": pooled,
        "macro_average": _macro(all_cats),
        "object_macro": _macro(obj_cats),
        "texture_macro": _macro(tex_cats),
        "per_category": per_cat,
    }

