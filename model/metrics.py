"""Evaluation metrics for defect localization and detection.

Provides standard industrial anomaly detection metrics:
- Image-level AUROC: Area under ROC curve for binary image classification.
- Pixel-level AUROC: Area under ROC curve across all image pixels.
- Pixel-level AUPRO: Per-Region Overlap (PRO) score integrated up to max_fpr (default 0.3).
"""

from typing import List, Optional, Union
import numpy as np
from scipy.ndimage import label as scipy_label
from sklearn.metrics import roc_auc_score
import torch


def image_level_auroc(
    scores: Union[np.ndarray, List[float], torch.Tensor],
    labels: Union[np.ndarray, List[int], torch.Tensor],
) -> float:
    """Compute image-level Area Under the Receiver Operating Characteristic (AUROC).

    Args:
        scores: 1D array/list/tensor of anomaly scores for each image.
        labels: 1D array/list/tensor of ground-truth binary labels (0=nominal, 1=anomaly).

    Returns:
        float: Image-level AUROC score in [0.0, 1.0].
    """
    if isinstance(scores, torch.Tensor):
        scores = scores.detach().cpu().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.detach().cpu().numpy()

    scores_arr = np.asarray(scores, dtype=np.float32)
    labels_arr = np.asarray(labels, dtype=np.int32)

    if len(np.unique(labels_arr)) < 2:
        return 0.5

    try:
        return float(roc_auc_score(labels_arr, scores_arr))
    except Exception:
        return 0.5


def pixel_level_auroc(
    pred_maps: Union[np.ndarray, List[np.ndarray], torch.Tensor],
    gt_masks: Union[np.ndarray, List[np.ndarray], torch.Tensor],
) -> float:
    """Compute pixel-level Area Under the Receiver Operating Characteristic (AUROC).

    Args:
        pred_maps: [N, H, W] array/tensor or list of [H, W] predicted continuous anomaly maps.
        gt_masks: [N, H, W] array/tensor or list of [H, W] binary ground truth masks.

    Returns:
        float: Pixel-level AUROC score in [0.0, 1.0].
    """
    if isinstance(pred_maps, torch.Tensor):
        pred_maps = pred_maps.detach().cpu().numpy()
    if isinstance(gt_masks, torch.Tensor):
        gt_masks = gt_masks.detach().cpu().numpy()

    if isinstance(pred_maps, list):
        pred_maps = np.stack(pred_maps)
    if isinstance(gt_masks, list):
        gt_masks = np.stack(gt_masks)

    preds_flat = pred_maps.reshape(-1)
    gts_flat = (gt_masks > 0.5).reshape(-1).astype(np.int32)

    if len(np.unique(gts_flat)) < 2:
        return 0.5

    try:
        return float(roc_auc_score(gts_flat, preds_flat))
    except Exception:
        return 0.5


def pixel_level_aupro(
    pred_maps: Union[np.ndarray, List[np.ndarray], torch.Tensor],
    gt_masks: Union[np.ndarray, List[np.ndarray], torch.Tensor],
    max_step: int = 100,
    max_fpr: float = 0.3,
    expect_fpr: Optional[float] = None,
) -> float:
    """Compute Per-Region Overlap (PRO) score up to max_fpr (standard MVTec AD metric).

    Args:
        pred_maps: Anomaly score maps of shape [N, H, W] or list of [H, W] in [0, 1].
        gt_masks: Binary ground truth masks of shape [N, H, W] or list of [H, W] in {0, 1}.
        max_step: Number of threshold evaluation steps (default 100).
        max_fpr: Integration upper bound for False Positive Rate (default 0.3).
        expect_fpr: Optional alias for max_fpr.

    Returns:
        float: PRO area under the curve normalized by max_fpr in [0.0, 1.0].
    """
    limit_fpr = expect_fpr if expect_fpr is not None else max_fpr

    if isinstance(pred_maps, torch.Tensor):
        pred_maps = pred_maps.detach().cpu().numpy()
    if isinstance(gt_masks, torch.Tensor):
        gt_masks = gt_masks.detach().cpu().numpy()

    if isinstance(pred_maps, list):
        pred_maps = np.stack(pred_maps)
    if isinstance(gt_masks, list):
        gt_masks = np.stack(gt_masks)

    gt_masks = (gt_masks > 0.5).astype(np.uint8)

    if gt_masks.sum() == 0:
        return 1.0

    # Precompute connected components and component areas
    component_data = []
    num_regions_total = 0
    for i in range(len(gt_masks)):
        labeled, num_features = scipy_label(gt_masks[i])
        if num_features > 0:
            areas = np.bincount(labeled.ravel(), minlength=num_features + 1)[1:].astype(np.float64)
            component_data.append((labeled, num_features, areas))
            num_regions_total += num_features
        else:
            component_data.append((None, 0, None))

    if num_regions_total == 0:
        return 1.0

    min_th = float(pred_maps.min())
    max_th = float(pred_maps.max())
    thresholds = np.linspace(min_th, max_th, max_step)

    pros = []
    fprs = []

    num_neg_pixels = (gt_masks == 0).sum()

    for th in thresholds:
        binary_pred = (pred_maps >= th)

        # 1. FPR calculation on negative pixels
        fp_pixels = (binary_pred & (gt_masks == 0)).sum()
        fpr = fp_pixels / (num_neg_pixels + 1e-8)
        fprs.append(fpr)

        # 2. Vectorized region overlap on connected anomaly components
        region_overlap_sum = 0.0
        for i, (labeled, num_features, areas) in enumerate(component_data):
            if num_features > 0:
                active_labels = labeled[binary_pred[i]]
                if active_labels.size > 0:
                    counts = np.bincount(active_labels, minlength=num_features + 1)[1:].astype(np.float64)
                    region_overlap_sum += (counts / (areas + 1e-8)).sum()

        pros.append(region_overlap_sum / (num_regions_total + 1e-8))

    pros = np.array(pros)
    fprs = np.array(fprs)

    # Sort by FPR
    order = np.argsort(fprs)
    fprs = fprs[order]
    pros = pros[order]

    # Keep only FPR <= limit_fpr
    valid_idx = fprs <= limit_fpr
    if valid_idx.sum() < 2:
        return 0.5

    fprs_valid = np.concatenate([[0.0], fprs[valid_idx], [limit_fpr]])
    pros_valid = np.concatenate([[0.0], pros[valid_idx], [pros[valid_idx][-1]]])

    trapz_fn = getattr(np, "trapezoid", getattr(np, "trapz", None))
    if trapz_fn is None:
        raise RuntimeError("Neither np.trapezoid nor np.trapz found in numpy.")

    pro_auc = trapz_fn(pros_valid, fprs_valid) / limit_fpr
    return float(np.clip(pro_auc, 0.0, 1.0))


# Backward compatibility alias
compute_pro_score = pixel_level_aupro
