"""Grad-CAM explainability for the CNN local texture feature maps.

Computes Class Activation Maps (CAMs) for the CNN branch by backpropagating the model's
scalar anomaly_score output with respect to each of the 4 CNN stage feature maps,
weighting channels by their global-average-pooled gradients, applying ReLU, and upsampling
each stage to the input resolution.
"""

from typing import Any, Dict, List, NamedTuple, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAMResult(dict):
    """Result container supporting both dictionary key access and tuple unpacking.

    Keys:
        'combined_cam': Combined Grad-CAM heatmap averaged across stages [B, 1, H, W] (or [H, W] if single).
        'stage_cams': List of 4 per-stage Grad-CAM heatmaps [B, 1, H, W] (or [H, W] if single).
        'raw_scores': Image-level anomaly score tensor [B].
    """

    def __iter__(self):
        # Support tuple unpacking: combined, stages = compute_gradcam(...)
        yield self["combined_cam"]
        yield self["stage_cams"]


def compute_gradcam(
    model: nn.Module,
    image_tensor: torch.Tensor,
    target_stages: Tuple[int, ...] = (1, 2, 3, 4),
) -> GradCAMResult:
    """Compute multi-stage and combined Grad-CAM for CNN feature representations.

    Gradients of the image-level anomaly_score scalar are backpropagated to each of
    the 4 CNN stage feature maps (cnn_features), weighted by their global-average-pooled
    gradients, filtered through ReLU, and upsampled to the input spatial dimensions.

    Note on Frozen Backbones:
        Backbone weights remain strictly frozen (requires_grad=False). Enabling gradient
        tracking on the input tensor allows PyTorch's autograd engine to trace backward
        gradients through frozen parameters to the intermediate feature activations
        without modifying or unfreezing any model parameters.

    Args:
        model: Trained Stage2Model or equivalent module returning 'anomaly_score' and 'cnn_features'.
        image_tensor: Normalized inspection image tensor of shape [B, 3, H, W] or [3, H, W].
        target_stages: 1-indexed tuple of stages to extract (default: (1, 2, 3, 4)).

    Returns:
        GradCAMResult containing:
            - 'combined_cam': Tensor of shape [B, 1, H, W] (or [1, H, W]) in [0, 1].
            - 'stage_cams': List of 4 tensors of shape [B, 1, H, W] in [0, 1].
            - 'raw_scores': Tensor of shape [B] representing image anomaly probability.
    """
    is_single_image = image_tensor.ndim == 3
    if is_single_image:
        image_tensor = image_tensor.unsqueeze(0)

    B, C, H, W = image_tensor.shape
    device = next(model.parameters()).device
    x = image_tensor.to(device)

    # Enable gradient tracking on input activations to trace through frozen layers
    x = x.clone().detach().requires_grad_(True)

    was_training = model.training
    model.eval()

    try:
        # Forward pass
        out = model(x)
        anomaly_score = out["anomaly_score"]  # [B]
        cnn_features = out["cnn_features"]    # 4 tensors: C1, C2, C3, C4

        # Backpropagate anomaly_score scalar w.r.t. all 4 CNN feature maps
        # Using anomaly_score.sum() cleanly handles batch sizes >= 1
        grads = torch.autograd.grad(
            outputs=anomaly_score.sum(),
            inputs=cnn_features,
            retain_graph=False,
            create_graph=False,
        )

        stage_cams: List[torch.Tensor] = []
        for stage_idx, (feat, grad) in enumerate(zip(cnn_features, grads), start=1):
            if stage_idx not in target_stages:
                continue

            # 1. Global Average Pooling over spatial dimensions (H_i, W_i)
            # alpha shape: [B, C_i, 1, 1]
            alpha = grad.mean(dim=(2, 3), keepdim=True)

            # 2. Channel-weighted linear combination: [B, 1, H_i, W_i]
            weighted = (alpha * feat).sum(dim=1, keepdim=True)

            # 3. Rectified Linear Unit (retain only positive evidence for anomaly)
            relu_cam = F.relu(weighted)

            # 4. Bilinear upsample to input resolution (H, W)
            cam_up = F.interpolate(relu_cam, size=(H, W), mode="bilinear", align_corners=False)

            # 5. Min-max normalize each stage CAM per batch element to [0, 1]
            # Avoid division by zero when map is all-zero
            for b in range(B):
                cam_b = cam_up[b : b + 1]
                min_val = cam_b.amin(dim=(2, 3), keepdim=True)
                max_val = cam_b.amax(dim=(2, 3), keepdim=True)
                diff = max_val - min_val
                # If there is non-zero dynamic range, scale to [0, 1]
                mask_nonzero = diff > 1e-8
                cam_up[b : b + 1] = torch.where(
                    mask_nonzero,
                    (cam_b - min_val) / (diff + 1e-8),
                    torch.zeros_like(cam_b),
                )

            stage_cams.append(cam_up)

        # Combined CAM: average across all requested stages and re-normalize to [0, 1]
        if stage_cams:
            combined_cam = torch.stack(stage_cams, dim=0).mean(dim=0)  # [B, 1, H, W]
            for b in range(B):
                comb_b = combined_cam[b : b + 1]
                min_v = comb_b.amin(dim=(2, 3), keepdim=True)
                max_v = comb_b.amax(dim=(2, 3), keepdim=True)
                diff_v = max_v - min_v
                mask_nz = diff_v > 1e-8
                combined_cam[b : b + 1] = torch.where(
                    mask_nz,
                    (comb_b - min_v) / (diff_v + 1e-8),
                    torch.zeros_like(comb_b),
                )
        else:
            combined_cam = torch.zeros((B, 1, H, W), device=device)

        combined_cam = combined_cam.detach()
        stage_cams = [c.detach() for c in stage_cams]

        if is_single_image:
            combined_cam = combined_cam.squeeze(0)  # [1, H, W]
            stage_cams = [c.squeeze(0) for c in stage_cams]

        return GradCAMResult({
            "combined_cam": combined_cam,
            "stage_cams": stage_cams,
            "raw_scores": anomaly_score.detach(),
        })

    finally:
        if was_training:
            model.train()
