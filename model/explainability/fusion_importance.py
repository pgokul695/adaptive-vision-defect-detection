"""Learned adaptive fusion gate importance extractor.

Quantifies the dynamic contribution of the CNN (local texture) versus Swin Transformer
(global context) branches across each of the 4 hierarchical feature pyramid scales.
"""

from typing import Any, Dict, List, Union

import numpy as np
import torch
import torch.nn as nn


class FusionImportanceResult(dict):
    """Result structure containing per-scale summary weights and raw per-channel arrays.

    Keys:
        'scales': [1, 2, 3, 4]
        'scale_names': List of human-readable scale descriptions.
        'cnn_weights': List of 4 float values representing mean CNN contribution per scale.
        'vit_weights': List of 4 float values representing mean ViT contribution per scale.
        'raw_gate_weights': List of 4 numpy arrays of shape [B, fusion_dim] (or [fusion_dim]).
        'raw_cnn_weights': Same as raw_gate_weights (alpha).
        'raw_vit_weights': Raw (1.0 - alpha) arrays.
    """

    def __iter__(self):
        # Support tuple unpacking: cnn_w, vit_w = compute_fusion_importance(...)
        yield self["cnn_weights"]
        yield self["vit_weights"]


def compute_fusion_importance(
    model: nn.Module,
    image_tensor: torch.Tensor,
) -> FusionImportanceResult:
    """Extract adaptive fusion gate weights and compute branch contributions across scales.

    In HierarchicalAdaptiveFusion, each scale's fused representation is computed as:
        fused = alpha * cnn_proj + (1.0 - alpha) * vit_proj
    where alpha in [0, 1] is the channel-wise dynamic gate vector computed by AdaptiveGate.
    Therefore:
        - CNN branch weight = alpha
        - ViT branch weight = 1.0 - alpha

    Args:
        model: Trained Stage2Model containing adaptive fusion gates.
        image_tensor: Inspection image tensor of shape [B, 3, H, W] or [3, H, W].

    Returns:
        FusionImportanceResult with per-scale mean weights for bar charting and raw channel arrays.
    """
    is_single_image = image_tensor.ndim == 3
    if is_single_image:
        image_tensor = image_tensor.unsqueeze(0)

    device = next(model.parameters()).device
    x = image_tensor.to(device)

    was_training = model.training
    model.eval()

    try:
        with torch.no_grad():
            out = model(x)
            gate_weights = out["gate_weights"]  # List of 4 tensors [B, fusion_dim]

        scale_names = [
            "Scale 1 (56x56)",
            "Scale 2 (28x28)",
            "Scale 3 (14x14)",
            "Scale 4 (7x7)",
        ]

        cnn_means: List[float] = []
        vit_means: List[float] = []
        raw_gate_list: List[np.ndarray] = []
        raw_vit_list: List[np.ndarray] = []

        for g in gate_weights:
            # g shape: [B, fusion_dim]
            cnn_w = g.mean().item()
            vit_w = (1.0 - g).mean().item()
            cnn_means.append(float(cnn_w))
            vit_means.append(float(vit_w))

            g_np = g.detach().cpu().numpy()
            v_np = (1.0 - g).detach().cpu().numpy()

            if is_single_image:
                g_np = g_np.squeeze(0)  # [fusion_dim]
                v_np = v_np.squeeze(0)

            raw_gate_list.append(g_np)
            raw_vit_list.append(v_np)

        return FusionImportanceResult({
            "scales": [1, 2, 3, 4],
            "scale_names": scale_names,
            "cnn_weights": cnn_means,
            "vit_weights": vit_means,
            "raw_gate_weights": raw_gate_list,
            "raw_cnn_weights": raw_gate_list,
            "raw_vit_weights": raw_vit_list,
        })

    finally:
        if was_training:
            model.train()
