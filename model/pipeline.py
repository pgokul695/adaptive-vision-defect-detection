"""Stage 2 Category-Conditioned Anomaly Localization Pipeline Model."""

from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from model.fusion.adaptive_fusion import HierarchicalAdaptiveFusion
from model.heads.localization_head import LocalizationHead


class Stage2Model(nn.Module):
    """Stage 2 model combining HierarchicalAdaptiveFusion and LocalizationHead.

    Processes an input image through dual CNN + ViT backbones, learned per-scale adaptive
    gating, top-down FPN merge, and a localization decoder head. Returns both pixel-level
    anomaly maps and an image-level anomaly score.
    """

    def __init__(
        self,
        fusion_module: Optional[HierarchicalAdaptiveFusion] = None,
        localization_head: Optional[LocalizationHead] = None,
        config: Optional[Any] = None,
    ) -> None:
        super().__init__()

        if fusion_module is not None:
            self.fusion = fusion_module
        else:
            self.fusion = HierarchicalAdaptiveFusion.from_config(config=config, pretrained=True)

        if localization_head is not None:
            self.head = localization_head
        else:
            fusion_dim = getattr(self.fusion, "fusion_dim", 256)
            img_size = config.get("dataset", {}).get("image_size", 224) if isinstance(config, dict) else 224
            topk_ratio = config.get("head", {}).get("topk_score_ratio", 0.01) if isinstance(config, dict) else 0.01

            self.head = LocalizationHead(
                fusion_dim=fusion_dim,
                image_size=img_size,
                topk_score_ratio=topk_ratio,
            )

    @classmethod
    def from_config(cls, config: Any) -> "Stage2Model":
        """Factory method constructing Stage2Model directly from configuration dict."""
        return cls(config=config)

    def freeze_backbones(self) -> None:
        """Freeze both CNN and ViT backbone weights (warmup phase).

        Leaves projection layers, adaptive gating MLPs, FPN convolutions, and localization head trainable.
        """
        for param in self.fusion.cnn_backbone.parameters():
            param.requires_grad = False
        for param in self.fusion.vit_backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbones(self) -> None:
        """Unfreeze both CNN and ViT backbone weights for end-to-end fine-tuning."""
        for param in self.fusion.cnn_backbone.parameters():
            param.requires_grad = True
        for param in self.fusion.vit_backbone.parameters():
            param.requires_grad = True

    def are_backbones_frozen(self) -> bool:
        """Check if backbone weights are currently frozen."""
        cnn_frozen = not any(p.requires_grad for p in self.fusion.cnn_backbone.parameters())
        vit_frozen = not any(p.requires_grad for p in self.fusion.vit_backbone.parameters())
        return cnn_frozen and vit_frozen

    def forward(self, x: torch.Tensor) -> Dict[str, Any]:
        """Execute Stage 2 anomaly localization forward pass.

        Args:
            x: Input inspection image tensor of shape [B, 3, H, W]

        Returns:
            Dict containing:
              - 'anomaly_map': Predicted pixel anomaly map [B, 1, H, W]
              - 'anomaly_score': Image-level anomaly score [B]
              - 'gate_weights': List of per-scale gate weight tensors [alpha1..4]
              - 'cnn_features': Raw CNN feature maps [C1..4] (for Grad-CAM)
              - 'vit_features': Raw ViT feature maps [V1..4] (for Attention Rollout)
        """
        fusion_out = self.fusion(x)
        pyramid = fusion_out["pyramid"]

        anomaly_map, anomaly_score = self.head(pyramid)

        return {
            "anomaly_map": anomaly_map,
            "anomaly_score": anomaly_score,
            "gate_weights": fusion_out["gate_weights"],
            "cnn_features": fusion_out["cnn_features"],
            "vit_features": fusion_out["vit_features"],
        }
