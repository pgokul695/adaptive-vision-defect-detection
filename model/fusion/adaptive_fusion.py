"""Hierarchical adaptive fusion combining CNN local texture and Swin Transformer global context."""

from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.backbones.cnn_backbone import CNNBackbone
from model.backbones.vit_backbone import ViTBackbone


class ScaleProjection(nn.Module):
    """1x1 convolution projecting a backbone stage's channels to a shared fusion dimension."""

    def __init__(self, in_channels: int, fusion_dim: int = 256) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.fusion_dim = fusion_dim

        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, fusion_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(fusion_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class AdaptiveGate(nn.Module):
    """Learned channel-wise dynamic gating module per feature scale.

    Computes a gate vector alpha in [0, 1] conditioned on global average pooled
    representations from both CNN and ViT branches:
      fused = alpha * cnn_proj + (1 - alpha) * vit_proj
    """

    def __init__(self, fusion_dim: int = 256, hidden_dim: int = 128) -> None:
        super().__init__()
        self.fusion_dim = fusion_dim
        self.hidden_dim = hidden_dim

        self.mlp = nn.Sequential(
            nn.Linear(2 * fusion_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, fusion_dim),
            nn.Sigmoid(),
        )

    def forward(self, cnn_proj: torch.Tensor, vit_proj: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute per-scale adaptive fusion and gating weight.

        Args:
            cnn_proj: Projected CNN feature map of shape [B, fusion_dim, H, W]
            vit_proj: Projected ViT feature map of shape [B, fusion_dim, H, W]

        Returns:
            Tuple of:
              - fused: Fused feature map of shape [B, fusion_dim, H, W]
              - alpha: Gate weight tensor of shape [B, fusion_dim]
        """
        # Global average pool both branches to [B, fusion_dim]
        gap_cnn = F.adaptive_avg_pool2d(cnn_proj, (1, 1)).flatten(1)
        gap_vit = F.adaptive_avg_pool2d(vit_proj, (1, 1)).flatten(1)

        cat = torch.cat([gap_cnn, gap_vit], dim=1)  # [B, 2 * fusion_dim]
        alpha = self.mlp(cat)  # [B, fusion_dim], guaranteed in [0, 1] via Sigmoid

        alpha_expanded = alpha.unsqueeze(-1).unsqueeze(-1)  # [B, fusion_dim, 1, 1]
        fused = alpha_expanded * cnn_proj + (1.0 - alpha_expanded) * vit_proj

        return fused, alpha


class FPNMerge(nn.Module):
    """Top-down Feature Pyramid Network (FPN) merge across the 4 fused scales.

    Merges from smallest spatial resolution down to largest, applying nearest-neighbor
    upsampling, elementwise addition, and a 3x3 smoothing convolution at each level.
    """

    def __init__(self, fusion_dim: int = 256) -> None:
        super().__init__()
        self.fusion_dim = fusion_dim

        # 4 smoothing convolutions (one per scale level)
        self.smooth = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(fusion_dim, fusion_dim, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(fusion_dim),
                nn.ReLU(inplace=True),
            )
            for _ in range(4)
        ])

    def forward(self, fused_maps: List[torch.Tensor]) -> List[torch.Tensor]:
        """Execute top-down FPN merge.

        Args:
            fused_maps: List of 4 fused tensors [F0, F1, F2, F3] from largest to smallest spatial scale.

        Returns:
            List of 4 refined feature maps [P1, P2, P3, P4] at original resolutions.
        """
        assert len(fused_maps) == 4, f"Expected 4 fused feature maps, got {len(fused_maps)}"

        # Deepest/smallest scale (index 3)
        P4 = self.smooth[3](fused_maps[3])

        # Stage 2 (index 2)
        up3 = F.interpolate(fused_maps[3], size=fused_maps[2].shape[-2:], mode="nearest")
        merged2 = fused_maps[2] + up3
        P3 = self.smooth[2](merged2)

        # Stage 1 (index 1)
        up2 = F.interpolate(merged2, size=fused_maps[1].shape[-2:], mode="nearest")
        merged1 = fused_maps[1] + up2
        P2 = self.smooth[1](merged1)

        # Shallowest/largest scale (index 0)
        up1 = F.interpolate(merged1, size=fused_maps[0].shape[-2:], mode="nearest")
        merged0 = fused_maps[0] + up1
        P1 = self.smooth[0](merged0)

        # Return list [P1, P2, P3, P4] corresponding to scales 0 to 3
        return [P1, P2, P3, P4]


class HierarchicalAdaptiveFusion(nn.Module):
    """End-to-end hierarchical adaptive fusion architecture combining CNN and ViT.

    Composes:
      - CNNBackbone (local texture extraction)
      - ViTBackbone (global context extraction)
      - 4x ScaleProjection pairs (one CNN + one ViT per stage)
      - 4x AdaptiveGate (learned dynamic gate per stage)
      - FPNMerge (top-down multi-scale feature refinement)
    """

    def __init__(
        self,
        cnn_backbone_name: str = "resnet50",
        vit_backbone_name: str = "swin_tiny_patch4_window7_224",
        fusion_dim: int = 256,
        gate_hidden_dim: int = 128,
        pretrained: bool = True,
        config: Optional[Any] = None,
    ) -> None:
        super().__init__()

        # Resolve parameters from config if provided
        if config is not None:
            fusion_cfg = config.get("model", {}).get("fusion", {}) if isinstance(config, dict) else {}
            if not fusion_cfg and isinstance(config, dict):
                fusion_cfg = config.get("fusion", {})

            fusion_dim = fusion_cfg.get("fusion_dim", fusion_dim)
            cnn_backbone_name = fusion_cfg.get("cnn_backbone", cnn_backbone_name)
            vit_backbone_name = fusion_cfg.get("vit_backbone", vit_backbone_name)
            gate_hidden_dim = fusion_cfg.get("gate_hidden_dim", gate_hidden_dim)

        self.fusion_dim = fusion_dim
        self.gate_hidden_dim = gate_hidden_dim

        # 1. Dual backbones
        self.cnn_backbone = CNNBackbone(model_name=cnn_backbone_name, pretrained=pretrained)
        self.vit_backbone = ViTBackbone(model_name=vit_backbone_name, pretrained=pretrained)

        self.cnn_channels: List[int] = self.cnn_backbone.out_channels
        self.vit_channels: List[int] = self.vit_backbone.out_channels

        assert len(self.cnn_channels) == 4, f"CNN must yield 4 stages, got {len(self.cnn_channels)}"
        assert len(self.vit_channels) == 4, f"ViT must yield 4 stages, got {len(self.vit_channels)}"

        # 2. Scale projections (8 total: 4 CNN + 4 ViT)
        self.cnn_projections = nn.ModuleList([
            ScaleProjection(in_channels=c, fusion_dim=self.fusion_dim)
            for c in self.cnn_channels
        ])
        self.vit_projections = nn.ModuleList([
            ScaleProjection(in_channels=c, fusion_dim=self.fusion_dim)
            for c in self.vit_channels
        ])

        # 3. Learned adaptive gates (1 per scale)
        self.gates = nn.ModuleList([
            AdaptiveGate(fusion_dim=self.fusion_dim, hidden_dim=self.gate_hidden_dim)
            for _ in range(4)
        ])

        # 4. Top-down FPN merge
        self.fpn_merge = FPNMerge(fusion_dim=self.fusion_dim)

    @classmethod
    def from_config(cls, config: Any, pretrained: bool = True) -> "HierarchicalAdaptiveFusion":
        """Instantiate directly from configuration dictionary or yaml object."""
        return cls(config=config, pretrained=pretrained)

    def forward(self, x: torch.Tensor) -> Dict[str, Any]:
        """Execute full hierarchical adaptive fusion.

        Args:
            x: Input image tensor of shape [B, 3, H, W]

        Returns:
            Dict containing:
              - 'pyramid': list of 4 refined feature maps [P1, P2, P3, P4]
              - 'gate_weights': list of 4 gate weight vectors [alpha1, alpha2, alpha3, alpha4]
              - 'cnn_features': raw CNN feature maps [C1, C2, C3, C4] (for Grad-CAM)
              - 'vit_features': raw ViT feature maps [V1, V2, V3, V4] (for Attention Rollout)
        """
        # Step 1: Extract multi-scale representations from both branches
        cnn_features = self.cnn_backbone(x)
        vit_features = self.vit_backbone(x)

        fused_maps: List[torch.Tensor] = []
        gate_weights: List[torch.Tensor] = []

        # Step 2: Per-scale projection and adaptive gating
        for i in range(4):
            cnn_proj = self.cnn_projections[i](cnn_features[i])
            vit_proj = self.vit_projections[i](vit_features[i])

            fused_i, alpha_i = self.gates[i](cnn_proj, vit_proj)
            fused_maps.append(fused_i)
            gate_weights.append(alpha_i)

        # Step 3: Top-down FPN merge
        pyramid = self.fpn_merge(fused_maps)

        return {
            "pyramid": pyramid,
            "gate_weights": gate_weights,
            "cnn_features": cnn_features,
            "vit_features": vit_features,
        }
