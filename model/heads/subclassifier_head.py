"""Defect-type Sub-Classifier Head & Composed Model for Stage 3."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

# Add repository root to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent

from model.fusion.adaptive_fusion import HierarchicalAdaptiveFusion

LEVEL_INDEX_MAP = {"P1": 0, "P2": 1, "P3": 2, "P4": 3}


class SubClassifierHead(nn.Module):
    """Classification head operating on selected feature pyramid levels from HierarchicalAdaptiveFusion.

    Supports:
    - feature_levels: e.g. ["P1", "P2"] or ["P1", "P2", "P3", "P4"].
    - head_variant: "linear" (single linear projection) vs "mlp" (2-layer non-linear MLP with LayerNorm).
    """

    def __init__(
        self,
        in_dim: Optional[int] = None,
        fusion_dim: int = 256,
        feature_levels: Optional[List[str]] = None,
        head_variant: str = "mlp",
        hidden_dim: int = 256,
        num_classes: int = 3,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.feature_levels = feature_levels or ["P1", "P2", "P3", "P4"]
        self.level_indices = [LEVEL_INDEX_MAP[lvl] for lvl in self.feature_levels if lvl in LEVEL_INDEX_MAP]
        if not self.level_indices:
            raise ValueError(f"No valid feature levels in {feature_levels}. Valid keys: {list(LEVEL_INDEX_MAP.keys())}")

        self.head_variant = head_variant.lower()
        self.fusion_dim = fusion_dim
        calculated_in_dim = len(self.level_indices) * fusion_dim
        self.in_dim = in_dim if in_dim is not None else calculated_in_dim
        self.num_classes = num_classes

        if self.head_variant == "linear":
            self.classifier = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(self.in_dim, num_classes),
            )
        elif self.head_variant == "mlp":
            self.classifier = nn.Sequential(
                nn.Linear(self.in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(64, num_classes),
            )
        else:
            raise ValueError(f"Unknown head_variant: '{head_variant}'. Expected 'linear' or 'mlp'.")

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, pyramid: List[torch.Tensor]) -> torch.Tensor:
        """Forward pass over feature pyramid.

        Args:
            pyramid: List of 4 feature maps [P1, P2, P3, P4] from adaptive fusion,
                     each of shape [B, fusion_dim, H_i, W_i].

        Returns:
            Logits of shape [B, num_classes].
        """
        pooled_features: List[torch.Tensor] = []
        for idx in self.level_indices:
            level_feat = pyramid[idx]
            # Global Average Pooling per scale: [B, C, H, W] -> [B, C]
            gap = F.adaptive_avg_pool2d(level_feat, (1, 1)).flatten(1)
            pooled_features.append(gap)

        # Concatenate selected multi-scale representations: [B, len(feature_levels) * fusion_dim]
        concat_feat = torch.cat(pooled_features, dim=1)
        logits = self.classifier(concat_feat)
        return logits


class SubClassifierModel(nn.Module):
    """Composed Stage 3 module: Frozen HierarchicalAdaptiveFusion + SubClassifierHead."""

    def __init__(
        self,
        fusion: HierarchicalAdaptiveFusion,
        head: SubClassifierHead,
        freeze_fusion: bool = True,
    ) -> None:
        super().__init__()
        self.fusion = fusion
        self.head = head
        self.freeze_fusion = freeze_fusion

        if freeze_fusion:
            self.freeze_fusion_backbone()

    def freeze_fusion_backbone(self) -> None:
        """Strictly freeze all parameters in HierarchicalAdaptiveFusion."""
        for param in self.fusion.parameters():
            param.requires_grad = False
        self.fusion.eval()

    def train(self, mode: bool = True) -> "SubClassifierModel":
        """Set training mode for head while keeping fusion backbone frozen if configured."""
        super().train(mode)
        if self.freeze_fusion:
            self.fusion.eval()
        return self

    def forward(self, crop: torch.Tensor) -> torch.Tensor:
        """Forward crop through frozen fusion module then classification head.

        Args:
            crop: Normalized image tensor of shape [B, 3, H, W].

        Returns:
            Class logits of shape [B, num_classes].
        """
        if self.freeze_fusion:
            with torch.no_grad():
                fusion_out = self.fusion(crop)
                pyramid = fusion_out["pyramid"]
        else:
            fusion_out = self.fusion(crop)
            pyramid = fusion_out["pyramid"]

        logits = self.head(pyramid)
        return logits

    @classmethod
    def from_stage2_checkpoint(
        cls,
        checkpoint_path: Union[str, Path],
        num_classes: int,
        config: dict,
        feature_levels: Optional[List[str]] = None,
        head_variant: str = "mlp",
        hidden_dim: int = 256,
        dropout: float = 0.2,
    ) -> "SubClassifierModel":
        """Instantiate SubClassifierModel and load fusion weights from Stage 2 checkpoint."""
        checkpoint_path = Path(checkpoint_path).resolve()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        fusion = HierarchicalAdaptiveFusion.from_config(config)

        ckpt = torch.load(str(checkpoint_path), map_location="cpu")
        state_dict = ckpt.get("model_state_dict", ckpt)

        fusion_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith("fusion."):
                fusion_state_dict[k[len("fusion.") :]] = v

        if not fusion_state_dict:
            fusion_state_dict = state_dict

        missing, unexpected = fusion.load_state_dict(fusion_state_dict, strict=False)
        fusion_dim = getattr(fusion, "fusion_dim", 256)

        head = SubClassifierHead(
            fusion_dim=fusion_dim,
            feature_levels=feature_levels,
            head_variant=head_variant,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            dropout=dropout,
        )

        freeze_fusion = config.get("subclassifier", {}).get("freeze_fusion", True)
        return cls(fusion=fusion, head=head, freeze_fusion=freeze_fusion)
