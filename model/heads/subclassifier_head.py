"""Defect-type Sub-Classifier Head & Composed Model for Stage 3."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

# Add repository root to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent

from model.fusion.adaptive_fusion import HierarchicalAdaptiveFusion


class SubClassifierHead(nn.Module):
    """Classification head operating on the 4-level feature pyramid from HierarchicalAdaptiveFusion.

    Global-average-pools each pyramid level, concatenates across scales (4 * fusion_dim),
    and projects through a lightweight MLP down to class logits.
    """

    def __init__(
        self,
        in_dim: int = 1024,
        hidden_dim: int = 256,
        num_classes: int = 3,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.num_classes = num_classes

        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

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
        for level_feat in pyramid:
            # Global Average Pooling per scale: [B, C, H, W] -> [B, C]
            gap = F.adaptive_avg_pool2d(level_feat, (1, 1)).flatten(1)
            pooled_features.append(gap)

        # Concatenate multi-scale representations: [B, 4 * fusion_dim]
        concat_feat = torch.cat(pooled_features, dim=1)

        logits = self.mlp(concat_feat)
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
        hidden_dim: int = 256,
        dropout: float = 0.2,
    ) -> "SubClassifierModel":
        """Instantiate SubClassifierModel and load fusion weights from Stage 2 checkpoint."""
        checkpoint_path = Path(checkpoint_path).resolve()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        # Instantiate HierarchicalAdaptiveFusion from config
        fusion = HierarchicalAdaptiveFusion.from_config(config)

        # Load weights from checkpoint
        ckpt = torch.load(str(checkpoint_path), map_location="cpu")
        state_dict = ckpt.get("model_state_dict", ckpt)

        # Extract 'fusion.' keys
        fusion_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith("fusion."):
                fusion_state_dict[k[len("fusion.") :]] = v

        if not fusion_state_dict:
            # Fallback: maybe state_dict is already just fusion
            fusion_state_dict = state_dict

        missing, unexpected = fusion.load_state_dict(fusion_state_dict, strict=False)
        print(f"Loaded fusion module from {checkpoint_path.name} (missing={len(missing)}, unexpected={len(unexpected)}).")

        fusion_dim = getattr(fusion, "fusion_dim", 256)
        in_dim = 4 * fusion_dim

        head = SubClassifierHead(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            dropout=dropout,
        )

        freeze_fusion = config.get("subclassifier", {}).get("freeze_fusion", True)
        return cls(fusion=fusion, head=head, freeze_fusion=freeze_fusion)
