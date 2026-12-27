"""Vision Transformer (Swin Transformer) backbone for extracting long-range contextual representations."""

from typing import List, Optional, Tuple, Union

import timm
import torch
import torch.nn as nn


class ViTBackbone(nn.Module):
    """Vision Transformer backbone wrapping timm Swin Transformer models.

    Extracts multi-scale contextual feature representations across shifted window hierarchies.
    Ensures all outputs conform to standard NCHW format regardless of timm version differences.
    """

    def __init__(
        self,
        model_name: str = "swin_tiny_patch4_window7_224",
        pretrained: bool = True,
        out_indices: Tuple[int, ...] = (0, 1, 2, 3),
        **kwargs,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.out_indices = tuple(out_indices)

        self.model = timm.create_model(
            self.model_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=self.out_indices,
            **kwargs,
        )

        # Dynamic channel counts per stage directly from timm feature_info
        self.out_channels: List[int] = list(self.model.feature_info.channels())

        # Empirically probe native output format once at initialization
        self.needs_permute = False
        with torch.no_grad():
            probe_sz = int(kwargs.get("img_size", 224))
            dummy = torch.zeros(1, 3, probe_sz, probe_sz)
            dummy_out = self.model(dummy)
            first_feat = dummy_out[0]
            expected_c0 = self.out_channels[0]

            if first_feat.ndim == 4:
                if first_feat.shape[1] == expected_c0:
                    self.needs_permute = False  # Native NCHW
                elif first_feat.shape[-1] == expected_c0:
                    self.needs_permute = True   # Native NHWC -> requires permute(0, 3, 1, 2)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Extract multi-scale feature maps, returning all stages strictly in NCHW format.

        Args:
            x: Input tensor of shape [B, 3, H, W]

        Returns:
            List of 4 feature maps [F1, F2, F3, F4] with shape [B, C_i, H_i, W_i]
        """
        features = self.model(x)
        out: List[torch.Tensor] = []

        for f in features:
            if self.needs_permute and f.ndim == 4:
                # Convert NHWC [B, H, W, C] -> NCHW [B, C, H, W]
                f = f.permute(0, 3, 1, 2).contiguous()
            out.append(f)

        return out
