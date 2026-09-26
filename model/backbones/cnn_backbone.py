"""CNN backbone for extracting fine-grained local surface texture representations."""

from typing import List, Optional, Tuple, Union

import timm
import torch
import torch.nn as nn


class CNNBackbone(nn.Module):
    """Convolutional neural network backbone wrapping timm models.

    Extracts multi-scale hierarchical feature maps capturing fine-grained local textures.
    """

    def __init__(
        self,
        model_name: str = "resnet50",
        pretrained: bool = True,
        out_indices: Tuple[int, ...] = (1, 2, 3, 4),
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

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Extract multi-scale feature maps in NCHW format.

        Args:
            x: Input tensor of shape [B, 3, H, W]

        Returns:
            List of 4 feature maps [F1, F2, F3, F4] with shape [B, C_i, H_i, W_i]
        """
        features = self.model(x)
        # Ensure output is a list of tensors in NCHW format
        return list(features)
