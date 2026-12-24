"""Pixel-level anomaly localization head and derived image-level score."""

from typing import Any, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class LocalizationHead(nn.Module):
    """Localization decoder head decoding multi-scale feature pyramid maps into an anomaly map.

    Aggregates multi-scale pyramid features [P1, P2, P3, P4], fuses them at P1's spatial scale,
    and upsamples back to the input image resolution through a convolutional decoder.
    Derives an image-level anomaly score from the top-k% highest anomaly pixels.
    """

    def __init__(
        self,
        fusion_dim: int = 256,
        image_size: int = 224,
        topk_score_ratio: float = 0.01,
        decoder_channels: Tuple[int, int] = (128, 64),
    ) -> None:
        super().__init__()
        self.fusion_dim = fusion_dim
        self.image_size = image_size
        self.topk_score_ratio = float(topk_score_ratio)

        # 1. 1x1 bottleneck fusing concatenated multi-scale pyramid features (4 * fusion_dim -> fusion_dim)
        self.bottleneck = nn.Sequential(
            nn.Conv2d(4 * fusion_dim, fusion_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(fusion_dim),
            nn.ReLU(inplace=True),
        )

        # 2. Convolutional decoder upsampling from 56x56 -> 112x112 -> 224x224
        c1, c2 = decoder_channels
        self.block1 = nn.Sequential(
            nn.Conv2d(fusion_dim, c1, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
        )

        # 3. Final 1x1 projection to single-channel anomaly map + Sigmoid
        self.final_conv = nn.Sequential(
            nn.Conv2d(c2, 1, kernel_size=1),
            nn.Sigmoid(),
        )
        # Initialize bias to -2.5 to reflect background pixel dominance at start (RetinaNet standard)
        nn.init.constant_(self.final_conv[0].bias, -2.5)

    def forward(self, pyramid: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Decode pyramid feature maps into a pixel anomaly map and image-level score.

        Args:
            pyramid: List of 4 feature maps [P1, P2, P3, P4] from largest (56x56) to smallest (7x7).

        Returns:
            Tuple of:
              - anomaly_map: Tensor of shape [B, 1, image_size, image_size] in [0, 1]
              - anomaly_score: Tensor of shape [B] representing image anomaly probability
        """
        assert len(pyramid) == 4, f"Expected 4 pyramid feature maps, got {len(pyramid)}"

        P1, P2, P3, P4 = pyramid
        target_size = P1.shape[-2:]  # (56, 56)

        # Bilinear upsample P2, P3, P4 to P1's spatial resolution
        P2_up = F.interpolate(P2, size=target_size, mode="bilinear", align_corners=False)
        P3_up = F.interpolate(P3, size=target_size, mode="bilinear", align_corners=False)
        P4_up = F.interpolate(P4, size=target_size, mode="bilinear", align_corners=False)

        # Concatenate along channel dimension: [B, 4 * fusion_dim, 56, 56]
        fused_scales = torch.cat([P1, P2_up, P3_up, P4_up], dim=1)
        x = self.bottleneck(fused_scales)  # [B, fusion_dim, 56, 56]

        # Decoder block 1: 56x56 -> 112x112
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.block1(x)  # [B, 128, 112, 112]

        # Decoder block 2: 112x112 -> 224x224
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.block2(x)  # [B, 64, 224, 224]

        # Raw logits + Sigmoid probability map
        logits = self.final_conv[0](x)
        anomaly_map = self.final_conv[1](logits)  # [B, 1, 224, 224]
        self._last_logits = logits

        # Derive image-level anomaly score from top-k% highest anomaly pixels
        B, _, H, W = anomaly_map.shape
        num_pixels = H * W
        k = max(1, int(num_pixels * self.topk_score_ratio))

        flat_map = anomaly_map.view(B, num_pixels)
        topk_vals, _ = torch.topk(flat_map, k=k, dim=1)
        anomaly_score = topk_vals.mean(dim=1)  # [B]

        return anomaly_map, anomaly_score
