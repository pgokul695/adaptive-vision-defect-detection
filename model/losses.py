"""Loss functions for industrial anomaly segmentation and localization."""

from typing import Dict, Tuple

import torch
import torch.nn as nn


class FocalLoss(nn.Module):
    """Binary Focal Loss for pixel-level anomaly localization.

    Addresses extreme foreground-background class imbalance (nominal pixels >> defect pixels).
    Expects probability predictions in [0, 1] (post-sigmoid).
    """

    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        eps: float = 1e-7,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.eps = float(eps)
        self.reduction = reduction

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute binary focal loss.

        Args:
            pred: Predicted probabilities of shape [B, 1, H, W] in [0, 1]
            target: Ground-truth binary mask of shape [B, 1, H, W] in {0.0, 1.0}

        Returns:
            Scalar loss tensor
        """
        # Clamp for numerical stability
        p = torch.clamp(pred, self.eps, 1.0 - self.eps)
        y = target.float()

        p_t = p * y + (1.0 - p) * (1.0 - y)
        alpha_t = self.alpha * y + (1.0 - self.alpha) * (1.0 - y)
        focal_weight = alpha_t * torch.pow(1.0 - p_t, self.gamma)

        loss = -focal_weight * torch.log(p_t)

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class DiceLoss(nn.Module):
    """Soft Dice Loss for binary segmentation masks."""

    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.smooth = float(smooth)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute soft Dice loss and raw Dice score.

        Args:
            pred: Predicted probabilities of shape [B, 1, H, W] in [0, 1]
            target: Ground-truth binary mask of shape [B, 1, H, W] in {0.0, 1.0}

        Returns:
            Tuple of (dice_loss, dice_score)
        """
        pred_flat = pred.view(pred.size(0), -1)
        target_flat = target.view(target.size(0), -1).float()

        intersection = (pred_flat * target_flat).sum(dim=1)
        cardinality = pred_flat.sum(dim=1) + target_flat.sum(dim=1)

        dice_score = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        dice_loss = 1.0 - dice_score

        return dice_loss.mean(), dice_score.mean()


class SegmentationLoss(nn.Module):
    """Compound segmentation loss combining Binary Focal Loss and Soft Dice Loss."""

    def __init__(
        self,
        focal_weight: float = 1.0,
        dice_weight: float = 1.0,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
    ) -> None:
        super().__init__()
        self.focal_weight = float(focal_weight)
        self.dice_weight = float(dice_weight)

        self.focal_loss = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        self.dice_loss = DiceLoss(smooth=1.0)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute total segmentation loss and individual metric breakdown.

        Args:
            pred: Predicted anomaly map [B, 1, H, W]
            target: Binary mask [B, 1, H, W]

        Returns:
            Tuple of:
              - total_loss (torch.Tensor)
              - metrics dict: {"focal": float, "dice": float, "dice_score": float}
        """
        l_focal = self.focal_loss(pred, target)
        l_dice, dice_score = self.dice_loss(pred, target)

        total_loss = self.focal_weight * l_focal + self.dice_weight * l_dice

        metrics = {
            "focal": l_focal.item(),
            "dice": l_dice.item(),
            "dice_score": dice_score.item(),
        }

        return total_loss, metrics
