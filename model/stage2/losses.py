"""Numerically stable segmentation loss functions with explicit NaN/Inf detection."""

from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.losses import DiceLoss, FocalLoss


class NumericalStabilityError(FloatingPointError):
    """Raised when non-finite logits, probabilities, masks, or losses are encountered."""


class Stage2Loss(nn.Module):
    """Supports bce, focal, dice, bce_dice, and focal_dice in FP32 with fail-loud checks."""

    MODES = ("bce", "focal", "dice", "bce_dice", "focal_dice")

    def __init__(
        self,
        mode: str = "focal_dice",
        focal_weight: float = 1.0,
        dice_weight: float = 1.0,
        bce_weight: float = 1.0,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
    ) -> None:
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"Unknown loss mode '{mode}'. Expected {self.MODES}")
        self.mode = mode
        self.focal_weight = float(focal_weight)
        self.dice_weight = float(dice_weight)
        self.bce_weight = float(bce_weight)
        self.focal = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        self.dice = DiceLoss(smooth=1.0)

    def forward(
        self,
        pred_probs: torch.Tensor,
        target_mask: torch.Tensor,
        pred_logits: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        with torch.amp.autocast("cuda", enabled=False):
            p_raw = pred_probs.float()
            y_raw = target_mask.float()

            if not torch.isfinite(p_raw).all():
                raise NumericalStabilityError("Non-finite values detected in predicted anomaly_map.")
            if (p_raw < 0.0).any() or (p_raw > 1.0).any():
                raise NumericalStabilityError("Predicted anomaly_map probabilities outside [0, 1].")
            if not torch.isfinite(y_raw).all() or (y_raw < 0.0).any() or (y_raw > 1.0).any():
                raise NumericalStabilityError("Invalid target_mask values (must be finite and in [0, 1]).")

            if pred_logits is not None:
                logits_f = pred_logits.float()
                if not torch.isfinite(logits_f).all():
                    raise NumericalStabilityError("Non-finite values detected in raw anomaly_logits.")
                l_bce = F.binary_cross_entropy_with_logits(logits_f, y_raw)
            else:
                p_safe = torch.clamp(p_raw, 1e-6, 1.0 - 1e-6)
                l_bce = F.binary_cross_entropy(p_safe, y_raw)

            l_focal = self.focal(p_raw, y_raw)
            l_dice, dice_score = self.dice(p_raw, y_raw)

            if self.mode == "bce":
                total = self.bce_weight * l_bce
            elif self.mode == "focal":
                total = self.focal_weight * l_focal
            elif self.mode == "dice":
                total = self.dice_weight * l_dice
            elif self.mode == "bce_dice":
                total = self.bce_weight * l_bce + self.dice_weight * l_dice
            else:
                total = self.focal_weight * l_focal + self.dice_weight * l_dice

            if not torch.isfinite(total):
                raise NumericalStabilityError(f"Non-finite total loss computed under mode={self.mode}.")

        return total, {
            "total": float(total.item()),
            "focal": float(l_focal.item()),
            "dice": float(l_dice.item()),
            "bce": float(l_bce.item()),
            "dice_score": float(dice_score.item()),
        }
