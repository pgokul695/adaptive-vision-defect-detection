"""Phase 6I: Training-only local branch-reliability target and auxiliary loss."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from typing import Tuple


def compute_reliability_target_28x28(
    d_cnn_cor: torch.Tensor,
    d_swin_cor: torch.Tensor,
    d_cnn_cln: torch.Tensor,
    d_swin_cln: torch.Tensor,
    sigma_cnn: float,
    sigma_swin: float,
    mask_448: torch.Tensor,
    tau: float = 1.0,
    eps: float = 1e-4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute soft CNN-vs-Swin preference target p* in (0,1) and reliability weight w >= 0 at 28x28.

    Args:
        d_cnn_cor, d_swin_cor: [28, 28] normalized scale-2 1-NN distances on corrupted image.
        d_cnn_cln, d_swin_cln: [28, 28] normalized scale-2 1-NN distances on clean counterpart.
        sigma_cnn, sigma_swin: training-normal std of clean scale-2 distances (for z-score parity).
        mask_448: [448, 448] binary synthetic mask (0.0 for clean images).
    Returns:
        p_star: [784] soft target (>0.5 favors CNN, <0.5 favors Swin).
        weight: [784] reliability weight (0.0 on normal patches where mask_28 == 0).
    """
    m28 = F.avg_pool2d(mask_448.float().unsqueeze(0).unsqueeze(0), kernel_size=16, stride=16).squeeze(0).squeeze(0)
    w_cov = torch.where(m28 > 0.0, torch.clamp(m28 * 4.0, min=0.25, max=1.0), torch.zeros_like(m28))

    z_cnn = (d_cnn_cor - d_cnn_cln) / (float(sigma_cnn) + eps)
    z_swin = (d_swin_cor - d_swin_cln) / (float(sigma_swin) + eps)
    delta_z = z_cnn - z_swin

    p_star = torch.sigmoid(delta_z / float(tau))
    u = torch.maximum(F.relu(z_cnn), F.relu(z_swin))
    w_useful = torch.clamp((u - 0.5) / 1.0, min=0.0, max=1.0)
    w_margin = torch.tanh(torch.abs(delta_z) / 0.5)
    weight = (w_cov * w_useful * w_margin).reshape(-1)
    return p_star.reshape(-1), weight


def reliability_aux_loss(alpha_p: torch.Tensor, p_star: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Weighted BCE between predicted spatial gate alpha_p [784] and soft reliability target p_star [784]."""
    w_sum = weight.sum()
    if float(w_sum.item()) <= 1e-8:
        return alpha_p.sum() * 0.0
    bce_per_patch = F.binary_cross_entropy(alpha_p.clamp(1e-6, 1.0 - 1e-6), p_star, reduction="none")
    return (weight * bce_per_patch).sum() / (w_sum + 1e-6)

