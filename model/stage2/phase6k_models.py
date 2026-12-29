"""Phase 6K: Equal-capacity local vs aligned cross-scale context gates at scale 2."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


def extract_hier_ctx_28x28(dv1_56: torch.Tensor, dv3_14: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Map aligned scale-1 [56,56] and scale-3 [14,14] Swin distance maps onto 28x28 grid.

    Uses max_pool2d(2,2) alongside avg_pool2d(2,2) on scale 1 so thin 1-cell lines are never diluted.
    Returns:
        fine_ctx: [784, 2]
        coarse_ctx: [784, 2]
    """
    d1 = dv1_56.unsqueeze(0).unsqueeze(0)
    d1_max = torch.log1p(F.max_pool2d(d1, kernel_size=2, stride=2)).squeeze()
    d1_avg = torch.log1p(F.avg_pool2d(d1, kernel_size=2, stride=2)).squeeze()
    fine_ctx = torch.stack([d1_max, d1_avg], dim=-1).reshape(-1, 2)

    d3_up = F.interpolate(dv3_14.unsqueeze(0).unsqueeze(0), size=(28, 28), mode="bilinear", align_corners=False)
    d3_nbr = F.avg_pool2d(d3_up, kernel_size=3, stride=1, padding=1)
    coarse_ctx = torch.stack([torch.log1p(d3_up.squeeze()), torch.log1p(d3_nbr.squeeze())], dim=-1).reshape(-1, 2)
    return fine_ctx, coarse_ctx


def extract_local_ctx_28x28(dc2_min_28: torch.Tensor, dv2_min_28: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Equal-width (4-channel) strictly scale-2 local context at 28x28."""
    dc = dc2_min_28.unsqueeze(0).unsqueeze(0)
    dv = dv2_min_28.unsqueeze(0).unsqueeze(0)
    d_mean = 0.5 * (dc + dv)
    c1 = torch.log1p(F.max_pool2d(d_mean, kernel_size=3, stride=1, padding=1)).squeeze()
    c2 = torch.log1p(F.avg_pool2d(d_mean, kernel_size=3, stride=1, padding=1)).squeeze()
    c3 = torch.log1p(F.max_pool2d(dc, kernel_size=3, stride=1, padding=1)).squeeze()
    c4 = torch.log1p(F.max_pool2d(dv, kernel_size=3, stride=1, padding=1)).squeeze()
    part_a = torch.stack([c1, c2], dim=-1).reshape(-1, 2)
    part_b = torch.stack([c3, c4], dim=-1).reshape(-1, 2)
    return part_a, part_b


class Scale2ContextGateHead(nn.Module):
    """Scale-2 adaptive gate with 4 extra context channels (equal capacity for K_LOCAL and K_HIER)."""

    def __init__(self, c_cnn: int = 1024, c_swin: int = 384, ctx_dim: int = 4, hidden: int = 32) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(c_cnn + c_swin + 2 + ctx_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )
        self.margin = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))
        self.logit_scale = nn.Parameter(torch.tensor(2.0, dtype=torch.float32))

    def compute_alpha(
        self,
        qc: torch.Tensor,
        qv: torch.Tensor,
        dc_min: torch.Tensor,
        dv_min: torch.Tensor,
        ctx_a: torch.Tensor,
        ctx_b: torch.Tensor,
    ) -> torch.Tensor:
        qc_n = F.normalize(qc, p=2, dim=1)
        qv_n = F.normalize(qv, p=2, dim=1)
        ev = torch.stack([torch.log1p(dc_min), torch.log1p(dv_min)], dim=1)
        x = torch.cat([qc_n, qv_n, ev, ctx_a, ctx_b], dim=1)
        return self.mlp(x).squeeze(1)

    def fuse_scale2(
        self,
        dc_norm: torch.Tensor,
        dv_norm: torch.Tensor,
        alpha_p: torch.Tensor,
        hs: int,
        ws: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        d_joint = alpha_p.unsqueeze(1) * dc_norm + (1.0 - alpha_p.unsqueeze(1)) * dv_norm
        mins = d_joint.min(dim=1)
        return mins.values.view(1, 1, hs, ws), mins.indices.view(hs, ws)

