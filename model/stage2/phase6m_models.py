"""Phase 6M: Local CNN-Swin cross-attention (scale-2 Swin query -> 4x4 scale-1 CNN keys/values)."""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


def extract_4x4_cnn1_windows(cf1_56: torch.Tensor, need_coords: bool = True) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Extract aligned 4x4 neighborhoods on 56x56 scale-1 CNN features for each 28x28 scale-2 cell.

    Exact center mapping: scale-2 cell (y2, x2) maps to 2x2 block [2*y2..2*y2+1, 2*x2..2*x2+1],
    centered at (2*y2 + 0.5, 2*x2 + 0.5). The 4x4 window spans [2*y2 - 1 .. 2*y2 + 2]
    via F.unfold(kernel_size=4, stride=2, padding=1).
    """
    if cf1_56.dim() == 3:
        cf1_56 = cf1_56.unsqueeze(0)
    c1 = cf1_56.shape[1]
    unf = F.unfold(cf1_56, kernel_size=4, stride=2, padding=1)  # [1, C1*16, 784]
    tokens = unf.squeeze(0).view(c1, 16, 784).permute(2, 1, 0).contiguous()

    ones = torch.ones((1, 1, 56, 56), dtype=torch.float32, device=cf1_56.device)
    valid_mask = F.unfold(ones, kernel_size=4, stride=2, padding=1).squeeze(0).t() > 0.5  # [784, 16]
    if not need_coords:
        return tokens, valid_mask, None

    ys = torch.arange(56, dtype=torch.float32, device=cf1_56.device).view(1, 1, 56, 1).expand(1, 1, 56, 56)
    xs = torch.arange(56, dtype=torch.float32, device=cf1_56.device).view(1, 1, 1, 56).expand(1, 1, 56, 56)
    uy = F.unfold(ys, kernel_size=4, stride=2, padding=1).squeeze(0).t()
    ux = F.unfold(xs, kernel_size=4, stride=2, padding=1).squeeze(0).t()
    uy = torch.where(valid_mask, uy, torch.full_like(uy, -1.0))
    ux = torch.where(valid_mask, ux, torch.full_like(ux, -1.0))
    coords = torch.stack([uy, ux], dim=-1).to(torch.int16)
    return tokens, valid_mask, coords


def extract_coarse_ctx_28x28(dv3_14: torch.Tensor) -> torch.Tensor:
    """Preserved 2-channel coarse context from scale 3 (14x14 -> 28x28)."""
    d3_up = F.interpolate(dv3_14.unsqueeze(0).unsqueeze(0), size=(28, 28), mode="bilinear", align_corners=False)
    d3_nbr = F.avg_pool2d(d3_up, kernel_size=3, stride=1, padding=1)
    return torch.stack([torch.log1p(d3_up.squeeze()), torch.log1p(d3_nbr.squeeze())], dim=-1).reshape(-1, 2)


class LocalCrossAttnScale2Head(nn.Module):
    """Scale-2 branch gate with local 4x4 fine CNN-Swin cross-attention (or uniform pooling)."""

    def __init__(
        self,
        mode: str,
        c_cnn: int = 1024,
        c_swin: int = 384,
        c_fine_cnn: int = 512,
        d_proj: int = 32,
        hidden: int = 32,
    ) -> None:
        super().__init__()
        assert mode in ("pool", "attn")
        self.mode = mode
        self.d_proj = d_proj
        self.v_proj = nn.Linear(c_fine_cnn, d_proj)
        if mode == "attn":
            self.q_proj = nn.Linear(c_swin, d_proj)
            self.k_proj = nn.Linear(c_fine_cnn, d_proj)
        self.mlp = nn.Sequential(
            nn.Linear(c_cnn + c_swin + 2 + d_proj + 2, hidden),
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
        fine_tokens: torch.Tensor,
        valid_mask: torch.Tensor,
        coarse_ctx: torch.Tensor,
        override_attn: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (alpha_p [784], attn_weights [784, 16])."""
        qc_n = F.normalize(qc, p=2, dim=1)
        qv_n = F.normalize(qv, p=2, dim=1)
        ft_n = F.normalize(fine_tokens, p=2, dim=-1)
        v = self.v_proj(ft_n)  # [784, 16, 32]

        if override_attn is not None:
            attn = torch.where(valid_mask, override_attn, torch.zeros_like(override_attn))
            attn = attn / (attn.sum(dim=-1, keepdim=True) + 1e-8)
        elif self.mode == "pool":
            vm_f = valid_mask.float()
            attn = vm_f / vm_f.sum(dim=-1, keepdim=True)
        else:
            q = self.q_proj(qv_n)  # [784, 32]
            k = self.k_proj(ft_n)  # [784, 16, 32]
            logits = torch.bmm(q.unsqueeze(1), k.transpose(1, 2)).squeeze(1) / math.sqrt(float(self.d_proj))
            logits = logits.masked_fill(~valid_mask, -1e9)
            attn = torch.softmax(logits, dim=-1)
            attn = torch.where(valid_mask, attn, torch.zeros_like(attn))

        f_att = torch.bmm(attn.unsqueeze(1), v).squeeze(1)  # [784, 32]
        ev = torch.stack([torch.log1p(dc_min), torch.log1p(dv_min)], dim=1)
        x = torch.cat([qc_n, qv_n, ev, f_att, coarse_ctx], dim=1)
        return self.mlp(x).squeeze(1), attn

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

