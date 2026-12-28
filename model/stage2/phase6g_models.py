"""Phase 6G: Controlled scale-2 adaptive fusion at 448x448 with B_16384 paired normal banks."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Dict, List, Optional, Tuple


class PerPatchScale2Gate(nn.Module):
    """Spatial patch-level gate alpha_2(y, x) in (0, 1) from local CNN/Swin descriptors + min-dists."""

    def __init__(self, c_cnn: int = 1024, c_swin: int = 384, hidden: int = 32) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(c_cnn + c_swin + 2, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        q_cnn: torch.Tensor,
        q_swin: torch.Tensor,
        d_cnn_min: torch.Tensor,
        d_swin_min: torch.Tensor,
    ) -> torch.Tensor:
        qc_n = F.normalize(q_cnn, p=2, dim=1)
        qv_n = F.normalize(q_swin, p=2, dim=1)
        ev = torch.stack([torch.log1p(d_cnn_min), torch.log1p(d_swin_min)], dim=1)
        x = torch.cat([qc_n, qv_n, ev], dim=1)
        return self.mlp(x).squeeze(1)


class Scale2AdaptiveHead(nn.Module):
    """Learnable head for scale 2 only (either static scalar or spatial PerPatchScale2Gate)."""

    def __init__(self, mode: str, c_cnn: int = 1024, c_swin: int = 384, hidden: int = 32) -> None:
        super().__init__()
        assert mode in ("static", "adaptive")
        self.mode = mode
        if mode == "static":
            self.static_logit = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        else:
            self.gate = PerPatchScale2Gate(c_cnn=c_cnn, c_swin=c_swin, hidden=hidden)
        self.margin = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))
        self.logit_scale = nn.Parameter(torch.tensor(2.0, dtype=torch.float32))

    def compute_alpha(
        self,
        qc: torch.Tensor,
        qv: torch.Tensor,
        dc_min: torch.Tensor,
        dv_min: torch.Tensor,
    ) -> torch.Tensor:
        p = qc.shape[0]
        if self.mode == "static":
            return torch.sigmoid(self.static_logit).expand(p)
        return self.gate(qc, qv, dc_min, dv_min)

    def fuse_scale2(
        self,
        dc_norm: torch.Tensor,
        dv_norm: torch.Tensor,
        alpha_p: torch.Tensor,
        hs: int,
        ws: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Minimize alpha * dc_norm + (1 - alpha) * dv_norm over the SAME paired reference index."""
        d_joint = alpha_p.unsqueeze(1) * dc_norm + (1.0 - alpha_p.unsqueeze(1)) * dv_norm
        mins = d_joint.min(dim=1)
        return mins.values.view(1, 1, hs, ws), mins.indices.view(hs, ws)


def build_source_disjoint_derangement(sample_ids: List[str], seed: int = 607) -> np.ndarray_like:  # type: ignore[name-defined]
    """Deterministic permutation where sample_ids[perm[i]] != sample_ids[i] for all i."""
    import numpy as np

    n = len(sample_ids)
    assert n >= 2
    rng = np.random.Generator(np.random.PCG64(seed))
    for _ in range(1000):
        perm = rng.permutation(n)
        if all(sample_ids[int(perm[i])] != sample_ids[i] for i in range(n)):
            return perm
    # Fallback cyclic shift by 1 if random draws fail
    return np.roll(np.arange(n), -1)

