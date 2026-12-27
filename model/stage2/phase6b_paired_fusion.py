"""Phase 6B: Four-scale aligned CNN + Swin-T paired normal-patch fusion model."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from model.backbones.cnn_backbone import CNNBackbone
from model.backbones.vit_backbone import ViTBackbone
from model.data.transforms import PairedTransform

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
AD1_DIR = ROOT_DIR / "mvtec_anomaly_detection"


class AlignedFourScaleBackbones(nn.Module):
    """Frozen ResNet-50 (scales 1..4) and Swin-Tiny (scales 0..3) in eval mode."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        self.cnn = CNNBackbone("resnet50", pretrained=pretrained, out_indices=(1, 2, 3, 4))
        self.vit = ViTBackbone("swin_tiny_patch4_window7_224", pretrained=pretrained, out_indices=(0, 1, 2, 3))
        self.cnn_channels = list(self.cnn.out_channels)  # [256, 512, 1024, 2048]
        self.vit_channels = list(self.vit.out_channels)  # [96, 192, 384, 768]
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(False)
        self.cnn.eval()
        self.vit.eval()
        return self

    @torch.no_grad()
    def extract_4scales(self, x: torch.Tensor) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        c_feats = self.cnn(x)
        v_feats = self.vit(x)
        assert len(c_feats) == 4 and len(v_feats) == 4
        for s in range(4):
            assert c_feats[s].shape[-2:] == v_feats[s].shape[-2:], (
                f"Spatial mismatch at scale {s}: CNN {c_feats[s].shape} vs Swin {v_feats[s].shape}"
            )
        return c_feats, v_feats


def _chunked_sq_dists(
    q: torch.Tensor,
    bank: torch.Tensor,
    bank_source_idx: Optional[torch.Tensor] = None,
    exclude_img_idx: Optional[int] = None,
    patch_chunk: int = 512,
) -> torch.Tensor:
    """Compute squared Euclidean distances [P, M] in FP32 with optional LOO self-match masking."""
    p, _ = q.shape
    m = bank.shape[0]
    b_norm = (bank * bank).sum(dim=1)  # [M]
    out_chunks = []
    for st in range(0, p, patch_chunk):
        qc = q[st : st + patch_chunk]
        q_norm = (qc * qc).sum(dim=1, keepdim=True)  # [Pc, 1]
        d2 = q_norm + b_norm.unsqueeze(0) - 2.0 * (qc @ bank.t())
        d2 = torch.clamp(d2, min=0.0)
        if bank_source_idx is not None and exclude_img_idx is not None:
            mask = bank_source_idx == int(exclude_img_idx)
            if mask.any():
                d2[:, mask] = float("inf")
        out_chunks.append(d2)
    return torch.cat(out_chunks, dim=0)


@torch.no_grad()
def build_paired_bank_for_category(
    backbones: AlignedFourScaleBackbones,
    category: str,
    category_id: int,
    train_samples: List[Dict[str, Any]],
    max_patches_per_scale: int = 4096,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Construct paired 4-scale CNN+Swin normal bank and LOO normalization constants."""
    device = device or next(backbones.parameters()).device
    tf = PairedTransform(profile="test", image_size=224)
    recs = sorted(train_samples, key=lambda x: str(x["sample_id"]))

    # Extract all 4 scales for train_nominal images on CPU float32
    cnn_per_scale: List[List[torch.Tensor]] = [[] for _ in range(4)]
    swin_per_scale: List[List[torch.Tensor]] = [[] for _ in range(4)]
    hw_per_scale: List[Tuple[int, int]] = [(0, 0)] * 4

    for start in range(0, len(recs), 8):
        br = recs[start : start + 8]
        imgs = torch.stack([tf(Image.open(AD1_DIR / r["image_path"]).convert("RGB"), None)[0] for r in br], dim=0).to(device)
        cf, vf = backbones.extract_4scales(imgs)
        for s in range(4):
            hw_per_scale[s] = (cf[s].shape[2], cf[s].shape[3])
            # [B, H*W, C]
            c_flat = cf[s].permute(0, 2, 3, 1).reshape(len(br), -1, cf[s].shape[1]).cpu().float()
            v_flat = vf[s].permute(0, 2, 3, 1).reshape(len(br), -1, vf[s].shape[1]).cpu().float()
            cnn_per_scale[s].append(c_flat)
            swin_per_scale[s].append(v_flat)

    n_imgs = len(recs)
    scales_data: List[Dict[str, Any]] = []
    for s in range(4):
        c_all = torch.cat(cnn_per_scale[s], dim=0)  # [N, P_s, C_c]
        v_all = torch.cat(swin_per_scale[s], dim=0)  # [N, P_s, C_v]
        p_s = c_all.shape[1]
        total_patches = n_imgs * p_s
        c_flat = c_all.reshape(total_patches, c_all.shape[2])
        v_flat = v_all.reshape(total_patches, v_all.shape[2])
        src_img_idx_all = torch.arange(n_imgs, dtype=torch.int32).unsqueeze(1).expand(n_imgs, p_s).reshape(-1)

        k = min(total_patches, max_patches_per_scale)
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([42, int(category_id), int(s)])))
        sel = np.sort(rng.choice(total_patches, size=k, replace=False))
        sel_t = torch.from_numpy(sel).long()

        c_bank = c_flat[sel_t].to(device)
        v_bank = v_flat[sel_t].to(device)
        src_idx_bank = src_img_idx_all[sel_t].to(device)

        # Compute LOO train_nominal normalization constants (no self-match!)
        c_mins, v_mins = [], []
        for i in range(n_imgs):
            qc = c_all[i].to(device)
            qv = v_all[i].to(device)
            dc = _chunked_sq_dists(qc, c_bank, src_idx_bank, exclude_img_idx=i)
            dv = _chunked_sq_dists(qv, v_bank, src_idx_bank, exclude_img_idx=i)
            c_mins.append(dc.min(dim=1).values.mean().item())
            v_mins.append(dv.min(dim=1).values.mean().item())

        norm_c = float(np.mean(c_mins)) + 1e-6
        norm_v = float(np.mean(v_mins)) + 1e-6

        scales_data.append({
            "scale": s,
            "grid": hw_per_scale[s],
            "total_patches": int(total_patches),
            "bank_patches": int(k),
            "selected_indices": sel.astype(np.int64),
            "source_img_idx": src_idx_bank.cpu(),
            "cnn_bank": c_bank.cpu(),
            "swin_bank": v_bank.cpu(),
            "norm_cnn": norm_c,
            "norm_swin": norm_v,
        })

    payload = {
        "category": category,
        "category_id": int(category_id),
        "num_train_images": n_imgs,
        "source_sample_ids": [r["sample_id"] for r in recs],
        "scales": scales_data,
    }
    return payload


class PerScaleAdaptiveGate(nn.Module):
    """Input-dependent scalar gate alpha_s in [0, 1] from L2-normalized GAP(CNN) + GAP(Swin)."""

    def __init__(self, c_cnn: int, c_swin: int, hidden: int = 64) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(c_cnn + c_swin, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )

    def forward(self, cnn_feat: torch.Tensor, swin_feat: torch.Tensor) -> torch.Tensor:
        gc = F.normalize(F.adaptive_avg_pool2d(cnn_feat, (1, 1)).flatten(1), p=2, dim=1)
        gv = F.normalize(F.adaptive_avg_pool2d(swin_feat, (1, 1)).flatten(1), p=2, dim=1)
        return self.mlp(torch.cat([gc, gv], dim=1)).squeeze(1)  # [B]


class FourScalePairedFusion(nn.Module):
    """Shared 4-scale paired-patch normal-reference fusion supporting B0..B4, B4_MEAN, B4_SHUFFLE."""

    def __init__(self, cnn_channels: List[int], swin_channels: List[int], arm: str = "B4_ADAPTIVE_GATE_NN") -> None:
        super().__init__()
        self.arm = arm
        self.static_logits = nn.Parameter(torch.zeros(4, dtype=torch.float32))
        self.gates = nn.ModuleList([
            PerScaleAdaptiveGate(cnn_channels[s], swin_channels[s], hidden=64)
            for s in range(4)
        ])
        # Calibration parameters for synthetic BCE loss during B3/B4 gate training
        self.margin = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))
        self.logit_scale = nn.Parameter(torch.tensor(2.0, dtype=torch.float32))

    def compute_alphas(
        self,
        c_feats: List[torch.Tensor],
        v_feats: List[torch.Tensor],
        override_alphas: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return [B, 4] CNN weights alpha_s in [0, 1]."""
        b = c_feats[0].shape[0]
        dev = c_feats[0].device
        if override_alphas is not None:
            return override_alphas.to(dev)
        if self.arm == "B0_CNN_ONLY_NN":
            return torch.ones((b, 4), dtype=torch.float32, device=dev)
        if self.arm == "B1_SWIN_ONLY_NN":
            return torch.zeros((b, 4), dtype=torch.float32, device=dev)
        if self.arm == "B2_FIXED_EQUAL_NN":
            return torch.full((b, 4), 0.5, dtype=torch.float32, device=dev)
        if self.arm == "B3_STATIC_LEARNED_NN":
            w = torch.sigmoid(self.static_logits).unsqueeze(0).expand(b, 4)
            return w
        if self.arm in ("B4_ADAPTIVE_GATE_NN", "B4_MEAN_GATE_NN", "B4_SHUFFLED_GATE_NN"):
            cols = [self.gates[s](c_feats[s], v_feats[s]) for s in range(4)]
            return torch.stack(cols, dim=1)  # [B, 4]
        raise ValueError(f"Unknown arm: {self.arm}")

    def forward_with_bank(
        self,
        c_feats: List[torch.Tensor],
        v_feats: List[torch.Tensor],
        bank_scales: List[Dict[str, Any]],
        exclude_img_indices: Optional[List[int]] = None,
        override_alphas: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Compute joint 4-scale paired-patch distance map [B, 224, 224] and max image score [B]."""
        b = c_feats[0].shape[0]
        dev = c_feats[0].device
        alphas = self.compute_alphas(c_feats, v_feats, override_alphas=override_alphas)  # [B, 4]

        scale_maps_224 = []
        for s in range(4):
            sc_data = bank_scales[s]
            c_bank = sc_data["cnn_bank"].to(dev)
            v_bank = sc_data["swin_bank"].to(dev)
            src_idx = sc_data["source_img_idx"].to(dev)
            norm_c = float(sc_data["norm_cnn"])
            norm_v = float(sc_data["norm_swin"])
            hs, ws = c_feats[s].shape[2], c_feats[s].shape[3]

            b_maps = []
            for bi in range(b):
                qc = c_feats[s][bi].permute(1, 2, 0).reshape(-1, c_feats[s].shape[1])
                qv = v_feats[s][bi].permute(1, 2, 0).reshape(-1, v_feats[s].shape[1])
                ex_i = exclude_img_indices[bi] if exclude_img_indices is not None else None
                with torch.no_grad():
                    if ex_i is not None:
                        valid_m = src_idx != int(ex_i)
                        c_b = c_bank[valid_m]
                        v_b = v_bank[valid_m]
                    else:
                        c_b = c_bank
                        v_b = v_bank
                    dc = _chunked_sq_dists(qc, c_b) / norm_c
                    dv = _chunked_sq_dists(qv, v_b) / norm_v
                a = alphas[bi, s]
                # Joint squared distance minimized over the SAME reference patch index!
                d_joint = a * dc + (1.0 - a) * dv
                d_min = d_joint.min(dim=1).values.view(1, 1, hs, ws)
                b_maps.append(d_min)
            s_grid = torch.cat(b_maps, dim=0)  # [B, 1, H_s, W_s]
            s_up = F.interpolate(s_grid, size=(224, 224), mode="bilinear", align_corners=False)
            scale_maps_224.append(s_up)

        # Identical 4-scale aggregation across all arms
        fused_map = 0.25 * sum(scale_maps_224)  # [B, 1, 224, 224]
        scores = fused_map.view(b, -1).max(dim=1).values
        return {
            "anomaly_map": fused_map.squeeze(1),
            "anomaly_score": scores,
            "alphas": alphas,
        }
