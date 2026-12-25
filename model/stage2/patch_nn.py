"""PatchCore-inspired frozen ResNet-50 normal-patch 1-NN baseline (Phase 3F.1)."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from model.backbones.cnn_backbone import CNNBackbone
from model.data.transforms import PairedTransform


class PatchNNDetector(nn.Module):
    """Frozen timm ResNet-50 (layer2 + layer3) exact FP32 1-NN patch anomaly detector."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        self.backbone = CNNBackbone("resnet50", pretrained=pretrained, out_indices=(2, 3))
        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad_(False)

    def train(self, mode: bool = True):
        # Always keep frozen backbone in eval mode
        super().train(False)
        self.backbone.eval()
        return self

    @torch.no_grad()
    def extract_patch_features(self, images: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        """Extract [B, H_p*W_p, 1536] FP32 patch vectors in row-major order."""
        f2, f3 = self.backbone(images)  # [B, 512, 28, 28], [B, 1024, 14, 14]
        hp, wp = int(f2.shape[-2]), int(f2.shape[-1])
        f3_up = F.interpolate(f3, size=(hp, wp), mode="bilinear", align_corners=False)
        cat = torch.cat([f2, f3_up], dim=1).float()  # [B, 1536, 28, 28]
        patches = cat.permute(0, 2, 3, 1).contiguous().view(images.shape[0], hp * wp, 1536)
        return patches, (hp, wp)

    @staticmethod
    def chunked_exact_1nn(
        query_patches: torch.Tensor,
        bank: torch.Tensor,
        bank_chunk_size: int = 4096,
    ) -> torch.Tensor:
        """Exact FP32 Euclidean 1-NN distance over [B, P, D] queries vs [M, D] bank."""
        b, p, d = query_patches.shape
        q_flat = query_patches.reshape(b * p, d).float()
        bank_f = bank.float()
        min_dists = torch.full((b * p,), float("inf"), dtype=torch.float32, device=q_flat.device)
        for start in range(0, bank_f.shape[0], bank_chunk_size):
            b_chunk = bank_f[start : start + bank_chunk_size]
            dists = torch.cdist(q_flat, b_chunk, p=2.0)
            chunk_min = dists.min(dim=1).values
            min_dists = torch.minimum(min_dists, chunk_min)
        return min_dists.view(b, p)

    @torch.no_grad()
    def predict_with_bank(
        self,
        images: torch.Tensor,
        bank: torch.Tensor,
        bank_chunk_size: int = 4096,
    ) -> Dict[str, torch.Tensor]:
        """Compute 224x224 anomaly map, max primary score, and top-1% diagnostic score."""
        patches, (hp, wp) = self.extract_patch_features(images)
        dists = self.chunked_exact_1nn(patches, bank, bank_chunk_size=bank_chunk_size)
        grid = dists.view(images.shape[0], 1, hp, wp)
        amap = F.interpolate(grid, size=(images.shape[-2], images.shape[-1]), mode="bilinear", align_corners=False)
        flat = amap.view(images.shape[0], -1)
        primary_score = flat.max(dim=1).values
        k_diag = math.ceil(0.01 * flat.shape[1])
        diag_top1pct = torch.topk(flat, k=k_diag, dim=1).values.mean(dim=1)
        return {
            "anomaly_map": amap,
            "anomaly_score": primary_score,
            "diag_top1pct_score": diag_top1pct,
        }


def build_category_bank(
    detector: PatchNNDetector,
    category: str,
    category_id: int,
    samples: List[Dict[str, Any]],
    dataset_root: Path,
    device: torch.device,
    sample_fraction: float = 0.10,
    batch_size: int = 16,
    image_size: int = 224,
) -> Dict[str, Any]:
    """Build deterministic FP32 memory bank strictly from P1 train_nominal samples."""
    for s in samples:
        if s.get("experimental_split") != "train_nominal" or s.get("status") != "normal":
            raise RuntimeError(f"Split leakage in bank builder: {s.get('sample_id')} ({s.get('experimental_split')}, {s.get('status')})")
        if s.get("category") != category or int(s.get("category_id", -1)) != int(category_id):
            raise RuntimeError(f"Category isolation violation: {s.get('sample_id')} != {category} ({category_id})")

    sorted_samples = sorted(samples, key=lambda x: str(x["sample_id"]))
    if not sorted_samples:
        raise ValueError(f"No train_nominal samples for category {category}")

    tf = PairedTransform(profile="test", image_size=image_size)
    all_patches_cpu: List[torch.Tensor] = []

    detector.eval()
    for start in range(0, len(sorted_samples), batch_size):
        batch_recs = sorted_samples[start : start + batch_size]
        imgs = []
        for r in batch_recs:
            pil = Image.open(dataset_root / r["image_path"]).convert("RGB")
            img_t, _, _ = tf(pil, None)
            imgs.append(img_t)
        bx = torch.stack(imgs, dim=0).to(device)
        patches, _ = detector.extract_patch_features(bx)
        all_patches_cpu.append(patches.reshape(-1, 1536).cpu())

    full_patches = torch.cat(all_patches_cpu, dim=0).float()  # [N*784, 1536]
    total_patches = int(full_patches.shape[0])
    k_select = int(math.floor(sample_fraction * total_patches))

    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([42, int(category_id)])))
    sel_idx = rng.choice(total_patches, size=k_select, replace=False)
    sel_idx_t = torch.from_numpy(sel_idx.astype(np.int64))
    bank = full_patches[sel_idx_t].contiguous()  # [K, 1536] FP32

    bank_bytes = bank.numpy().tobytes()
    bank_sha = hashlib.sha256(bank_bytes).hexdigest()

    return {
        "category": category,
        "category_id": int(category_id),
        "num_train_images": len(sorted_samples),
        "total_patches": total_patches,
        "bank_patches": k_select,
        "bank_tensor": bank,
        "selected_indices": sel_idx.astype(np.int64),
        "source_sample_ids": [str(r["sample_id"]) for r in sorted_samples],
        "bank_sha256": bank_sha,
    }


def save_category_bank(bank_dict: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bank_dict, path)


def load_category_bank(path: Path, map_location: str | torch.device = "cpu") -> Dict[str, Any]:
    return torch.load(path, map_location=map_location, weights_only=False)

