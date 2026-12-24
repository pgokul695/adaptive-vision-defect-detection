"""Configurable, reproducible synthetic anomaly generators for Stage 2 one-class training."""

import random
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF

from model.data.datasets import IMAGENET_MEAN, IMAGENET_STD, denormalize_imagenet
from model.data.synthetic_anomaly import generate_perlin_blob_mask


def _renormalize(img_01: torch.Tensor) -> torch.Tensor:
    return TF.normalize(torch.clamp(img_01, 0.0, 1.0), mean=IMAGENET_MEAN, std=IMAGENET_STD)


def generate_cutpaste(
    img_01: torch.Tensor, rng: random.Random, patch_ratio_range: Tuple[float, float] = (0.03, 0.18)
) -> Tuple[torch.Tensor, torch.Tensor]:
    _, H, W = img_01.shape
    area = H * W
    target_area = rng.uniform(*patch_ratio_range) * area
    aspect = rng.uniform(0.4, 2.5)
    ph = max(6, min(H - 2, int(round((target_area / aspect) ** 0.5))))
    pw = max(6, min(W - 2, int(round((target_area * aspect) ** 0.5))))

    sy = rng.randint(0, H - ph)
    sx = rng.randint(0, W - pw)
    dy = rng.randint(0, H - ph)
    dx = rng.randint(0, W - pw)

    patch = img_01[:, sy : sy + ph, sx : sx + pw].clone()
    angle = rng.uniform(-15.0, 15.0)
    patch = TF.rotate(patch, angle, interpolation=TF.InterpolationMode.BILINEAR)
    # Soften border slightly to reduce trivial hard-edge shortcuts
    mask = torch.zeros((1, H, W), dtype=torch.float32)
    mask[:, dy : dy + ph, dx : dx + pw] = 1.0
    out = img_01.clone()
    alpha = rng.uniform(0.75, 1.0)
    out[:, dy : dy + ph, dx : dx + pw] = alpha * patch + (1.0 - alpha) * out[:, dy : dy + ph, dx : dx + pw]
    return out, mask


def generate_scar(img_01: torch.Tensor, rng: random.Random) -> Tuple[torch.Tensor, torch.Tensor]:
    _, H, W = img_01.shape
    mask_np = np.zeros((H, W), dtype=np.float32)
    x1, y1 = rng.randint(int(W * 0.15), int(W * 0.85)), rng.randint(int(H * 0.15), int(H * 0.85))
    length = rng.randint(max(10, W // 8), max(16, W // 2))
    angle = rng.uniform(0.0, 2.0 * np.pi)
    x2 = int(np.clip(x1 + length * np.cos(angle), 0, W - 1))
    y2 = int(np.clip(y1 + length * np.sin(angle), 0, H - 1))
    thickness = rng.randint(2, max(3, W // 40))
    cv2.line(mask_np, (x1, y1), (x2, y2), 1.0, thickness=thickness)
    mask_t = torch.from_numpy((mask_np > 0.5).astype(np.float32)).unsqueeze(0)

    # Darken or brighten scar + slight noise
    delta = rng.choice([-1.0, 1.0]) * rng.uniform(0.25, 0.55)
    scar_tex = torch.clamp(img_01 + delta, 0.0, 1.0)
    out = img_01 * (1.0 - mask_t) + scar_tex * mask_t
    return out, mask_t


def generate_texture_corruption(
    img_01: torch.Tensor, rng: random.Random, np_rng: np.random.Generator
) -> Tuple[torch.Tensor, torch.Tensor]:
    _, H, W = img_01.shape
    # Seed global random/np briefly or use deterministic mask
    py_state = random.getstate()
    np_state = np.random.get_state()
    random.seed(rng.randint(0, 2**31 - 1))
    np.random.seed(int(np_rng.integers(0, 2**31 - 1)))
    try:
        mask_t = generate_perlin_blob_mask(H, W)
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)

    corrupt = img_01.clone()
    # Local color/contrast/blur perturbation
    corrupt = TF.adjust_brightness(corrupt, rng.uniform(0.5, 1.5))
    corrupt = TF.adjust_contrast(corrupt, rng.uniform(0.5, 1.6))
    noise = torch.from_numpy(np_rng.normal(0.0, 0.08, size=(3, H, W)).astype(np.float32))
    corrupt = torch.clamp(corrupt + noise, 0.0, 1.0)
    alpha = rng.uniform(0.5, 0.95)
    out = img_01 * (1.0 - alpha * mask_t) + corrupt * (alpha * mask_t)
    return out, mask_t


def generate_region_blend(
    img_01: torch.Tensor, donor_01: torch.Tensor, rng: random.Random, np_rng: np.random.Generator
) -> Tuple[torch.Tensor, torch.Tensor]:
    _, H, W = img_01.shape
    py_state = random.getstate()
    np_state = np.random.get_state()
    random.seed(rng.randint(0, 2**31 - 1))
    np.random.seed(int(np_rng.integers(0, 2**31 - 1)))
    try:
        mask_t = generate_perlin_blob_mask(H, W)
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)

    alpha = rng.uniform(0.35, 0.85)
    out = img_01 * (1.0 - alpha * mask_t) + donor_01 * (alpha * mask_t)
    return out, mask_t


class ReproducibleSyntheticDataset(Dataset):
    """Wraps a permitted nominal ManifestDataset with reproducible synthetic anomalies."""

    STRATEGIES = ("cutpaste", "scar", "texture_corruption", "region_blend", "mixed")

    def __init__(
        self,
        base_dataset: Dataset,
        strategy: str = "mixed",
        anomaly_prob: float = 0.5,
        seed: int = 42,
        deterministic_per_index: bool = False,
    ) -> None:
        super().__init__()
        if strategy not in self.STRATEGIES:
            raise ValueError(f"Unknown synthetic strategy '{strategy}'. Expected {self.STRATEGIES}")
        self.base_dataset = base_dataset
        self.strategy = strategy
        self.anomaly_prob = float(anomaly_prob)
        self.base_seed = int(seed)
        self.deterministic_per_index = deterministic_per_index
        self._call_counter = 0

    @property
    def samples(self) -> List[Dict[str, Any]]:
        return getattr(self.base_dataset, "samples", [])

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = dict(self.base_dataset[idx])
        if self.deterministic_per_index:
            item_seed = (self.base_seed * 1000003 + idx) % (2**31 - 1)
        else:
            self._call_counter += 1
            item_seed = (self.base_seed * 1000003 + idx * 97 + self._call_counter) % (2**31 - 1)

        rng = random.Random(item_seed)
        np_rng = np.random.default_rng(item_seed)

        img_t = item["image"]
        _, H, W = img_t.shape

        if rng.random() >= self.anomaly_prob:
            item["mask"] = torch.zeros((1, H, W), dtype=torch.float32)
            item["label"] = 0
            item["synthetic_strategy"] = "none"
            return item

        img_01 = denormalize_imagenet(img_t)
        strat = self.strategy
        if strat == "mixed":
            strat = rng.choice(["cutpaste", "scar", "texture_corruption", "region_blend"])

        if strat == "cutpaste":
            syn_01, mask_t = generate_cutpaste(img_01, rng)
        elif strat == "scar":
            syn_01, mask_t = generate_scar(img_01, rng)
        elif strat == "texture_corruption":
            syn_01, mask_t = generate_texture_corruption(img_01, rng, np_rng)
        elif strat == "region_blend":
            donor_idx = rng.randint(0, len(self.base_dataset) - 1)
            donor_01 = denormalize_imagenet(self.base_dataset[donor_idx]["image"])
            syn_01, mask_t = generate_region_blend(img_01, donor_01, rng, np_rng)
        else:
            raise ValueError(strat)

        item["image"] = _renormalize(syn_01)
        item["mask"] = mask_t
        item["label"] = 1
        item["synthetic_strategy"] = strat
        return item

