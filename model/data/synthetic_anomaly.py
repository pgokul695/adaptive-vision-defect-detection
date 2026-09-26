"""Synthetic pseudo-anomaly generation simulating industrial defects (CutPaste / DRAEM style).

Provides self-contained CutPaste and DRAEM-style Perlin noise blending for one-class nominal training.
"""

import math
import random
from typing import Any, Dict, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF

from model.data.datasets import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    BaseCategoryDataset,
    denormalize_imagenet,
    _get_config_val,
)


def generate_perlin_noise_2d(
    h: int,
    w: int,
    octaves: int = 3,
    persistence: float = 0.5,
) -> np.ndarray:
    """Generate 2D multi-octave Perlin/fractal gradient noise using pure NumPy and OpenCV.

    Args:
        h: Output height
        w: Output width
        octaves: Number of frequency layers
        persistence: Amplitude multiplier per octave

    Returns:
        np.ndarray of shape (h, w) with values normalized to [0.0, 1.0]
    """
    total_noise = np.zeros((h, w), dtype=np.float32)
    amplitude = 1.0
    total_amplitude = 0.0

    for i in range(octaves):
        # Grid frequencies: 2, 4, 8, etc.
        freq = 2 ** (i + 1)
        # Random gradient directions on a (freq+1, freq+1) lattice
        angles = 2.0 * np.pi * np.random.rand(freq + 1, freq + 1).astype(np.float32)
        grid_vals = np.cos(angles)

        # Smooth cubic upsampling to full (w, h) image dimensions
        upsampled = cv2.resize(grid_vals, (w, h), interpolation=cv2.INTER_CUBIC)
        total_noise += upsampled * amplitude
        total_amplitude += amplitude
        amplitude *= persistence

    total_noise /= (total_amplitude + 1e-8)
    # Min-max normalization
    min_v, max_v = total_noise.min(), total_noise.max()
    return (total_noise - min_v) / (max_v - min_v + 1e-8)


def generate_perlin_blob_mask(
    h: int,
    w: int,
    threshold: Optional[float] = None,
    smooth_sigma: float = 1.5,
) -> torch.Tensor:
    """Generate a realistic organic pseudo-defect blob mask.

    Args:
        h: Height of output mask
        w: Width of output mask
        threshold: Binarization threshold in [0, 1]. If None, random threshold chosen.
        smooth_sigma: Gaussian blur sigma for boundary smoothing.

    Returns:
        torch.Tensor of shape [1, H, W] in {0.0, 1.0}
    """
    noise = generate_perlin_noise_2d(h, w, octaves=random.randint(2, 4))

    if threshold is None:
        threshold = random.uniform(0.42, 0.62)

    raw_mask = (noise > threshold).astype(np.float32)

    # Optional gaussian smoothing of contours
    if smooth_sigma > 0:
        raw_mask = cv2.GaussianBlur(raw_mask, (0, 0), sigmaX=smooth_sigma, sigmaY=smooth_sigma)
        raw_mask = (raw_mask > 0.45).astype(np.float32)

    # Safeguard: if blob is too small (< 25 pixels) or covers > 45% of item, create an organic ellipse
    area = raw_mask.sum()
    if area < 25 or area > (h * w * 0.45):
        raw_mask = np.zeros((h, w), dtype=np.float32)
        cx = random.randint(int(w * 0.2), int(w * 0.8))
        cy = random.randint(int(h * 0.2), int(h * 0.8))
        rx = random.randint(int(w * 0.05), int(w * 0.20))
        ry = random.randint(int(h * 0.05), int(h * 0.20))
        angle = random.randint(0, 180)
        cv2.ellipse(raw_mask, (cx, cy), (rx, ry), angle, 0, 360, 1.0, -1)
        raw_mask = cv2.GaussianBlur(raw_mask, (5, 5), sigmaX=1.0)
        raw_mask = (raw_mask > 0.5).astype(np.float32)

    return torch.from_numpy(raw_mask).unsqueeze(0)  # [1, H, W]


def cutpaste_anomaly(
    image: torch.Tensor,
    patch_ratio_range: Tuple[float, float] = (0.03, 0.20),
    rotate_angle_range: Tuple[float, float] = (-15.0, 15.0),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """CutPaste pseudo-defect generator.

    Cuts a random rectangular patch from the image, applies slight rotation/jitter,
    and pastes it onto a distinct random location.

    Args:
        image: Tensor of shape [C, H, W] with pixel values in [0.0, 1.0].
        patch_ratio_range: (min_ratio, max_ratio) for patch dimensions relative to image size.
        rotate_angle_range: (min_deg, max_deg) for subtle patch rotation.

    Returns:
        Tuple of (augmented_image: Tensor[C, H, W], mask: Tensor[1, H, W])
    """
    if not isinstance(image, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor, got {type(image)}")

    c, h, w = image.shape
    min_r, max_r = patch_ratio_range

    pw = max(6, min(int(w * random.uniform(min_r, max_r)), w - 2))
    ph = max(6, min(int(h * random.uniform(min_r, max_r)), h - 2))

    # Source coordinate
    src_x = random.randint(0, w - pw)
    src_y = random.randint(0, h - ph)
    patch = image[:, src_y : src_y + ph, src_x : src_x + pw].clone()

    # Subtle rotation & jitter
    angle = random.uniform(rotate_angle_range[0], rotate_angle_range[1])
    if abs(angle) > 1.0:
        patch = TF.rotate(patch, angle, interpolation=TF.InterpolationMode.BILINEAR)

    # Slight brightness variance
    if random.random() > 0.5:
        brightness_factor = random.uniform(0.85, 1.15)
        patch = torch.clamp(patch * brightness_factor, 0.0, 1.0)

    # Destination coordinate
    dst_x = random.randint(0, w - pw)
    dst_y = random.randint(0, h - ph)

    augmented = image.clone()
    augmented[:, dst_y : dst_y + ph, dst_x : dst_x + pw] = patch

    mask = torch.zeros((1, h, w), dtype=torch.float32, device=image.device)
    mask[:, dst_y : dst_y + ph, dst_x : dst_x + pw] = 1.0

    return augmented, mask


def draem_anomaly(
    image: torch.Tensor,
    blend_opacity_range: Tuple[float, float] = (0.50, 0.90),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """DRAEM-style self-blended pseudo-defect generator using a Perlin-noise blob mask.

    Generates a natural organic blob mask, creates a color-jittered / channel-shuffled
    texture candidate from the original image (self-blend), and blends it into the blob region.

    Args:
        image: Tensor of shape [C, H, W] with pixel values in [0.0, 1.0].
        blend_opacity_range: (min_alpha, max_alpha) blending intensity.

    Returns:
        Tuple of (augmented_image: Tensor[C, H, W], mask: Tensor[1, H, W])
    """
    if not isinstance(image, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor, got {type(image)}")

    c, h, w = image.shape
    mask = generate_perlin_blob_mask(h, w).to(device=image.device, dtype=image.dtype)

    # Create self-blended texture candidate
    texture = image.clone()

    # Color jittering (brightness, contrast, saturation)
    brightness_factor = random.uniform(0.60, 1.45)
    contrast_factor = random.uniform(0.60, 1.45)
    texture = torch.clamp(texture * brightness_factor, 0.0, 1.0)
    texture = torch.clamp((texture - 0.5) * contrast_factor + 0.5, 0.0, 1.0)

    # Channel shuffling / permutation with 50% probability
    if c == 3 and random.random() > 0.5:
        perm = torch.randperm(3)
        texture = texture[perm, :, :]

    # Subtle gaussian blur on texture
    if random.random() > 0.5:
        texture = TF.gaussian_blur(texture, kernel_size=[5, 5], sigma=[1.2, 1.2])

    opacity = random.uniform(blend_opacity_range[0], blend_opacity_range[1])

    # Blend inside the mask region
    augmented = (1.0 - mask) * image + mask * (opacity * texture + (1.0 - opacity) * image)
    augmented = torch.clamp(augmented, 0.0, 1.0)

    return augmented, mask


class SyntheticAnomalyTrainDataset(Dataset):
    """Wrapper around a nominal train dataset generating synthetic anomalies on-the-fly.

    For each sample:
      - With probability synthetic_anomaly_prob:
          Applies CutPaste or DRAEM anomaly at random (50/50).
          Yields sample with label=1, defect_type="synthetic", mask=generated_mask.
      - With probability 1 - synthetic_anomaly_prob:
          Yields nominal sample with label=0, defect_type="good", mask=None.

    All yielded images are ImageNet-normalized tensors matching the shared sample contract.
    """

    def __init__(
        self,
        base_dataset: BaseCategoryDataset,
        config: Optional[Any] = None,
        synthetic_anomaly_prob: Optional[float] = None,
        patch_ratio_range: Optional[Tuple[float, float]] = None,
    ) -> None:
        super().__init__()
        self.base_dataset = base_dataset
        self.config = config

        if synthetic_anomaly_prob is not None:
            self.prob = float(synthetic_anomaly_prob)
        else:
            self.prob = float(_get_config_val(config, "dataset.synthetic_anomaly_prob", 0.5))

        if patch_ratio_range is not None:
            self.patch_ratio_range = patch_ratio_range
        else:
            cfg_range = _get_config_val(config, "dataset.patch_ratio_range", [0.03, 0.20])
            self.patch_ratio_range = (float(cfg_range[0]), float(cfg_range[1]))

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.base_dataset[idx]
        image = sample["image"]  # May already be ImageNet-normalized

        # Check if anomaly should be injected
        if random.random() < self.prob:
            # Denormalize to natural [0, 1] color space for realistic defect generation
            should_normalize = getattr(self.base_dataset, "normalize", True)
            if should_normalize:
                raw_image = denormalize_imagenet(image)
            else:
                raw_image = image

            # 50/50 selection between CutPaste and DRAEM Perlin self-blend
            if random.random() < 0.5:
                aug_image, mask = cutpaste_anomaly(
                    raw_image,
                    patch_ratio_range=self.patch_ratio_range,
                )
            else:
                aug_image, mask = draem_anomaly(raw_image)

            # Re-apply ImageNet normalization if base dataset had normalization enabled
            if should_normalize:
                aug_image = TF.normalize(aug_image, mean=IMAGENET_MEAN, std=IMAGENET_STD)

            return {
                "image": aug_image,
                "mask": mask,
                "label": 1,
                "defect_type": "synthetic",
                "category": sample["category"],
                "image_path": sample["image_path"],
            }

        # Keep original nominal sample
        return {
            "image": image,
            "mask": None,
            "label": 0,
            "defect_type": "good",
            "category": sample["category"],
            "image_path": sample["image_path"],
        }
