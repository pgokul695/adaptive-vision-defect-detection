"""Deterministic and synchronized preprocessing/augmentation profiles.

Profiles:
  - train, synthetic, subclassifier_crop: stochastic geometric/photometric augmentations (seeded)
  - val, calibration, test, inference: strictly deterministic (NO random augmentation)
  - tta: deterministic 5-view Test-Time Augmentation
"""

from dataclasses import asdict, dataclass
from enum import Enum
import random
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image
import torch
import torchvision.transforms.functional as TF

from model.data.datasets import IMAGENET_MEAN, IMAGENET_STD


class TransformProfile(str, Enum):
    TRAIN = "train"
    VAL = "val"
    CALIBRATION = "calibration"
    TEST = "test"
    INFERENCE = "inference"
    SYNTHETIC = "synthetic"
    SUBCLASSIFIER_CROP = "subclassifier_crop"
    TTA = "tta"


DETERMINISTIC_PROFILES = frozenset({
    TransformProfile.VAL,
    TransformProfile.CALIBRATION,
    TransformProfile.TEST,
    TransformProfile.INFERENCE,
    TransformProfile.TTA,
})


@dataclass(frozen=True)
class TransformMetadata:
    """Spatial metadata enabling exact projection back to original image coordinates."""

    orig_width: int
    orig_height: int
    target_width: int
    target_height: int
    scale_x: float
    scale_y: float
    profile: str
    hflip: bool = False
    vflip: bool = False
    rotation_deg: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def invert_map_to_original(
    pred_map: np.ndarray,
    meta: TransformMetadata,
    is_mask: bool = False,
    clip_0_1: bool = True,
) -> np.ndarray:
    """Resize a 2D [H, W] prediction map or binary mask back to original image resolution."""
    pil_mode = "L"
    if is_mask:
        arr = (pred_map > 0.5).astype(np.uint8) * 255
        interp = Image.Resampling.NEAREST
        out = Image.fromarray(arr, mode=pil_mode).resize((meta.orig_width, meta.orig_height), interp)
        return (np.asarray(out) > 127).astype(np.uint8)
    else:
        arr = np.clip(pred_map, 0.0, 1.0).astype(np.float32) if clip_0_1 else np.asarray(pred_map, dtype=np.float32)
        pil_f = Image.fromarray(arr, mode="F")
        out = pil_f.resize((meta.orig_width, meta.orig_height), Image.Resampling.BILINEAR)
        return np.asarray(out, dtype=np.float32)


class PairedTransform:
    """Synchronized image + mask transform pipeline with explicit profile enforcement."""

    def __init__(
        self,
        profile: Union[str, TransformProfile] = TransformProfile.VAL,
        image_size: Union[int, Tuple[int, int]] = 224,
        normalize: bool = True,
        seed: Optional[int] = None,
    ) -> None:
        self.profile = TransformProfile(profile) if not isinstance(profile, TransformProfile) else profile
        if isinstance(image_size, int):
            self.image_size = (image_size, image_size)
        else:
            self.image_size = (int(image_size[0]), int(image_size[1]))
        self.normalize = normalize
        self.rng = random.Random(seed) if seed is not None else random

    @property
    def is_deterministic(self) -> bool:
        return self.profile in DETERMINISTIC_PROFILES

    def __call__(
        self,
        image: Image.Image,
        mask: Optional[Image.Image] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], TransformMetadata]:
        # Handle grayscale/RGBA inputs uniformly by converting to RGB
        if image.mode != "RGB":
            image = image.convert("RGB")
        if mask is not None and mask.mode != "L":
            mask = mask.convert("L")

        orig_w, orig_h = image.size
        th, tw = self.image_size

        hflip = False
        vflip = False
        rot_deg = 0.0

        # Stochastic augmentations ONLY for non-deterministic profiles
        if not self.is_deterministic:
            if self.rng.random() > 0.5:
                hflip = True
                image = TF.hflip(image)
                if mask is not None:
                    mask = TF.hflip(mask)
            if self.rng.random() > 0.5:
                vflip = True
                image = TF.vflip(image)
                if mask is not None:
                    mask = TF.vflip(mask)
            if self.profile == TransformProfile.SUBCLASSIFIER_CROP:
                rot_deg = self.rng.uniform(-15.0, 15.0)
                image = TF.rotate(image, rot_deg, interpolation=TF.InterpolationMode.BILINEAR)
                if mask is not None:
                    mask = TF.rotate(mask, rot_deg, interpolation=TF.InterpolationMode.NEAREST)

        # Spatial resize: bilinear for RGB image, nearest for binary mask
        image_resized = TF.resize(image, [th, tw], interpolation=TF.InterpolationMode.BILINEAR)
        img_tensor = TF.to_tensor(image_resized)
        if self.normalize:
            img_tensor = TF.normalize(img_tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD)

        mask_tensor: Optional[torch.Tensor] = None
        if mask is not None:
            mask_resized = TF.resize(mask, [th, tw], interpolation=TF.InterpolationMode.NEAREST)
            m_t = TF.to_tensor(mask_resized)
            mask_tensor = (m_t > 0.5).float()

        meta = TransformMetadata(
            orig_width=orig_w,
            orig_height=orig_h,
            target_width=tw,
            target_height=th,
            scale_x=tw / float(orig_w),
            scale_y=th / float(orig_h),
            profile=self.profile.value,
            hflip=hflip,
            vflip=vflip,
            rotation_deg=rot_deg,
        )
        return img_tensor, mask_tensor, meta

    def make_tta_views(self, image: Image.Image) -> List[torch.Tensor]:
        """Deterministic 5-view TTA tensors for inference/subclassification."""
        if image.mode != "RGB":
            image = image.convert("RGB")
        th, tw = self.image_size
        base = TF.resize(image, [th, tw], interpolation=TF.InterpolationMode.BILINEAR)
        views = [
            base,
            base.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
            base.transpose(Image.Transpose.FLIP_TOP_BOTTOM),
            base.rotate(10, resample=Image.Resampling.BILINEAR),
            base.rotate(-10, resample=Image.Resampling.BILINEAR),
        ]
        tensors = []
        for v in views:
            t = TF.to_tensor(v)
            if self.normalize:
                t = TF.normalize(t, mean=IMAGENET_MEAN, std=IMAGENET_STD)
            tensors.append(t)
        return tensors

