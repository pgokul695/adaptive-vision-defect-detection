"""Multi-category ManifestDataset, sampling strategies, and DataLoaders."""

from collections import Counter
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from model.data.transforms import PairedTransform, TransformProfile


def seed_worker(worker_id: int) -> None:
    """Deterministic worker seeding for PyTorch DataLoader workers."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class ManifestDataset(Dataset):
    """Unified multi-category Dataset backed by an immutable manifest split.

    Supports task modes:
      - 'stage1': category identification (image, category_id, metadata)
      - 'stage2': anomaly localization (image, mask, label, category_id, has_mask, metadata)
      - 'stage3': defect subclassification (image, category_id, defect_label_id, source_image_id, metadata)
      - 'few_shot': support/query samples with category_id & status
    """

    def __init__(
        self,
        manifest: Dict[str, Any],
        dataset_root: Path,
        split: str,
        task: str = "stage2",
        profile: Optional[Union[str, TransformProfile]] = None,
        image_size: int = 224,
        categories: Optional[Sequence[str]] = None,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.dataset_root = Path(dataset_root).expanduser().resolve()
        self.split = split
        self.task = task
        self.image_size = image_size

        if profile is None:
            if split in ("train_nominal", "adapt_anomaly", "train_defect", "seen_train"):
                profile = TransformProfile.TRAIN
            elif split in ("val_nominal", "val_anomaly", "val_defect", "seen_val"):
                profile = TransformProfile.VAL
            elif split in ("calib_nominal", "calib_anomaly"):
                profile = TransformProfile.CALIBRATION
            else:
                profile = TransformProfile.TEST

        self.transform = PairedTransform(profile=profile, image_size=image_size, normalize=True, seed=seed)

        cat_filter = set(categories) if categories is not None else None
        self.samples: List[Dict[str, Any]] = [
            s
            for s in manifest.get("samples", [])
            if s.get("experimental_split") == split
            and (cat_filter is None or s.get("category") in cat_filter)
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.samples[idx]
        img_path = self.dataset_root / rec["image_path"]
        img = Image.open(img_path).convert("RGB")

        mask_pil: Optional[Image.Image] = None
        if rec.get("has_mask") and rec.get("mask_path"):
            m_path = self.dataset_root / rec["mask_path"]
            if m_path.is_file():
                mask_pil = Image.open(m_path).convert("L")

        img_t, mask_t, meta = self.transform(img, mask_pil)
        if mask_t is None:
            mask_t = torch.zeros((1, self.image_size, self.image_size), dtype=torch.float32)

        status = rec["status"]
        binary_label = 0 if status == "normal" else (1 if status == "anomalous" else -1)

        return {
            "image": img_t,
            "mask": mask_t,
            "label": binary_label,
            "category": rec["category"],
            "category_id": int(rec["category_id"]),
            "defect_type": rec["defect_type"],
            "defect_label_id": int(rec["defect_label_id"]),
            "has_mask": bool(rec.get("has_mask", False)),
            "sample_id": rec["sample_id"],
            "source_image_id": rec["source_image_id"],
            "image_path": str(img_path),
            "transform_meta": meta.to_dict(),
        }


def collate_multi_category(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Collate heterogeneous multi-category samples cleanly (supports batch_size >= 1)."""
    return {
        "image": torch.stack([b["image"] for b in batch]),
        "mask": torch.stack([b["mask"] for b in batch]),
        "label": torch.tensor([b["label"] for b in batch], dtype=torch.long),
        "category": [b["category"] for b in batch],
        "category_id": torch.tensor([b["category_id"] for b in batch], dtype=torch.long),
        "defect_type": [b["defect_type"] for b in batch],
        "defect_label_id": torch.tensor([b["defect_label_id"] for b in batch], dtype=torch.long),
        "has_mask": torch.tensor([b["has_mask"] for b in batch], dtype=torch.bool),
        "sample_id": [b["sample_id"] for b in batch],
        "source_image_id": [b["source_image_id"] for b in batch],
        "image_path": [b["image_path"] for b in batch],
        "transform_meta": [b["transform_meta"] for b in batch],
    }


def make_dataloader(
    dataset: ManifestDataset,
    batch_size: int = 8,
    sampling: str = "deterministic",
    num_workers: int = 0,
    seed: int = 42,
    pin_memory: bool = False,
) -> DataLoader:
    """Create a DataLoader with explicit sampling strategy.

    sampling:
      - 'deterministic': shuffle=False, no resampling (required for val/calib/test)
      - 'natural': seeded random shuffle
      - 'category_balanced': WeightedRandomSampler balancing across categories
      - 'defect_balanced': WeightedRandomSampler balancing across (category, defect_type)
    """
    gen = torch.Generator()
    gen.manual_seed(seed)

    if sampling == "deterministic":
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_multi_category,
            num_workers=num_workers,
            worker_init_fn=seed_worker,
            pin_memory=pin_memory,
        )
    elif sampling == "natural":
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            generator=gen,
            collate_fn=collate_multi_category,
            num_workers=num_workers,
            worker_init_fn=seed_worker,
            pin_memory=pin_memory,
        )
    elif sampling in ("category_balanced", "defect_balanced"):
        if sampling == "category_balanced":
            keys = [s["category"] for s in dataset.samples]
        else:
            keys = [f"{s['category']}:{s['defect_type']}" for s in dataset.samples]
        counts = Counter(keys)
        weights = torch.tensor([1.0 / counts[k] for k in keys], dtype=torch.double)
        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True, generator=gen)
        return DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            collate_fn=collate_multi_category,
            num_workers=num_workers,
            worker_init_fn=seed_worker,
            pin_memory=pin_memory,
        )
    else:
        raise ValueError(f"Unknown sampling strategy: {sampling}")

