"""MVTec AD and MVTec AD 2 dataset loaders for one-class industrial anomaly detection.

Implements shared sample contract, base dataset abstractions, automatic root detection,
and deterministic held-out real-anomaly partitioning.
"""

from abc import ABC, abstractmethod
import json
import os
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import dotenv
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF
import yaml

# Standard ImageNet normalization statistics expected by timm backbones (ResNet, Swin, etc.)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def denormalize_imagenet(tensor: torch.Tensor) -> torch.Tensor:
    """Denormalize an ImageNet-normalized tensor back to [0.0, 1.0] range.

    Args:
        tensor: Tensor of shape [C, H, W] or [B, C, H, W]

    Returns:
        torch.Tensor clamped to [0.0, 1.0]
    """
    mean = torch.tensor(IMAGENET_MEAN, dtype=tensor.dtype, device=tensor.device)
    std = torch.tensor(IMAGENET_STD, dtype=tensor.dtype, device=tensor.device)

    if tensor.dim() == 3:
        mean = mean.view(3, 1, 1)
        std = std.view(3, 1, 1)
    elif tensor.dim() == 4:
        mean = mean.view(1, 3, 1, 1)
        std = std.view(1, 3, 1, 1)

    return torch.clamp(tensor * std + mean, 0.0, 1.0)


def _get_config_val(config: Any, path: str, default: Any = None) -> Any:
    """Helper to safely retrieve nested keys from dict, OmegaConf, or Namespace."""
    if config is None:
        return default
    keys = path.split(".")
    curr = config
    for k in keys:
        if isinstance(curr, dict):
            curr = curr.get(k, None)
        elif hasattr(curr, k):
            curr = getattr(curr, k)
        else:
            return default
        if curr is None:
            return default
    return curr


def resolve_dataset_roots(config: Optional[Any] = None) -> Tuple[Optional[Path], Optional[Path]]:
    """Resolve MVTEC_AD_ROOT and MVTEC_AD2_ROOT from config or .env."""
    dotenv.load_dotenv()

    ad1_root = _get_config_val(config, "dataset.mvtec_ad_root") or os.getenv("MVTEC_AD_ROOT")
    ad2_root = _get_config_val(config, "dataset.mvtec_ad2_root") or os.getenv("MVTEC_AD2_ROOT")

    p_ad1 = Path(ad1_root).expanduser().resolve() if ad1_root else None
    p_ad2 = Path(ad2_root).expanduser().resolve() if ad2_root else None

    return p_ad1, p_ad2


class BaseCategoryDataset(Dataset, ABC):
    """Abstract base dataset for industrial defect detection.

    Every concrete dataset conforming to this contract yields samples as a dictionary:
    {
        "image": Tensor[C, H, W] (ImageNet-normalized float32),
        "mask": Tensor[1, H, W] (binary float32 with values in {0.0, 1.0}) or None,
        "label": int (0 for normal, 1 for anomalous),
        "defect_type": str ("good" or specific anomaly name),
        "category": str (e.g. "bottle"),
        "image_path": str (path to image file)
    }
    """

    def __init__(
        self,
        category_dir: Path,
        category: str,
        split: str = "train",
        image_size: Union[int, Tuple[int, int]] = 256,
        light_aug: bool = True,
        normalize: bool = True,
    ) -> None:
        super().__init__()
        self.category_dir = Path(category_dir).resolve()
        self.category = str(category)
        self.split = split.lower()
        self.light_aug = light_aug and (self.split == "train")
        self.normalize = normalize

        if isinstance(image_size, int):
            self.image_size = (image_size, image_size)
        else:
            self.image_size = (int(image_size[0]), int(image_size[1]))

        self.samples: List[Dict[str, Any]] = self._find_samples()

    @abstractmethod
    def _find_samples(self) -> List[Dict[str, Any]]:
        """Index images and ground-truth masks according to dataset folder structure."""
        raise NotImplementedError

    def __len__(self) -> int:
        return len(self.samples)

    def get_raw_image(self, idx: int) -> Image.Image:
        """Retrieve raw PIL image before transforms."""
        sample = self.samples[idx]
        return Image.open(sample["image_path"]).convert("RGB")

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        image_path = sample["image_path"]
        mask_path = sample.get("mask_path")

        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L") if (mask_path and os.path.isfile(mask_path)) else None

        # Light data augmentation for nominal train split only (never create defect-like artifacts)
        if self.light_aug:
            if random.random() > 0.5:
                image = TF.hflip(image)
                if mask is not None:
                    mask = TF.hflip(mask)
            if random.random() > 0.5:
                image = TF.vflip(image)
                if mask is not None:
                    mask = TF.vflip(mask)

        # Spatial resize
        image = TF.resize(image, list(self.image_size), interpolation=TF.InterpolationMode.BILINEAR)
        image = TF.to_tensor(image)  # [3, H, W] in [0.0, 1.0]

        if self.normalize:
            image = TF.normalize(image, mean=IMAGENET_MEAN, std=IMAGENET_STD)

        if mask is not None:
            mask = TF.resize(mask, list(self.image_size), interpolation=TF.InterpolationMode.NEAREST)
            mask = TF.to_tensor(mask)  # [1, H, W] in [0.0, 1.0]
            mask = (mask > 0.5).float()
        else:
            mask = None

        return {
            "image": image,
            "mask": mask,
            "label": int(sample["label"]),
            "defect_type": str(sample["defect_type"]),
            "category": self.category,
            "image_path": str(image_path),
        }


class MVTecAD1Dataset(BaseCategoryDataset):
    """MVTec Anomaly Detection (AD1) concrete loader.

    Folder layout:
      <category_dir>/
        ├── train/good/*.png
        ├── test/
        │   ├── good/*.png
        │   └── <defect_type>/*.png
        └── ground_truth/
            └── <defect_type>/<stem>_mask.png
    """

    def _find_samples(self) -> List[Dict[str, Any]]:
        samples: List[Dict[str, Any]] = []

        if self.split == "train":
            good_dir = self.category_dir / "train" / "good"
            if not good_dir.is_dir():
                raise FileNotFoundError(f"MVTec AD1 train folder not found: {good_dir}")
            for p in sorted(good_dir.glob("*.png")):
                samples.append({
                    "image_path": str(p),
                    "mask_path": None,
                    "label": 0,
                    "defect_type": "good",
                    "category": self.category,
                    "rel_path": str(p.relative_to(self.category_dir)),
                })
        elif self.split in ("test", "val", "validation"):
            test_dir = self.category_dir / "test"
            gt_dir = self.category_dir / "ground_truth"
            if not test_dir.is_dir():
                raise FileNotFoundError(f"MVTec AD1 test folder not found: {test_dir}")

            # Subfolders in test/
            for subtype_dir in sorted(test_dir.iterdir()):
                if not subtype_dir.is_dir():
                    continue
                defect_name = subtype_dir.name
                if defect_name == "good":
                    for p in sorted(subtype_dir.glob("*.png")):
                        samples.append({
                            "image_path": str(p),
                            "mask_path": None,
                            "label": 0,
                            "defect_type": "good",
                            "category": self.category,
                            "rel_path": str(p.relative_to(self.category_dir)),
                        })
                else:
                    for p in sorted(subtype_dir.glob("*.png")):
                        stem = p.stem
                        # Mask naming: either <stem>_mask.png or <stem>.png
                        mask_cand = gt_dir / defect_name / f"{stem}_mask.png"
                        if not mask_cand.is_file():
                            mask_cand = gt_dir / defect_name / f"{stem}.png"

                        samples.append({
                            "image_path": str(p),
                            "mask_path": str(mask_cand) if mask_cand.is_file() else None,
                            "label": 1,
                            "defect_type": defect_name,
                            "category": self.category,
                            "rel_path": str(p.relative_to(self.category_dir)),
                        })
        else:
            raise ValueError(f"Unknown split '{self.split}' for MVTec AD1. Expected 'train' or 'test'.")

        return samples


class MVTecAD2Dataset(BaseCategoryDataset):
    """MVTec AD 2 concrete loader.

    Folder layout:
      <category_dir>/
        ├── train/good/*.png
        ├── validation/good/*.png
        ├── test_public/
        │   ├── good/*.png
        │   ├── bad/*.png
        │   └── ground_truth/bad/<stem>_mask.png
        ├── test_private/*.png
        └── test_private_mixed/*.png
    """

    def _find_samples(self) -> List[Dict[str, Any]]:
        samples: List[Dict[str, Any]] = []

        if self.split == "train":
            good_dir = self.category_dir / "train" / "good"
            if not good_dir.is_dir():
                raise FileNotFoundError(f"MVTec AD2 train folder not found: {good_dir}")
            for p in sorted(good_dir.glob("*.png")):
                samples.append({
                    "image_path": str(p),
                    "mask_path": None,
                    "label": 0,
                    "defect_type": "good",
                    "category": self.category,
                    "rel_path": str(p.relative_to(self.category_dir)),
                })
        elif self.split in ("val", "validation"):
            val_dir = self.category_dir / "validation" / "good"
            if not val_dir.is_dir():
                raise FileNotFoundError(f"MVTec AD2 validation folder not found: {val_dir}")
            for p in sorted(val_dir.glob("*.png")):
                samples.append({
                    "image_path": str(p),
                    "mask_path": None,
                    "label": 0,
                    "defect_type": "good",
                    "category": self.category,
                    "rel_path": str(p.relative_to(self.category_dir)),
                })
        elif self.split == "test":
            pub_test = self.category_dir / "test_public"
            if not pub_test.is_dir():
                raise FileNotFoundError(f"MVTec AD2 test_public folder not found: {pub_test}")

            # Good samples in test_public
            good_dir = pub_test / "good"
            if good_dir.is_dir():
                for p in sorted(good_dir.glob("*.png")):
                    samples.append({
                        "image_path": str(p),
                        "mask_path": None,
                        "label": 0,
                        "defect_type": "good",
                        "category": self.category,
                        "rel_path": str(p.relative_to(self.category_dir)),
                    })

            # Bad samples in test_public
            bad_dir = pub_test / "bad"
            gt_dir = pub_test / "ground_truth" / "bad"
            if bad_dir.is_dir():
                for p in sorted(bad_dir.glob("*.png")):
                    stem = p.stem
                    mask_cand = gt_dir / f"{stem}_mask.png"
                    if not mask_cand.is_file():
                        mask_cand = gt_dir / f"{stem}.png"

                    samples.append({
                        "image_path": str(p),
                        "mask_path": str(mask_cand) if mask_cand.is_file() else None,
                        "label": 1,
                        "defect_type": "bad",
                        "category": self.category,
                        "rel_path": str(p.relative_to(self.category_dir)),
                    })
        else:
            raise ValueError(f"Unknown split '{self.split}' for MVTec AD2. Expected 'train', 'val', or 'test'.")

        return samples


def load_category_dataset(
    category: str,
    split: str = "train",
    config: Optional[Any] = None,
    image_size: Optional[Union[int, Tuple[int, int]]] = None,
    light_aug: bool = True,
    normalize: bool = True,
) -> BaseCategoryDataset:
    """Factory function automatically discovering whether a category belongs to MVTec AD1 or AD2.

    Args:
        category: Category name (e.g. 'bottle', 'can', 'sheet_metal').
        split: 'train', 'val', or 'test'.
        config: Optional configuration dictionary or object.
        image_size: Optional override for image resolution (default from config or 256).
        light_aug: Whether to apply light flip augmentation on train split.
        normalize: Whether to apply ImageNet normalization.

    Returns:
        Instantiated BaseCategoryDataset (MVTecAD1Dataset or MVTecAD2Dataset).
    """
    p_ad1, p_ad2 = resolve_dataset_roots(config)

    if image_size is None:
        cfg_size = _get_config_val(config, "dataset.image_size", 256)
        image_size = cfg_size

    # Check AD1 first
    if p_ad1 and (p_ad1 / category).is_dir():
        return MVTecAD1Dataset(
            category_dir=p_ad1 / category,
            category=category,
            split=split,
            image_size=image_size,
            light_aug=light_aug,
            normalize=normalize,
        )

    # Check AD2 next
    if p_ad2 and (p_ad2 / category).is_dir():
        return MVTecAD2Dataset(
            category_dir=p_ad2 / category,
            category=category,
            split=split,
            image_size=image_size,
            light_aug=light_aug,
            normalize=normalize,
        )

    checked_paths = []
    if p_ad1:
        checked_paths.append(str(p_ad1 / category))
    if p_ad2:
        checked_paths.append(str(p_ad2 / category))

    raise FileNotFoundError(
        f"Category '{category}' was not found in either MVTec AD root.\n"
        f"Checked: {checked_paths}\n"
        "Ensure MVTEC_AD_ROOT and/or MVTEC_AD2_ROOT are properly configured in .env or config."
    )


class AnomalySubsetDataset(Dataset):
    """Restricted dataset wrapping specific sample indices from a BaseCategoryDataset."""

    def __init__(self, base_dataset: BaseCategoryDataset, indices: List[int], subset_name: str) -> None:
        super().__init__()
        self.base_dataset = base_dataset
        self.indices = list(indices)
        self.subset_name = str(subset_name)
        self.category = getattr(base_dataset, "category", "")
        self.normalize = getattr(base_dataset, "normalize", True)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.base_dataset[self.indices[idx]]

    def get_raw_image(self, idx: int) -> Image.Image:
        return self.base_dataset.get_raw_image(self.indices[idx])


def partition_real_anomalies(
    category: str,
    config: Optional[Any] = None,
    splits_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Deterministically partition test anomalous samples into finetune, subclassifier, and benchmark.

    Persists the resulting assignment into:
      model/data/splits/<category>_real_anomaly_split.json

    Ratio and random seed come from config.yaml real_anomaly_split block:
      finetune: 0.4, subclassifier: 0.4, benchmark: 0.2, seed: 42
    """
    if splits_dir is None:
        # Default to model/data/splits relative to repository root
        module_dir = Path(__file__).resolve().parent
        splits_dir = module_dir / "splits"
    else:
        splits_dir = Path(splits_dir)

    splits_dir.mkdir(parents=True, exist_ok=True)
    split_file = splits_dir / f"{category}_real_anomaly_split.json"

    # Reuse persisted split if already present
    if split_file.is_file():
        with open(split_file, "r") as f:
            return json.load(f)

    # Load test dataset to extract anomalous images
    test_ds = load_category_dataset(category, split="test", config=config)

    # Filter anomaly indices and group by defect subtype for stratified partitioning
    anom_indices_by_type: Dict[str, List[int]] = {}
    for idx, sample in enumerate(test_ds.samples):
        if sample["label"] == 1:
            dtype = sample["defect_type"]
            anom_indices_by_type.setdefault(dtype, []).append(idx)

    seed = _get_config_val(config, "dataset.real_anomaly_split.seed", 42)
    finetune_ratio = _get_config_val(config, "dataset.real_anomaly_split.finetune", 0.4)
    subclass_ratio = _get_config_val(config, "dataset.real_anomaly_split.subclassifier", 0.4)
    bench_ratio = _get_config_val(config, "dataset.real_anomaly_split.benchmark", 0.2)

    rng = random.Random(seed)

    finetune_rel_paths: List[str] = []
    subclass_rel_paths: List[str] = []
    bench_rel_paths: List[str] = []

    for dtype, idx_list in sorted(anom_indices_by_type.items()):
        # Sort paths for guaranteed deterministic starting point before shuffle
        sorted_indices = sorted(idx_list, key=lambda i: test_ds.samples[i]["rel_path"])
        shuffled = list(sorted_indices)
        rng.shuffle(shuffled)

        n = len(shuffled)
        n_finetune = int(round(n * finetune_ratio))
        n_subclass = int(round(n * subclass_ratio))
        # Ensure benchmark gets at least 1 sample if n >= 3
        if n >= 3 and (n - n_finetune - n_subclass) < 1:
            if n_finetune >= n_subclass and n_finetune > 1:
                n_finetune -= 1
            elif n_subclass > 1:
                n_subclass -= 1
        n_bench = n - n_finetune - n_subclass

        sub_ft = shuffled[:n_finetune]
        sub_sc = shuffled[n_finetune : n_finetune + n_subclass]
        sub_bm = shuffled[n_finetune + n_subclass :]

        for i in sub_ft:
            finetune_rel_paths.append(test_ds.samples[i]["rel_path"])
        for i in sub_sc:
            subclass_rel_paths.append(test_ds.samples[i]["rel_path"])
        for i in sub_bm:
            bench_rel_paths.append(test_ds.samples[i]["rel_path"])

    record = {
        "category": category,
        "seed": seed,
        "ratios": {
            "finetune": finetune_ratio,
            "subclassifier": subclass_ratio,
            "benchmark": bench_ratio,
        },
        "counts": {
            "finetune": len(finetune_rel_paths),
            "subclassifier": len(subclass_rel_paths),
            "benchmark": len(bench_rel_paths),
            "total_anomalies": len(finetune_rel_paths) + len(subclass_rel_paths) + len(bench_rel_paths),
        },
        "splits": {
            "finetune": sorted(finetune_rel_paths),
            "subclassifier": sorted(subclass_rel_paths),
            "benchmark": sorted(bench_rel_paths),
        },
    }

    with open(split_file, "w") as f:
        json.dump(record, f, indent=2)

    return record


def get_real_anomaly_split(
    category: str,
    subset: str,
    config: Optional[Any] = None,
) -> AnomalySubsetDataset:
    """Read persisted real-anomaly partition and return a dataset restricted to the requested subset.

    Args:
        category: Product category (e.g. 'bottle').
        subset: One of 'finetune', 'subclassifier', 'benchmark'.
        config: Optional configuration dictionary or object.

    Returns:
        AnomalySubsetDataset restricted strictly to that subset.
    """
    valid_subsets = ("finetune", "subclassifier", "benchmark")
    if subset not in valid_subsets:
        raise ValueError(f"subset '{subset}' must be one of {valid_subsets}")

    partition = partition_real_anomalies(category, config=config)
    target_rel_paths: Set[str] = set(partition["splits"][subset])

    test_ds = load_category_dataset(category, split="test", config=config)
    matched_indices = [
        idx for idx, s in enumerate(test_ds.samples) if s["rel_path"] in target_rel_paths
    ]

    return AnomalySubsetDataset(test_ds, matched_indices, subset_name=subset)


def get_pretraining_pools(
    category: str,
    config: Optional[Any] = None,
) -> Tuple[AnomalySubsetDataset, AnomalySubsetDataset]:
    """Deterministically partition the nominal train dataset into train and held-out validation pools.

    Args:
        category: Product category (e.g. 'bottle').
        config: Configuration dictionary or object containing training.seed and training.val_holdout_ratio.

    Returns:
        Tuple of (train_pool, val_pool) as AnomalySubsetDataset instances.
    """
    seed = int(_get_config_val(config, "training.seed", 42))
    val_holdout_ratio = float(_get_config_val(config, "training.val_holdout_ratio", 0.1))

    full_train_ds = load_category_dataset(category, split="train", config=config, light_aug=True)
    full_val_ds = load_category_dataset(category, split="train", config=config, light_aug=False)
    num_good = len(full_train_ds)

    indices = list(range(num_good))
    rng = random.Random(seed)
    rng.shuffle(indices)

    num_val = max(1, int(round(num_good * val_holdout_ratio)))
    val_indices = sorted(indices[:num_val])
    train_indices = sorted(indices[num_val:])

    train_pool = AnomalySubsetDataset(full_train_ds, train_indices, subset_name="train_pool")
    val_pool = AnomalySubsetDataset(full_val_ds, val_indices, subset_name="val_pool")

    return train_pool, val_pool


def get_pretraining_val_pool(
    category: str,
    config: Optional[Any] = None,
) -> AnomalySubsetDataset:
    """Return the held-out nominal images reserved for pretraining validation (strictly unseen by gradient updates).

    Args:
        category: Product category (e.g. 'bottle').
        config: Configuration dictionary or object.

    Returns:
        AnomalySubsetDataset of held-out nominal pretraining validation images.
    """
    _, val_pool = get_pretraining_pools(category, config=config)
    return val_pool

