"""Stage 2 Fine-Tuning Entrypoint — Real-Anomaly Fine-Tuning with Frozen Backbones."""

import argparse
import csv
import os
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import dotenv
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import ConcatDataset, DataLoader, Dataset
import torchvision.transforms.functional as TF
import yaml

# Add repository root to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from model.data.datasets import (
    AnomalySubsetDataset,
    get_real_anomaly_split,
    load_category_dataset,
)
from model.losses import SegmentationLoss
from model.metrics import image_level_auroc, pixel_level_aupro, pixel_level_auroc
from model.pipeline import Stage2Model


def load_config(config_path: Path) -> dict:
    """Load configuration from YAML file."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


class RealSampleDataset(Dataset):
    """Wrapper that handles mask collation and optional synchronized light augmentation."""

    def __init__(self, base_dataset: Dataset, augment: bool = False) -> None:
        super().__init__()
        self.base_dataset = base_dataset
        self.augment = augment

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.base_dataset[idx]
        image = item["image"]
        mask = item["mask"]
        if mask is None:
            _, H, W = image.shape
            mask = torch.zeros((1, H, W), dtype=torch.float32)

        if self.augment:
            if random.random() > 0.5:
                image = TF.hflip(image)
                mask = TF.hflip(mask)
            if random.random() > 0.5:
                image = TF.vflip(image)
                mask = TF.vflip(mask)

        return {
            "image": image,
            "mask": mask,
            "label": item["label"],
            "defect_type": item["defect_type"],
            "category": item["category"],
            "image_path": item["image_path"],
        }


def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Collate batch items into tensors."""
    images = torch.stack([s["image"] for s in batch])
    masks = torch.stack([s["mask"] for s in batch])
    labels = torch.tensor([s["label"] for s in batch], dtype=torch.long)
    defect_types = [s["defect_type"] for s in batch]
    categories = [s["category"] for s in batch]
    image_paths = [s["image_path"] for s in batch]

    return {
        "image": images,
        "mask": masks,
        "label": labels,
        "defect_type": defect_types,
        "category": categories,
        "image_path": image_paths,
    }


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """Execute one training epoch on real fine-tuning data."""
    model.train()
    total_loss_accum = 0.0
    dice_score_accum = 0.0
    num_batches = len(dataloader)

    for batch in dataloader:
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)

        optimizer.zero_grad(set_to_none=True)
        out = model(images)
        loss, loss_dict = loss_fn(out["anomaly_map"], masks)

        loss.backward()
        optimizer.step()

        total_loss_accum += loss.item()
        dice_score_accum += loss_dict["dice_score"]

    avg_loss = total_loss_accum / max(1, num_batches)
    avg_dice = dice_score_accum / max(1, num_batches)
    return avg_loss, avg_dice


def evaluate_internal_val(
    model: nn.Module,
    dataloader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """Evaluate on the unaugmented held-out fine-tuning validation set."""
    model.eval()
    total_loss_accum = 0.0
    dice_score_accum = 0.0
    num_batches = len(dataloader)

    with torch.no_grad():
        for batch in dataloader:
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)

            out = model(images)
            loss, loss_dict = loss_fn(out["anomaly_map"], masks)

            total_loss_accum += loss.item()
            dice_score_accum += loss_dict["dice_score"]

    avg_loss = total_loss_accum / max(1, num_batches)
    avg_dice = dice_score_accum / max(1, num_batches)
    return avg_loss, avg_dice


def main():
    parser = argparse.ArgumentParser(description="Stage 2 Real-Anomaly Fine-Tuning")
    parser.add_argument("--config", type=str, default="model/config.yaml", help="Path to config file")
    parser.add_argument("--category", type=str, default=None, help="Product category")
    parser.add_argument("--init-checkpoint", type=str, default=None, help="Initial checkpoint path")
    parser.add_argument("--epochs", type=int, default=None, help="Number of fine-tuning epochs")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate")
    parser.add_argument("--patience", type=int, default=None, help="Early stopping patience")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size for fine-tuning")
    parser.add_argument("--protocol", type=str, default="P0_LEGACY", choices=["P0_LEGACY", "P2_FEW_SHOT"], help="Experimental protocol")
    parser.add_argument("--manifest", type=str, default=None, help="Path to deterministic manifest JSON")
    args = parser.parse_args()

    dotenv.load_dotenv()
    config_path = ROOT_DIR / args.config
    config = load_config(config_path)

    category = args.category or os.getenv("PRODUCT_CATEGORY") or config.get("product", {}).get("category", "bottle")
    ft_cfg = config.get("finetune", {})

    total_epochs = args.epochs or ft_cfg.get("epochs", 20)
    lr = args.lr or float(ft_cfg.get("lr", 3e-5))
    weight_decay = float(ft_cfg.get("weight_decay", 1e-4))
    val_holdout = ft_cfg.get("val_holdout", 5)
    patience = args.patience or ft_cfg.get("patience", 5)
    batch_size = args.batch_size
    seed = config.get("training", {}).get("seed", 42)

    # Resolve initial checkpoint path: default to last.pt copied to pretrained.pt
    init_ckpt_arg = args.init_checkpoint
    if init_ckpt_arg:
        init_ckpt_path = Path(init_ckpt_arg).resolve()
    else:
        # Check if pretrained.pt exists, else last.pt
        pretrained_cand = ROOT_DIR / "model/checkpoints/pretrained.pt"
        last_cand = ROOT_DIR / "model/checkpoints/last.pt"
        if not pretrained_cand.is_file() and last_cand.is_file():
            print(f"Creating backup copy of last.pt -> {pretrained_cand}...")
            shutil.copy2(str(last_cand), str(pretrained_cand))
        init_ckpt_path = pretrained_cand if pretrained_cand.is_file() else last_cand

    if not init_ckpt_path.is_file():
        raise FileNotFoundError(f"Initial checkpoint not found: {init_ckpt_path}")

    # Checkpoint and log destinations
    if args.protocol != "P0_LEGACY":
        if not args.manifest:
            raise ValueError(f"Protocol {args.protocol} requires --manifest <path>.")
        from model.data.datasets import resolve_dataset_roots
        from model.data.leakage import LeakageAuditor
        from model.data.samplers import ManifestDataset
        from model.data.split_manager import SplitManager

        manifest_data = SplitManager.load_manifest(Path(args.manifest))
        LeakageAuditor.assert_clean(manifest_data, expected_protocol=args.protocol)
        run_root = ROOT_DIR / "runs" / args.protocol / f"{category}_{manifest_data['manifest_hash'][:8]}"
        save_ckpt_path = run_root / "checkpoints" / "stage2_finetuned.pt"
        log_dir = run_root / "logs"
    else:
        manifest_data = None
        save_ckpt_path = ROOT_DIR / ft_cfg.get("checkpoint_path", "model/checkpoints/stage2_finetuned.pt")
        log_dir = ROOT_DIR / config.get("training", {}).get("log_dir", "model/logs")

    save_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    csv_path = log_dir / "stage2_finetune_log.csv"

    # Set random seeds for deterministic split
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Device configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    print("=" * 75)
    print("Stage 2 — Real-Anomaly Fine-Tuning Pipeline")
    print("=" * 75)
    print(f"Device               : {device} ({dev_name})")
    print(f"Product Category     : {category}")
    print(f"Initial Checkpoint   : {init_ckpt_path.name}")
    print(f"Fine-Tuning Epochs   : {total_epochs} (patience: {patience})")
    print(f"Learning Rate        : {lr:.1e} (weight decay: {weight_decay:.1e})")
    print(f"Batch Size           : {batch_size}")
    print(f"Output Checkpoint    : {save_ckpt_path}")
    print(f"Log CSV File         : {csv_path}")
    print("-" * 75)

    # -------------------------------------------------------------------------
    # 1. Dataset Construction
    # -------------------------------------------------------------------------
    if manifest_data is not None:
        ad1_root, _ = resolve_dataset_roots(config)
        cats_filter = None if category == "all" else [category]
        train_anom_ds = ManifestDataset(manifest_data, ad1_root, split="adapt_anomaly", categories=cats_filter, seed=seed)
        train_norm_ds = ManifestDataset(manifest_data, ad1_root, split="train_nominal", categories=cats_filter, seed=seed)
        val_anom_ds = ManifestDataset(manifest_data, ad1_root, split="val_anomaly", categories=cats_filter, seed=seed)
        train_dataset = ConcatDataset([train_anom_ds, train_norm_ds])
        val_dataset = val_anom_ds
        print(f"Clean {args.protocol} Data Partitioning (no test/good access):")
        print(f"  • Adapt Anomalies : {len(train_anom_ds)}")
        print(f"  • Train Normals   : {len(train_norm_ds)}")
        print(f"  • Val Anomalies   : {len(val_anom_ds)}")
    else:
        # Legacy P0_LEGACY path (preserved for historical reproducibility only)
        finetune_subset = get_real_anomaly_split(category, subset="finetune", config=config)
        num_ft_total = len(finetune_subset)
        if num_ft_total < val_holdout + 1:
            raise ValueError(f"Finetune split only has {num_ft_total} samples; cannot hold out {val_holdout}.")

        ft_indices = list(range(num_ft_total))
        rng = random.Random(seed)
        rng.shuffle(ft_indices)

        val_anom_indices = sorted(ft_indices[:val_holdout])
        train_anom_indices = sorted(ft_indices[val_holdout:])

        train_anom_subset = AnomalySubsetDataset(finetune_subset, train_anom_indices, subset_name="ft_train_anom")
        val_anom_subset = AnomalySubsetDataset(finetune_subset, val_anom_indices, subset_name="ft_val_anom")

        test_ds = load_category_dataset(category, split="test", config=config)
        good_indices = [i for i, s in enumerate(test_ds.samples) if s["label"] == 0]
        good_test_subset = AnomalySubsetDataset(test_ds, good_indices, subset_name="test_good_negatives")

        print(f"Data Partitioning (P0_LEGACY):")
        print(f"  • Real Anomalies (total) : {num_ft_total}")
        print(f"  • Training Anomalies     : {len(train_anom_subset)} images (augmented)")
        print(f"  • Nominal Negatives      : {len(good_test_subset)} images (real test/good, augmented)")
        print(f"  • Fine-Tuning Train Set  : {len(train_anom_subset) + len(good_test_subset)} images total")
        print(f"  • Internal Validation Set: {len(val_anom_subset)} images (real anomalies, unaugmented)")

        train_dataset = ConcatDataset([
            RealSampleDataset(train_anom_subset, augment=True),
            RealSampleDataset(good_test_subset, augment=True),
        ])
        val_dataset = RealSampleDataset(val_anom_subset, augment=False)

    num_workers = 2 if os.name != "nt" else 0
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    # -------------------------------------------------------------------------
    # 2. Model Initialization & Strict Backbone Freezing
    # -------------------------------------------------------------------------
    model = Stage2Model.from_config(config).to(device)
    print(f"\nLoading weights from initial checkpoint: {init_ckpt_path}...")
    ckpt_data = torch.load(str(init_ckpt_path), map_location=device)
    state_dict = ckpt_data.get("model_state_dict", ckpt_data)
    model.load_state_dict(state_dict)

    # Strictly freeze CNN and ViT backbones
    model.freeze_backbones()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    frozen_params = [p for p in model.parameters() if not p.requires_grad]
    num_trainable = sum(p.numel() for p in trainable_params)
    num_frozen = sum(p.numel() for p in frozen_params)

    print(f"✓ Model loaded successfully.")
    print(f"  • Trainable parameters (Projections, Gates, FPN, Head): {num_trainable:,}")
    print(f"  • Frozen parameters (ResNet-50 + Swin-Tiny backbones): {num_frozen:,}")

    # Optimizer on trainable parameters only
    optimizer = AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    loss_fn = SegmentationLoss(
        focal_weight=config.get("loss", {}).get("focal_weight", 1.0),
        dice_weight=config.get("loss", {}).get("dice_weight", 1.0),
        focal_alpha=config.get("loss", {}).get("focal_alpha", 0.25),
        focal_gamma=config.get("loss", {}).get("focal_gamma", 2.0),
    )

    # -------------------------------------------------------------------------
    # 3. Training Loop with Early Stopping on Internal Validation Dice
    # -------------------------------------------------------------------------
    csv_file = open(csv_path, mode="w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow([
        "epoch", "train_loss", "train_dice", "val_loss", "val_dice", "lr", "patience_counter", "status"
    ])
    csv_file.flush()

    print("\nBeginning fine-tuning loop...")
    print("-" * 75)
    print(f"{'Epoch':<7} | {'Train Loss':<11} | {'Train Dice':<11} | {'Val Loss':<11} | {'Val Dice':<11} | {'Status'}")
    print("-" * 75)

    best_val_dice = -1.0
    patience_counter = 0
    start_time = time.time()

    for epoch in range(1, total_epochs + 1):
        train_loss, train_dice = train_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
        )

        val_loss, val_dice = evaluate_internal_val(
            model=model,
            dataloader=val_loader,
            loss_fn=loss_fn,
            device=device,
        )

        # Check early stopping / best checkpoint condition
        is_best = False
        if val_dice > best_val_dice + 1e-4:
            best_val_dice = val_dice
            patience_counter = 0
            is_best = True
            status_str = "BEST *"

            # Save best checkpoint
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_dice": val_dice,
                "val_loss": val_loss,
                "best_val_dice": best_val_dice,
                "config": config,
                "category": category,
            }, save_ckpt_path)
        else:
            patience_counter += 1
            status_str = f"wait ({patience_counter}/{patience})"

        print(
            f"{epoch:<7} | {train_loss:<11.4f} | {train_dice:<11.4f} | {val_loss:<11.4f} | {val_dice:<11.4f} | {status_str}"
        )

        csv_writer.writerow([
            epoch, f"{train_loss:.5f}", f"{train_dice:.5f}", f"{val_loss:.5f}", f"{val_dice:.5f}",
            f"{lr:.6f}", patience_counter, status_str
        ])
        csv_file.flush()

        if patience_counter >= patience:
            print(f"\n>>> Early stopping triggered: validation Dice did not improve for {patience} consecutive epochs.")
            break

    csv_file.close()
    elapsed = time.time() - start_time

    print("-" * 75)
    print(f"Fine-tuning completed in {elapsed:.1f}s!")
    print(f"  • Best Internal Val Dice : {best_val_dice:.4f}")
    print(f"  • Saved Checkpoint       : {save_ckpt_path}")
    print(f"  • Training Log CSV       : {csv_path}")
    print("=" * 75)


if __name__ == "__main__":
    main()
