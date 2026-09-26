"""Stage 2 Training Entrypoint — Category-Conditioned Anomaly Localization Pipeline."""

import argparse
import csv
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import dotenv
import numpy as np
from scipy.ndimage import label as scipy_label
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
import yaml

# Add repository root to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from model.data.datasets import (
    AnomalySubsetDataset,
    get_real_anomaly_split,
    load_category_dataset,
    resolve_dataset_roots,
)
from model.data.synthetic_anomaly import SyntheticAnomalyTrainDataset
from model.losses import SegmentationLoss
from model.pipeline import Stage2Model


def load_config(config_path: Path) -> dict:
    """Load configuration from YAML file."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Collate batch items into tensors, guaranteeing non-None masks for nominal samples."""
    images = torch.stack([s["image"] for s in batch])
    _, _, H, W = images.shape

    masks = torch.stack([
        s["mask"] if s["mask"] is not None else torch.zeros((1, H, W), dtype=torch.float32)
        for s in batch
    ])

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


def compute_pro_score(
    predictions: np.ndarray,
    ground_truth: np.ndarray,
    max_step: int = 100,
    expect_fpr: float = 0.3,
) -> float:
    """Compute Per-Region Overlap (PRO) score up to expect_fpr (standard MVTec AD metric).

    Args:
        predictions: Anomaly score maps of shape [N, H, W] in [0, 1]
        ground_truth: Binary masks of shape [N, H, W] in {0, 1}
        max_step: Number of thresholds
        expect_fpr: Integration bound for False Positive Rate (default 0.3)

    Returns:
        float: PRO area under the curve normalized by expect_fpr
    """
    if ground_truth.sum() == 0:
        return 1.0

    # Find connected components for each anomalous sample
    region_labels = []
    num_regions_total = 0
    for i in range(len(ground_truth)):
        labeled, num_features = scipy_label(ground_truth[i])
        region_labels.append((labeled, num_features))
        num_regions_total += num_features

    if num_regions_total == 0:
        return 1.0

    min_th = float(predictions.min())
    max_th = float(predictions.max())
    thresholds = np.linspace(min_th, max_th, max_step)

    pros = []
    fprs = []

    num_neg_pixels = (ground_truth == 0).sum()

    for th in thresholds:
        binary_pred = (predictions >= th)

        # 1. FPR calculation on negative pixels
        fp_pixels = (binary_pred & (ground_truth == 0)).sum()
        fpr = fp_pixels / (num_neg_pixels + 1e-8)
        fprs.append(fpr)

        # 2. Region overlap on connected anomaly components
        region_overlap_sum = 0.0
        for i in range(len(ground_truth)):
            labeled, num_features = region_labels[i]
            for r_idx in range(1, num_features + 1):
                region_mask = (labeled == r_idx)
                region_area = region_mask.sum()
                overlap = (binary_pred[i] & region_mask).sum()
                region_overlap_sum += overlap / (region_area + 1e-8)

        pros.append(region_overlap_sum / (num_regions_total + 1e-8))

    pros = np.array(pros)
    fprs = np.array(fprs)

    # Sort by FPR
    order = np.argsort(fprs)
    fprs = fprs[order]
    pros = pros[order]

    # Keep only FPR <= expect_fpr
    valid_idx = fprs <= expect_fpr
    if valid_idx.sum() < 2:
        return 0.5

    fprs_valid = np.concatenate([[0.0], fprs[valid_idx], [expect_fpr]])
    pros_valid = np.concatenate([[0.0], pros[valid_idx], [pros[valid_idx][-1]]])

    pro_auc = np.trapz(pros_valid, fprs_valid) / expect_fpr
    return float(np.clip(pro_auc, 0.0, 1.0))


def evaluate_diagnostic_split(
    model: nn.Module,
    category: str,
    config: dict,
    device: torch.device,
) -> Tuple[float, float, float]:
    """Run diagnostic evaluation on the real finetune split + nominal test samples.

    Returns:
        Tuple of (image_auroc, pixel_auroc, aupro)
    """
    model.eval()

    # Load test split (contains nominal test samples)
    test_ds = load_category_dataset(category, split="test", config=config)
    good_indices = [i for i, s in enumerate(test_ds.samples) if s["label"] == 0]
    good_subset = AnomalySubsetDataset(test_ds, good_indices, subset_name="test_good")

    # Load held-out real finetune split (contains real anomalies)
    finetune_subset = get_real_anomaly_split(category, subset="finetune", config=config)

    # Combined diagnostic set: nominals + finetune real anomalies
    diag_samples = list(good_subset) + list(finetune_subset)

    image_labels = []
    image_scores = []
    pixel_preds = []
    pixel_gts = []

    with torch.no_grad():
        for sample in diag_samples:
            img = sample["image"].unsqueeze(0).to(device)
            out = model(img)

            anom_map = out["anomaly_map"].squeeze().cpu().numpy()  # [H, W]
            anom_score = out["anomaly_score"].item()

            lbl = int(sample["label"])
            mask = sample["mask"].squeeze().cpu().numpy() if sample["mask"] is not None else np.zeros_like(anom_map)

            image_labels.append(lbl)
            image_scores.append(anom_score)
            pixel_preds.append(anom_map)
            pixel_gts.append(mask.astype(np.uint8))

    image_labels_arr = np.array(image_labels)
    image_scores_arr = np.array(image_scores)

    # Image-level AUROC
    try:
        img_auroc = float(roc_auc_score(image_labels_arr, image_scores_arr))
    except Exception:
        img_auroc = 0.5

    # Pixel-level AUROC
    all_preds_flat = np.concatenate([p.flatten() for p in pixel_preds])
    all_gts_flat = np.concatenate([g.flatten() for g in pixel_gts])
    try:
        pixel_auroc = float(roc_auc_score(all_gts_flat, all_preds_flat))
    except Exception:
        pixel_auroc = 0.5

    # Pixel AUPRO
    pixel_preds_arr = np.stack(pixel_preds)
    pixel_gts_arr = np.stack(pixel_gts)
    aupro = compute_pro_score(pixel_preds_arr, pixel_gts_arr)

    return img_auroc, pixel_auroc, aupro


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
    micro_batch_size: int,
) -> Tuple[float, float, float]:
    """Execute one training epoch."""
    model.train()
    total_loss_accum = 0.0
    focal_loss_accum = 0.0
    dice_score_accum = 0.0
    num_batches = len(dataloader)

    for batch in dataloader:
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)

        batch_size = images.size(0)
        optimizer.zero_grad(set_to_none=True)

        # Micro-batch accumulation to guarantee zero OOM on constrained GPUs (e.g. 4GB GTX 1650)
        if batch_size > micro_batch_size:
            num_splits = int(np.ceil(batch_size / micro_batch_size))
            loss_val = 0.0
            focal_val = 0.0
            dice_val = 0.0

            for i in range(num_splits):
                sub_img = images[i * micro_batch_size : (i + 1) * micro_batch_size]
                sub_msk = masks[i * micro_batch_size : (i + 1) * micro_batch_size]

                out = model(sub_img)
                sub_loss, sub_met = loss_fn(out["anomaly_map"], sub_msk)
                scaled_loss = sub_loss * (sub_img.size(0) / batch_size)
                scaled_loss.backward()

                loss_val += sub_loss.item() * (sub_img.size(0) / batch_size)
                focal_val += sub_met["focal"] * (sub_img.size(0) / batch_size)
                dice_val += sub_met["dice_score"] * (sub_img.size(0) / batch_size)

            optimizer.step()
        else:
            out = model(images)
            loss, met = loss_fn(out["anomaly_map"], masks)
            loss.backward()
            optimizer.step()

            loss_val = loss.item()
            focal_val = met["focal"]
            dice_val = met["dice_score"]

        total_loss_accum += loss_val
        focal_loss_accum += focal_val
        dice_score_accum += dice_val

    return (
        total_loss_accum / max(1, num_batches),
        focal_loss_accum / max(1, num_batches),
        dice_score_accum / max(1, num_batches),
    )


def validate_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
) -> Tuple[float, float, float]:
    """Execute validation over the synthetic validation pool."""
    model.eval()
    total_loss_accum = 0.0
    focal_loss_accum = 0.0
    dice_score_accum = 0.0
    num_batches = len(dataloader)

    with torch.no_grad():
        for batch in dataloader:
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)

            out = model(images)
            loss, met = loss_fn(out["anomaly_map"], masks)

            total_loss_accum += loss.item()
            focal_loss_accum += met["focal"]
            dice_score_accum += met["dice_score"]

    return (
        total_loss_accum / max(1, num_batches),
        focal_loss_accum / max(1, num_batches),
        dice_score_accum / max(1, num_batches),
    )


def main():
    parser = argparse.ArgumentParser(description="Stage 2 Anomaly Localization Training")
    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Training batch size")
    parser.add_argument("--freeze-epochs", type=int, default=None, help="Number of epochs backbones stay frozen")
    parser.add_argument("--category", type=str, default=None, help="Product category")
    parser.add_argument("--smoke-test", action="store_true", help="Run a quick 2-epoch smoke test verification")
    args = parser.parse_args()

    dotenv.load_dotenv()
    config_file = ROOT_DIR / "model" / "config.yaml"
    config = load_config(config_file)

    category = args.category or os.getenv("PRODUCT_CATEGORY") or config.get("product", {}).get("category", "bottle")
    train_cfg = config.get("training", {})

    total_epochs = args.epochs or (3 if args.smoke_test else train_cfg.get("epochs", 30))
    freeze_epochs = args.freeze_epochs or (1 if args.smoke_test else train_cfg.get("freeze_backbone_epochs", 5))
    batch_size = args.batch_size or train_cfg.get("batch_size", 8)
    val_holdout_ratio = train_cfg.get("val_holdout_ratio", 0.1)
    seed = train_cfg.get("seed", 42)
    backbone_lr = float(train_cfg.get("backbone_lr", 1e-5))
    head_lr = float(train_cfg.get("head_lr", 1e-4))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    diag_every = 1 if args.smoke_test else train_cfg.get("diagnostic_eval_every", 5)

    ckpt_dir = ROOT_DIR / train_cfg.get("checkpoint_dir", "model/checkpoints")
    log_dir = ROOT_DIR / train_cfg.get("log_dir", "model/logs")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    # Device configuration
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        device = torch.device("cuda")
        dev_name = torch.cuda.get_device_name(0)
    else:
        device = torch.device("cpu")
        dev_name = "CPU"

    # Micro-batch size capped at 4 to ensure fit on 4GB VRAM
    micro_batch_size = 2 if (torch.cuda.is_available() and "1650" in dev_name) else 4

    print("=" * 75)
    print("Stage 2 — Category-Conditioned Anomaly Localization Training")
    print("=" * 75)
    print(f"Device               : {device} ({dev_name})")
    print(f"Product Category     : {category}")
    print(f"Total Epochs         : {total_epochs}")
    print(f"Backbone Freeze Plan : Epochs 1..{freeze_epochs} frozen -> unfreeze at Epoch {freeze_epochs + 1}")
    print(f"Batch Size           : {batch_size} (micro-batch: {micro_batch_size})")
    print(f"Learning Rates       : Head={head_lr:.1e}, Backbones={backbone_lr:.1e}")
    print(f"Checkpoint Directory : {ckpt_dir}")
    print(f"Log Directory        : {log_dir}")
    print("-" * 75)

    # -------------------------------------------------------------------------
    # 1. Split Nominal Training Set into Train Pool and Held-out Val Pool
    # -------------------------------------------------------------------------
    full_train_ds = load_category_dataset(category, split="train", config=config)
    num_good = len(full_train_ds)

    indices = list(range(num_good))
    rng = random.Random(seed)
    rng.shuffle(indices)

    num_val = max(1, int(round(num_good * val_holdout_ratio)))
    val_indices = sorted(indices[:num_val])
    train_indices = sorted(indices[num_val:])

    print(f"Data Splitting (seed={seed}, holdout={val_holdout_ratio*100:.0f}%):")
    print(f"  • Total nominal samples : {num_good}")
    print(f"  • Train pool            : {len(train_indices)} images")
    print(f"  • Held-out Val pool     : {len(val_indices)} images (strictly unseen in training)")

    train_pool = AnomalySubsetDataset(full_train_ds, train_indices, subset_name="train_pool")
    val_pool = AnomalySubsetDataset(full_train_ds, val_indices, subset_name="val_pool")

    # Wrap each pool in Synthetic Anomaly generator
    train_synth_ds = SyntheticAnomalyTrainDataset(
        base_dataset=train_pool,
        config=config,
        synthetic_anomaly_prob=config.get("dataset", {}).get("synthetic_anomaly_prob", 0.5),
    )
    val_synth_ds = SyntheticAnomalyTrainDataset(
        base_dataset=val_pool,
        config=config,
        synthetic_anomaly_prob=0.5,
    )

    num_workers = 2 if os.name != "nt" else 0
    train_loader = DataLoader(
        train_synth_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_synth_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    # -------------------------------------------------------------------------
    # 2. Build Model, Optimizer & Scheduler
    # -------------------------------------------------------------------------
    model = Stage2Model.from_config(config).to(device)
    model.freeze_backbones()
    print("\n✓ Model initialized with backbones FROZEN.")

    # Two parameter groups for AdamW
    backbone_params = []
    head_params = []
    for name, param in model.named_parameters():
        if "cnn_backbone" in name or "vit_backbone" in name:
            backbone_params.append(param)
        else:
            head_params.append(param)

    optimizer = AdamW([
        {"params": backbone_params, "lr": backbone_lr, "weight_decay": weight_decay},
        {"params": head_params, "lr": head_lr, "weight_decay": weight_decay},
    ])

    scheduler = CosineAnnealingLR(optimizer, T_max=total_epochs, eta_min=1e-6)

    loss_fn = SegmentationLoss(
        focal_weight=config.get("loss", {}).get("focal_weight", 1.0),
        dice_weight=config.get("loss", {}).get("dice_weight", 1.0),
        focal_alpha=config.get("loss", {}).get("focal_alpha", 0.25),
        focal_gamma=config.get("loss", {}).get("focal_gamma", 2.0),
    )

    # Setup CSV Logging
    csv_path = log_dir / "stage2_training_log.csv"
    csv_file = open(csv_path, "w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow([
        "epoch", "train_loss", "train_dice", "val_loss", "val_dice",
        "lr_head", "lr_backbone", "backbones_frozen", "diag_img_auroc", "diag_pixel_auroc", "diag_aupro"
    ])
    csv_file.flush()

    best_val_dice = -1.0
    print("-" * 75)
    print(f"Beginning training loop ({total_epochs} epochs)...")
    print(f"{'Epoch':<7} | {'Train Loss':<11} | {'Train Dice':<11} | {'Val Loss':<11} | {'Val Dice':<11} | {'Backbone'}")
    print("-" * 75)

    start_time = time.time()

    for epoch in range(1, total_epochs + 1):
        # 1. Backbone Freeze/Unfreeze transition check
        if epoch > freeze_epochs and model.are_backbones_frozen():
            model.unfreeze_backbones()
            print(f"  >>> [TRANSITION] Epoch {epoch}: Unfreezing CNN and ViT backbones for end-to-end tuning!")

        is_frozen = model.are_backbones_frozen()
        status_str = "FROZEN" if is_frozen else "TRAINABLE"

        # 2. Train epoch
        train_loss, train_focal, train_dice = train_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            micro_batch_size=micro_batch_size,
        )

        # 3. Validate epoch on synthetic validation pool
        val_loss, val_focal, val_dice = validate_epoch(
            model=model,
            dataloader=val_loader,
            loss_fn=loss_fn,
            device=device,
        )

        curr_lr_backbone = optimizer.param_groups[0]["lr"]
        curr_lr_head = optimizer.param_groups[1]["lr"]
        scheduler.step()

        # 4. Checkpoint management
        # Always save last.pt
        last_ckpt_path = ckpt_dir / "last.pt"
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_dice": val_dice,
            "val_loss": val_loss,
            "config": config,
        }, last_ckpt_path)

        is_best = val_dice > best_val_dice
        if is_best:
            best_val_dice = val_dice
            best_ckpt_path = ckpt_dir / "best.pt"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_dice": val_dice,
                "val_loss": val_loss,
                "config": config,
            }, best_ckpt_path)

        # 5. Diagnostic evaluation on real finetune split
        diag_img_auroc = ""
        diag_pixel_auroc = ""
        diag_aupro = ""

        if epoch % diag_every == 0 or epoch == total_epochs:
            img_auc, pix_auc, aupro_val = evaluate_diagnostic_split(
                model=model,
                category=category,
                config=config,
                device=device,
            )
            diag_img_auroc = f"{img_auc:.4f}"
            diag_pixel_auroc = f"{pix_auc:.4f}"
            diag_aupro = f"{aupro_val:.4f}"

            diag_msg = (
                f"      ↳ [DIAGNOSTIC ONLY — NOT USED FOR CHECKPOINTS] Real 'finetune' split: "
                f"Img-AUROC={img_auc:.4f}, Pix-AUROC={pix_auc:.4f}, AUPRO={aupro_val:.4f}"
            )
        else:
            diag_msg = None

        print(
            f"{epoch:<7} | {train_loss:<11.4f} | {train_dice:<11.4f} | {val_loss:<11.4f} | {val_dice:<11.4f} | {status_str}"
            + (" *" if is_best else "")
        )
        if diag_msg:
            print(diag_msg)

        # Write CSV log entry
        csv_writer.writerow([
            epoch, f"{train_loss:.5f}", f"{train_dice:.5f}", f"{val_loss:.5f}", f"{val_dice:.5f}",
            f"{curr_lr_head:.6f}", f"{curr_lr_backbone:.6f}", status_str,
            diag_img_auroc, diag_pixel_auroc, diag_aupro,
        ])
        csv_file.flush()

    csv_file.close()
    elapsed = time.time() - start_time

    print("-" * 75)
    print(f"Training completed in {elapsed:.1f}s!")
    print(f"  • Best Synthetic Val Dice : {best_val_dice:.4f}")
    print(f"  • Saved Checkpoints       : {ckpt_dir / 'best.pt'}, {ckpt_dir / 'last.pt'}")
    print(f"  • Training Log CSV        : {csv_path}")
    print("=" * 75)


if __name__ == "__main__":
    main()
