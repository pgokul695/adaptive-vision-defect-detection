"""Overfit test on a tiny fixed batch to verify loss calculation, gradient flow, and convergence."""

import os
from pathlib import Path
import sys

import dotenv
import torch
import torch.nn as nn
from torch.optim import AdamW
import yaml

# Add workspace root to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from model.data.datasets import load_category_dataset
from model.data.synthetic_anomaly import SyntheticAnomalyTrainDataset
from model.losses import SegmentationLoss
from model.pipeline import Stage2Model


def load_config() -> dict:
    config_path = ROOT_DIR / "model" / "config.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def main():
    print("=" * 70)
    print("Stage 2 Model — Tiny Batch Overfit Verification Test")
    print("=" * 70)

    dotenv.load_dotenv()
    config = load_config()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        device = torch.device("cuda")
        dev_name = torch.cuda.get_device_name(0)
    else:
        device = torch.device("cpu")
        dev_name = "CPU"

    print(f"Device: {device} ({dev_name})")

    category = os.getenv("PRODUCT_CATEGORY") or config.get("product", {}).get("category", "bottle")
    image_size = config.get("dataset", {}).get("image_size", 224)

    # 1. Load category train dataset and wrap in synthetic anomaly generator
    base_ds = load_category_dataset(category, split="train", config=config)
    torch.manual_seed(42)
    synth_ds = SyntheticAnomalyTrainDataset(base_ds, config=config, synthetic_anomaly_prob=1.0)

    # Extract 2 synthetic defect samples
    batch_images = []
    batch_masks = []
    sample_types = []

    for i in range(2):
        s = synth_ds[i]
        batch_images.append(s["image"])
        m = s["mask"] if s["mask"] is not None else torch.zeros((1, image_size, image_size), dtype=torch.float32)
        batch_masks.append(m)
        sample_types.append(s["defect_type"])

    images = torch.stack(batch_images).to(device)  # [2, 3, 224, 224]
    masks = torch.stack(batch_masks).to(device)    # [2, 1, 224, 224]

    print(f"Batch loaded: {len(batch_images)} samples {sample_types}")
    print(f"Images shape: {list(images.shape)}, Masks shape: {list(masks.shape)}")
    print(f"Positive mask pixels: {masks.sum().item():.0f}")
    print("-" * 70)

    # 2. Instantiate Stage 2 Model with unfrozen backbones for overfit check
    model = Stage2Model.from_config(config).to(device)
    model.unfreeze_backbones()
    model.train()

    loss_fn = SegmentationLoss(
        focal_weight=config.get("loss", {}).get("focal_weight", 1.0),
        dice_weight=config.get("loss", {}).get("dice_weight", 1.0),
        focal_alpha=config.get("loss", {}).get("focal_alpha", 0.25),
        focal_gamma=config.get("loss", {}).get("focal_gamma", 2.0),
    )

    optimizer = AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)

    total_steps = 100
    print(f"Training on fixed batch for {total_steps} steps (logging every 20 steps)...")
    print(f"{'Step':<8} | {'Total Loss':<12} | {'Focal Loss':<12} | {'Dice Loss':<12} | {'Dice Score':<12}")
    print("-" * 70)

    for step in range(1, total_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        out = model(images)
        pred_map = out["anomaly_map"]

        loss, metrics = loss_fn(pred_map, masks)
        loss.backward()
        optimizer.step()

        if step == 1 or step % 20 == 0:
            print(
                f"{step:<8} | {loss.item():<12.5f} | {metrics['focal']:<12.5f} | "
                f"{metrics['dice']:<12.5f} | {metrics['dice_score']:<12.5f}"
            )

    print("-" * 70)
    final_loss = loss.item()
    final_dice = metrics["dice_score"]

    print(f"Final Step {total_steps}: Loss = {final_loss:.5f}, Dice Score = {final_dice:.5f}")

    if final_dice > 0.85:
        print("✓ SUCCESS: Overfit test passed! Gradients and loss functions converge cleanly.")
        print("=" * 70)
    else:
        print("✗ WARNING: Model did not achieve target Dice > 0.85 on tiny batch.")
        sys.exit(1)


if __name__ == "__main__":
    main()
