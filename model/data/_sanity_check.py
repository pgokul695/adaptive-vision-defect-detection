"""Sanity check script for data loaders, synthetic anomaly generator, and real-anomaly partitioning."""

import os
from pathlib import Path
import sys

import cv2
import dotenv
import numpy as np
from PIL import Image
import torch
import yaml

# Add workspace root to sys.path so 'model' package imports work cleanly
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))

from model.data.datasets import (
    denormalize_imagenet,
    get_real_anomaly_split,
    load_category_dataset,
    partition_real_anomalies,
    resolve_dataset_roots,
)
from model.data.synthetic_anomaly import (
    SyntheticAnomalyTrainDataset,
    cutpaste_anomaly,
    draem_anomaly,
)


def load_config(config_path: Path) -> dict:
    """Load model/config.yaml."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def save_overlay_preview(
    image_tensor: torch.Tensor,
    mask_tensor: torch.Tensor,
    output_path: Path,
    defect_name: str = "synthetic",
) -> None:
    """Save a side-by-side visualization: [Synthetic Image | Anomaly Mask | Blended Red Overlay]."""
    # 1. Denormalize to [0, 1] RGB
    denorm = denormalize_imagenet(image_tensor).cpu().numpy().transpose(1, 2, 0)
    rgb_uint8 = np.clip(denorm * 255.0, 0, 255).astype(np.uint8)

    # 2. Mask to uint8
    if mask_tensor is not None:
        mask_np = mask_tensor.squeeze().cpu().numpy()
        mask_uint8 = np.clip(mask_np * 255.0, 0, 255).astype(np.uint8)
    else:
        h, w = rgb_uint8.shape[:2]
        mask_uint8 = np.zeros((h, w), dtype=np.uint8)

    # 3. Create semi-transparent overlay (red highlight on anomalous pixels + boundary)
    overlay = rgb_uint8.copy()
    red_mask = mask_uint8 > 127
    overlay[red_mask] = (
        overlay[red_mask].astype(np.float32) * 0.45
        + np.array([255, 30, 30], dtype=np.float32) * 0.55
    ).astype(np.uint8)

    # Draw yellow contour around defect boundaries for high-contrast clarity
    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (255, 230, 0), 2)

    # Convert grayscale mask to 3-channel
    mask_rgb = cv2.cvtColor(mask_uint8, cv2.COLOR_GRAY2RGB)

    # Combine side-by-side: [Original Image, Ground Truth Mask, Overlay]
    triptych = np.hstack([rgb_uint8, mask_rgb, overlay])
    img = Image.fromarray(triptych)
    img.save(output_path)


def main():
    print("=" * 70)
    print("Adaptive Vision Defect Detection — Data Layer Sanity Check")
    print("=" * 70)

    dotenv.load_dotenv()
    config_file = ROOT_DIR / "model" / "config.yaml"
    config = load_config(config_file)

    p_ad1, p_ad2 = resolve_dataset_roots(config)
    category = os.getenv("PRODUCT_CATEGORY") or config.get("product", {}).get("category", "bottle")

    print(f"Active Category : {category}")
    print(f"MVTEC_AD_ROOT   : {p_ad1}")
    print(f"MVTEC_AD2_ROOT  : {p_ad2}")
    print("-" * 70)

    # -------------------------------------------------------------------------
    # 1. Load Train Split (Good images only)
    # -------------------------------------------------------------------------
    print(f"\n[1/4] Loading train split for category '{category}'...")
    train_ds = load_category_dataset(category, split="train", config=config)
    print(f"  ✓ Train dataset loaded successfully: {len(train_ds)} samples")
    sample_train = train_ds[0]
    print(f"  ✓ Sample 0 inspection:")
    print(f"      - Image Tensor : shape={list(sample_train['image'].shape)}, dtype={sample_train['image'].dtype}")
    print(f"      - Mask Tensor  : {sample_train['mask']} (expected None for train)")
    print(f"      - Label        : {sample_train['label']} (expected 0)")
    print(f"      - Defect Type  : '{sample_train['defect_type']}' (expected 'good')")
    print(f"      - Category     : '{sample_train['category']}'")
    print(f"      - File Path    : {Path(sample_train['image_path']).name}")

    # Verify strict nominal protocol
    anom_in_train = sum(1 for s in train_ds.samples if s["label"] != 0)
    assert anom_in_train == 0, f"DATA LEAKAGE: Found {anom_in_train} non-good samples in train split!"
    print(f"  ✓ One-class check: 0 anomalies in train split (100% defect-free)")

    # -------------------------------------------------------------------------
    # 2. Load Test Split (Labeled anomalies + test nominals)
    # -------------------------------------------------------------------------
    print(f"\n[2/4] Loading test split for category '{category}'...")
    test_ds = load_category_dataset(category, split="test", config=config)
    print(f"  ✓ Test dataset loaded successfully: {len(test_ds)} total samples")

    # Count breakdown
    defect_counts = {}
    for s in test_ds.samples:
        d = s["defect_type"]
        defect_counts[d] = defect_counts.get(d, 0) + 1

    print("  ✓ Test sample breakdown by defect subtype:")
    for d_name, count in sorted(defect_counts.items()):
        print(f"      • {d_name:<18} : {count:>4} samples")

    # Inspect first anomalous sample
    first_anom_idx = next(i for i, s in enumerate(test_ds.samples) if s["label"] == 1)
    sample_test_anom = test_ds[first_anom_idx]
    print(f"  ✓ First anomalous sample (index {first_anom_idx}):")
    print(f"      - Image Tensor : shape={list(sample_test_anom['image'].shape)}")
    print(f"      - Mask Tensor  : shape={list(sample_test_anom['mask'].shape)}, dtype={sample_test_anom['mask'].dtype}, sum={sample_test_anom['mask'].sum().item()}")
    print(f"      - Label        : {sample_test_anom['label']} (expected 1)")
    print(f"      - Defect Type  : '{sample_test_anom['defect_type']}'")
    print(f"      - File Path    : {Path(sample_test_anom['image_path']).name}")

    # -------------------------------------------------------------------------
    # 3. Synthetic Anomaly Generation & Previews
    # -------------------------------------------------------------------------
    print("\n[3/4] Testing Synthetic Anomaly Generation & generating previews...")
    preview_dir = ROOT_DIR / "model" / "data" / "_preview"
    preview_dir.mkdir(parents=True, exist_ok=True)

    # Use prob=1.0 to guarantee 6 synthetic defect samples for preview visualization
    synth_dataset = SyntheticAnomalyTrainDataset(
        base_dataset=train_ds,
        config=config,
        synthetic_anomaly_prob=1.0,
    )

    print(f"  ✓ Generating 6 synthetic defect previews saved to: {preview_dir}")
    for i in range(6):
        sample = synth_dataset[i]
        out_path = preview_dir / f"sample_{i+1}_synthetic_{sample['defect_type']}.png"
        save_overlay_preview(
            image_tensor=sample["image"],
            mask_tensor=sample["mask"],
            output_path=out_path,
            defect_name=sample["defect_type"],
        )
        mask_cov = (sample["mask"].sum() / (sample["mask"].shape[-1] * sample["mask"].shape[-2])).item() * 100
        print(f"      • Saved {out_path.name:<32} (mask coverage: {mask_cov:5.2f}%)")

    # -------------------------------------------------------------------------
    # 4. Held-out Real Anomaly Partitioning (Finetune / Subclassifier / Benchmark)
    # -------------------------------------------------------------------------
    print("\n[4/4] Partitioning held-out real anomalies...")
    partition_record = partition_real_anomalies(category, config=config)

    split_file = ROOT_DIR / "model" / "data" / "splits" / f"{category}_real_anomaly_split.json"
    print(f"  ✓ Partition JSON saved/loaded at: {split_file.name}")
    print(f"      - Target Ratios : {partition_record['ratios']}")
    print(f"      - Split Counts  :")
    print(f"          • finetune      (Stage 2 calibration)  : {partition_record['counts']['finetune']} samples")
    print(f"          • subclassifier (Stage 3 classification): {partition_record['counts']['subclassifier']} samples")
    print(f"          • benchmark     (Untouched evaluation) : {partition_record['counts']['benchmark']} samples")
    print(f"          • TOTAL real anomalies                : {partition_record['counts']['total_anomalies']} samples")

    # Test get_real_anomaly_split helper
    ft_ds = get_real_anomaly_split(category, "finetune", config=config)
    sc_ds = get_real_anomaly_split(category, "subclassifier", config=config)
    bm_ds = get_real_anomaly_split(category, "benchmark", config=config)

    assert len(ft_ds) == partition_record["counts"]["finetune"]
    assert len(sc_ds) == partition_record["counts"]["subclassifier"]
    assert len(bm_ds) == partition_record["counts"]["benchmark"]

    print(f"\n  ✓ Anomaly subsets successfully verified via get_real_anomaly_split():")
    print(f"      - len(finetune)      = {len(ft_ds)}")
    print(f"      - len(subclassifier) = {len(sc_ds)}")
    print(f"      - len(benchmark)     = {len(bm_ds)}")

    print("\n" + "=" * 70)
    print("ALL SANITY CHECKS PASSED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == "__main__":
    main()
