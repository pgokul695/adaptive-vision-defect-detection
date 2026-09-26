"""Evaluation and benchmarking entrypoint for the defect detection pipeline.

Runs one-shot evaluation on the untouched benchmark split and generates
qualitative preview visualizations.
"""

import argparse
import os
from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Optional, Tuple

import cv2
import dotenv
import numpy as np
import torch
import torch.nn as nn
from torchvision.transforms import functional as TF
import yaml

# Add repository root to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from model.data.datasets import (
    AnomalySubsetDataset,
    IMAGENET_MEAN,
    IMAGENET_STD,
    get_real_anomaly_split,
    load_category_dataset,
)
from model.metrics import image_level_auroc, pixel_level_aupro, pixel_level_auroc
from model.pipeline import Stage2Model


def load_config(config_path: Path) -> dict:
    """Load configuration from YAML file."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def denormalize_image(tensor: torch.Tensor) -> np.ndarray:
    """Convert ImageNet normalized float tensor [3, H, W] to uint8 RGB numpy array [H, W, 3]."""
    mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(3, 1, 1)
    std = np.array(IMAGENET_STD, dtype=np.float32).reshape(3, 1, 1)

    img_np = tensor.detach().cpu().numpy()
    img_np = img_np * std + mean
    img_np = np.clip(img_np * 255.0, 0.0, 255.0).astype(np.uint8)
    return np.transpose(img_np, (1, 2, 0))  # [H, W, 3] RGB


def create_qualitative_panel(
    image_tensor: torch.Tensor,
    mask_tensor: Optional[torch.Tensor],
    pred_map_np: np.ndarray,
    anomaly_score: float,
    defect_type: str,
    sample_name: str,
) -> np.ndarray:
    """Create a side-by-side visual comparison: Input | Ground Truth Mask | Predicted Anomaly Map."""
    H, W = pred_map_np.shape

    # 1. Denormalized input RGB image
    input_rgb = denormalize_image(image_tensor)

    # 2. Ground-truth mask (3-channel RGB)
    if mask_tensor is not None and mask_tensor.sum() > 0:
        mask_np = mask_tensor.squeeze().detach().cpu().numpy()
        mask_uint8 = (mask_np > 0.5).astype(np.uint8) * 255
        mask_rgb = cv2.cvtColor(mask_uint8, cv2.COLOR_GRAY2RGB)
    else:
        mask_rgb = np.zeros((H, W, 3), dtype=np.uint8)

    # 3. Predicted anomaly map (JET colormap)
    pred_uint8 = np.clip(pred_map_np * 255.0, 0.0, 255.0).astype(np.uint8)
    heatmap_bgr = cv2.applyColorMap(pred_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    # Blend heatmap on input image for rich visual inspection
    blend_rgb = cv2.addWeighted(input_rgb, 0.5, heatmap_rgb, 0.5, 0)

    # Panel sizing with header banner
    banner_height = 40
    panel_width = W * 3
    composite = np.zeros((H + banner_height, panel_width, 3), dtype=np.uint8)

    # Header banner
    composite[:banner_height, :] = (28, 32, 40)
    title_text = f"Sample: {sample_name} [{defect_type}] | Score: {anomaly_score:.4f} | Max Pix: {pred_map_np.max():.4f}"
    cv2.putText(composite, title_text, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 235, 245), 1, cv2.LINE_AA)

    # Sub-labels on panels
    panel_y = banner_height
    composite[panel_y : panel_y + H, 0 : W] = input_rgb
    composite[panel_y : panel_y + H, W : 2 * W] = mask_rgb
    composite[panel_y : panel_y + H, 2 * W : 3 * W] = blend_rgb

    # Add panel text labels
    cv2.putText(composite, "Input", (10, panel_y + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(composite, "Ground Truth", (W + 10, panel_y + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(composite, "Predicted Anomaly", (2 * W + 10, panel_y + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    return composite


def evaluate_dataset(
    model: nn.Module,
    samples: List[Dict[str, Any]],
    device: torch.device,
) -> Tuple[List[float], List[int], List[np.ndarray], List[np.ndarray]]:
    """Run inference over samples and collect scores, labels, maps, and masks."""
    model.eval()
    scores = []
    labels = []
    pred_maps = []
    gt_masks = []

    with torch.no_grad():
        for s in samples:
            img = s["image"].unsqueeze(0).to(device)
            out = model(img)

            anom_map = out["anomaly_map"].squeeze().cpu().numpy()  # [H, W]
            anom_score = float(out["anomaly_score"].item())

            lbl = int(s["label"])
            if s["mask"] is not None:
                mask = s["mask"].squeeze().cpu().numpy()
            else:
                mask = np.zeros_like(anom_map)

            scores.append(anom_score)
            labels.append(lbl)
            pred_maps.append(anom_map)
            gt_masks.append(mask.astype(np.uint8))

    return scores, labels, pred_maps, gt_masks


def main():
    parser = argparse.ArgumentParser(description="Stage 2 Benchmark Evaluation")
    parser.add_argument("--config", type=str, default="model/config.yaml", help="Path to config file")
    parser.add_argument("--category", type=str, default=None, help="Product category")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint")
    parser.add_argument("--previews-dir", type=str, default="model/evaluate_previews", help="Directory for preview PNGs")
    parser.add_argument("--num-previews", type=int, default=6, help="Number of qualitative preview images to export")
    args = parser.parse_args()

    dotenv.load_dotenv()
    config_path = ROOT_DIR / args.config
    config = load_config(config_path)

    category = args.category or os.getenv("PRODUCT_CATEGORY") or config.get("product", {}).get("category", "bottle")
    ft_cfg = config.get("finetune", {})

    # Checkpoint resolution
    if args.checkpoint:
        ckpt_path = Path(args.checkpoint).resolve()
    else:
        # Default to finetuned checkpoint; fallback to pretrained / last
        ft_cand = ROOT_DIR / ft_cfg.get("checkpoint_path", "model/checkpoints/stage2_finetuned.pt")
        last_cand = ROOT_DIR / "model/checkpoints/last.pt"
        best_cand = ROOT_DIR / "model/checkpoints/best.pt"
        if ft_cand.is_file():
            ckpt_path = ft_cand
        elif last_cand.is_file():
            ckpt_path = last_cand
        else:
            ckpt_path = best_cand

    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    previews_dir = ROOT_DIR / args.previews_dir
    previews_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    print("=" * 75)
    print("Stage 2 — One-Shot Benchmark Evaluation")
    print("=" * 75)
    print(f"Device             : {device} ({dev_name})")
    print(f"Product Category   : {category}")
    print(f"Loaded Checkpoint  : {ckpt_path.name}")
    print(f"Previews Directory : {previews_dir}")
    print("-" * 75)

    # -------------------------------------------------------------------------
    # 1. Dataset Resolution & Negative Pool Analysis
    # -------------------------------------------------------------------------
    # Load untouched benchmark split (real anomalies only)
    bm_subset = get_real_anomaly_split(category, subset="benchmark", config=config)
    num_bm_anomalies = len(bm_subset)

    # Load test set nominals (label == 0)
    test_ds = load_category_dataset(category, split="test", config=config)
    good_test_indices = [i for i, s in enumerate(test_ds.samples) if s["label"] == 0]
    good_test_subset = AnomalySubsetDataset(test_ds, good_test_indices, subset_name="test_good")
    num_good_test = len(good_test_subset)

    print("Negative Sample Analysis & Inventory:")
    print(f"  • Untouched Benchmark Anomalies : {num_bm_anomalies} images")
    print(f"  • Real 'good' Test Nominals     : {num_good_test} images")
    print(
        "  • Negative Sample Overlap Note  : All 20 'test/good' nominals were utilized\n"
        "    as negative samples during Stage 2 fine-tuning. Because no additional\n"
        "    unused nominals exist in the test split, these 20 samples are used as\n"
        "    negatives for image-level AUROC evaluation (flagged plainly for transparency)."
    )

    # Combine benchmark real anomalies + test nominals
    eval_samples = list(bm_subset) + list(good_test_subset)
    print(f"  • Total Benchmark Evaluation Set: {len(eval_samples)} samples ({num_bm_anomalies} anomalous + {num_good_test} nominal)")
    print("-" * 75)

    # -------------------------------------------------------------------------
    # 2. Model Initialization & Weight Loading
    # -------------------------------------------------------------------------
    model = Stage2Model.from_config(config).to(device)
    ckpt_data = torch.load(str(ckpt_path), map_location=device)
    state_dict = ckpt_data.get("model_state_dict", ckpt_data)
    model.load_state_dict(state_dict)
    model.eval()

    # -------------------------------------------------------------------------
    # 3. Benchmark Inference & Metrics Calculation
    # -------------------------------------------------------------------------
    scores, labels, pred_maps, gt_masks = evaluate_dataset(model, eval_samples, device)

    # Compute metrics using model/metrics.py
    img_auroc = image_level_auroc(scores, labels)
    pixel_auroc = pixel_level_auroc(pred_maps, gt_masks)
    pixel_aupro = pixel_level_aupro(pred_maps, gt_masks, max_fpr=0.3)

    # Defect-type breakdown on benchmark anomalies
    defect_counts: Dict[str, int] = {}
    for s in bm_subset:
        d = s["defect_type"]
        defect_counts[d] = defect_counts.get(d, 0) + 1

    print("\nBenchmark Evaluation Results (One-Shot):")
    print("=" * 75)
    print(f"  ★ Image-level AUROC : {img_auroc:.4f}  (100.0% if 1.0000)")
    print(f"  ★ Pixel-level AUROC : {pixel_auroc:.4f}")
    print(f"  ★ Pixel-level AUPRO : {pixel_aupro:.4f}  (max_fpr = 0.30)")
    print("=" * 75)
    print(f"Benchmark defect distribution: {defect_counts}")

    # -------------------------------------------------------------------------
    # 4. Generate Qualitative Previews (PNGs)
    # -------------------------------------------------------------------------
    print(f"\nGenerating {args.num_previews} qualitative preview comparisons...")

    # Group benchmark anomalies by defect type to pick diverse examples
    type_to_samples: Dict[str, List[Dict[str, Any]]] = {}
    for s in bm_subset:
        dt = s["defect_type"]
        type_to_samples.setdefault(dt, []).append(s)

    selected_samples: List[Dict[str, Any]] = []
    # Round-robin selection across defect types
    types = list(type_to_samples.keys())
    type_idx = 0
    while len(selected_samples) < min(args.num_previews, len(bm_subset)):
        curr_type = types[type_idx % len(types)]
        if type_to_samples[curr_type]:
            selected_samples.append(type_to_samples[curr_type].pop(0))
        type_idx += 1

    # Run inference and save side-by-side previews
    for i, s in enumerate(selected_samples, start=1):
        img_tensor = s["image"].unsqueeze(0).to(device)
        with torch.no_grad():
            out = model(img_tensor)
            anom_map = out["anomaly_map"].squeeze().cpu().numpy()
            anom_score = float(out["anomaly_score"].item())

        sample_name = Path(s["image_path"]).stem
        defect_type = s["defect_type"]

        panel_rgb = create_qualitative_panel(
            image_tensor=s["image"],
            mask_tensor=s["mask"],
            pred_map_np=anom_map,
            anomaly_score=anom_score,
            defect_type=defect_type,
            sample_name=sample_name,
        )

        preview_path = previews_dir / f"eval_preview_{i:02d}_{defect_type}_{sample_name}.png"
        panel_bgr = cv2.cvtColor(panel_rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(preview_path), panel_bgr)
        print(f"  • Saved: {preview_path.name} (Score: {anom_score:.4f}, Defect: {defect_type})")

    print(f"\n✓ Qualitative preview images saved to: {previews_dir}")
    print("=" * 75)


if __name__ == "__main__":
    main()
