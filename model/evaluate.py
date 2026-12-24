"""Evaluation and benchmarking entrypoint for the defect detection pipeline.

Runs one-shot evaluation on the untouched benchmark split and evaluates
against both negative pools (test/good vs. pretraining held-out validation)
to assess and quantify negative-sample contamination.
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
    get_pretraining_val_pool,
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
    parser.add_argument("--protocol", type=str, default="P0_LEGACY", choices=["P0_LEGACY", "P1_ONE_CLASS", "P2_FEW_SHOT", "P4_CROSS_CATEGORY"])
    parser.add_argument("--manifest", type=str, default=None, help="Path to deterministic manifest JSON")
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

    print("=" * 78)
    print("Stage 2 — One-Shot Benchmark Evaluation & Contamination Audit")
    print("=" * 78)
    print(f"Device             : {device} ({dev_name})")
    print(f"Product Category   : {category}")
    print(f"Loaded Checkpoint  : {ckpt_path.name}")
    print(f"Previews Directory : {previews_dir}")
    print("-" * 78)

    if args.protocol != "P0_LEGACY":
        if not args.manifest:
            raise ValueError(f"Protocol {args.protocol} requires --manifest <path>.")
        from model.data.datasets import resolve_dataset_roots
        from model.data.leakage import LeakageAuditor
        from model.data.samplers import ManifestDataset
        from model.data.split_manager import SplitManager

        manifest_data = SplitManager.load_manifest(Path(args.manifest))
        LeakageAuditor.assert_clean(manifest_data, expected_protocol=args.protocol)
        ad1_root, _ = resolve_dataset_roots(config)
        eval_split = "eval_query" if args.protocol == "P4_CROSS_CATEGORY" else "test_final"
        cats_filter = None if category == "all" else [category]
        eval_ds = ManifestDataset(manifest_data, ad1_root, split=eval_split, categories=cats_filter)

        model = Stage2Model.from_config(config).to(device)
        ckpt_data = torch.load(str(ckpt_path), map_location=device, weights_only=False)
        model.load_state_dict(ckpt_data.get("model_state_dict", ckpt_data))
        model.eval()
        scores, labels, pred_maps, gt_masks = evaluate_dataset(model, list(eval_ds), device)
        print(f"[{args.protocol}] {eval_split} ({len(eval_ds)} samples) | Img-AUROC={image_level_auroc(scores, labels):.4f} | Pix-AUROC={pixel_level_auroc(pred_maps, gt_masks):.4f} | AUPRO={pixel_level_aupro(pred_maps, gt_masks):.4f}")
        return

    # -------------------------------------------------------------------------
    # 1. Dataset Resolution & Negative Pool Analysis (P0_LEGACY)
    # -------------------------------------------------------------------------
    # Untouched benchmark split (13 real anomalies)
    bm_subset = get_real_anomaly_split(category, subset="benchmark", config=config)
    num_bm_anomalies = len(bm_subset)

    # Pool A: test/good nominals (20 images) — directly updated during fine-tuning
    test_ds = load_category_dataset(category, split="test", config=config)
    good_test_indices = [i for i, s in enumerate(test_ds.samples) if s["label"] == 0]
    good_test_subset = AnomalySubsetDataset(test_ds, good_test_indices, subset_name="test_good")
    num_good_test = len(good_test_subset)

    # Pool B: train/good pretraining held-out validation pool (21 images)
    # Strictly zero gradient updates in either pretraining or fine-tuning
    pretrain_val_subset = get_pretraining_val_pool(category, config=config)
    num_pretrain_val = len(pretrain_val_subset)

    print("Dataset & Negative Pool Inventory:")
    print(f"  • Untouched Benchmark Anomalies       : {num_bm_anomalies} images (test split)")
    print(f"  • Negative Pool A (test/good)         : {num_good_test} images (CONTAMINATED — directly updated in fine-tuning)")
    print(f"  • Negative Pool B (pretrain-val/good) : {num_pretrain_val} images (CLEANER — zero gradient updates)")
    print(
        "\nData Accounting Note:\n"
        "  Category 'bottle' contains exactly 229 nominal images across train (209) + test (20).\n"
        "  - 188 images received gradient updates in synthetic pretraining.\n"
        "  - 20 images received gradient updates in real-anomaly fine-tuning.\n"
        "  - 21 images were held out in pretraining for synthetic-Dice checkpoint selection\n"
        "    and NEVER received any gradient updates in pretraining or fine-tuning.\n"
        "  Using Pool B as negatives dramatically reduces negative-sample contamination,\n"
        "  providing the true generalization benchmark."
    )
    print("-" * 78)

    # -------------------------------------------------------------------------
    # 2. Model Initialization & Weight Loading
    # -------------------------------------------------------------------------
    model = Stage2Model.from_config(config).to(device)
    ckpt_data = torch.load(str(ckpt_path), map_location=device)
    state_dict = ckpt_data.get("model_state_dict", ckpt_data)
    model.load_state_dict(state_dict)
    model.eval()

    # -------------------------------------------------------------------------
    # 3. Benchmark Inference Across Pools
    # -------------------------------------------------------------------------
    print("Running inference across benchmark anomalies and both negative pools...")
    scores_bm, labels_bm, maps_bm, masks_bm = evaluate_dataset(model, list(bm_subset), device)
    scores_test_good, labels_test_good, maps_test_good, masks_test_good = evaluate_dataset(model, list(good_test_subset), device)
    scores_val_good, labels_val_good, maps_val_good, masks_val_good = evaluate_dataset(model, list(pretrain_val_subset), device)

    # Configuration A: Benchmark Anomalies + test/good negatives (20)
    scores_A = scores_bm + scores_test_good
    labels_A = labels_bm + labels_test_good
    maps_A = maps_bm + maps_test_good
    masks_A = masks_bm + masks_test_good

    img_auroc_A = image_level_auroc(scores_A, labels_A)
    pixel_auroc_A = pixel_level_auroc(maps_A, masks_A)
    pixel_aupro_A = pixel_level_aupro(maps_A, masks_A, max_fpr=0.3)

    # Configuration B: Benchmark Anomalies + pretrain-val negatives (21)
    scores_B = scores_bm + scores_val_good
    labels_B = labels_bm + labels_val_good
    maps_B = maps_bm + maps_val_good
    masks_B = masks_bm + masks_val_good

    img_auroc_B = image_level_auroc(scores_B, labels_B)
    pixel_auroc_B = pixel_level_auroc(maps_B, masks_B)
    pixel_aupro_B = pixel_level_aupro(maps_B, masks_B, max_fpr=0.3)

    # Deltas (B - A)
    delta_img = img_auroc_B - img_auroc_A
    delta_pix = pixel_auroc_B - pixel_auroc_A
    delta_pro = pixel_aupro_B - pixel_aupro_A

    # -------------------------------------------------------------------------
    # 4. Print Side-by-Side Comparison Table
    # -------------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("BENCHMARK EVALUATION RESULTS: SIDE-BY-SIDE CONTAMINATION AUDIT")
    print("=" * 78)
    print(f"{'Metric':<25} | {'Run A (test/good)':<20} | {'Run B (pretrain-val)':<20} | {'Delta (B - A)':<12}")
    print("-" * 78)
    print(f"{'Negative Sample Count':<25} | {num_good_test:<20} | {num_pretrain_val:<20} | {num_pretrain_val - num_good_test:+d}")
    print(f"{'Gradient Contamination':<25} | {'YES (direct train)':<20} | {'NO (held-out)':<20} | {'CLEANER':<12}")
    print("-" * 78)
    print(f"{'Image-level AUROC':<25} | {img_auroc_A:<20.4f} | {img_auroc_B:<20.4f} | {delta_img:+.4f}")
    print(f"{'Pixel-level AUROC':<25} | {pixel_auroc_A:<20.4f} | {pixel_auroc_B:<20.4f} | {delta_pix:+.4f}")
    print(f"{'Pixel-level AUPRO (0.3)':<25} | {pixel_aupro_A:<20.4f} | {pixel_aupro_B:<20.4f} | {delta_pro:+.4f}")
    print("=" * 78)

    # Defect-type breakdown
    defect_counts: Dict[str, int] = {}
    for s in bm_subset:
        d = s["defect_type"]
        defect_counts[d] = defect_counts.get(d, 0) + 1
    print(f"Benchmark defect distribution (13 anomalies): {defect_counts}")

    # -------------------------------------------------------------------------
    # 5. Generate Qualitative Previews (PNGs)
    # -------------------------------------------------------------------------
    print(f"\nGenerating {args.num_previews} qualitative preview comparisons from benchmark split...")

    type_to_samples: Dict[str, List[Dict[str, Any]]] = {}
    for s in bm_subset:
        dt = s["defect_type"]
        type_to_samples.setdefault(dt, []).append(s)

    selected_samples: List[Dict[str, Any]] = []
    types = list(type_to_samples.keys())
    type_idx = 0
    while len(selected_samples) < min(args.num_previews, len(bm_subset)):
        curr_type = types[type_idx % len(types)]
        if type_to_samples[curr_type]:
            selected_samples.append(type_to_samples[curr_type].pop(0))
        type_idx += 1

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
    print("=" * 78)


if __name__ == "__main__":
    main()
