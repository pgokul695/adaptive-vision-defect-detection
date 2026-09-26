"""Verification and qualitative preview generation for local explainability methods.

Executes:
1. Benchmark sanity check:
   Evaluates peak-activation hit rate (peak falling inside or near ground-truth mask)
   for both Grad-CAM and Attention Rollout across real anomaly benchmark images.
2. Comprehensive multi-panel preview exports:
   Generates rich 6-column composite panels for 8 diverse samples (broken_large,
   broken_small, contamination, and nominal good images) visualizing:
   - Original input image
   - Ground truth defect mask
   - Stage 2 predicted anomaly heatmap overlay
   - Grad-CAM (CNN local texture branch) overlay
   - Attention Rollout (Swin Transformer global context branch) overlay
   - Adaptive Fusion gate weights (CNN vs ViT contribution per scale) bar chart
   - Stage 3 defect classification prediction & confidence (for anomalous samples)
"""

import argparse
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import cv2
import dotenv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import yaml

# Add repository root to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))

from model.data.datasets import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    denormalize_imagenet,
    get_real_anomaly_split,
    load_category_dataset,
)
from model.data.subclassifier_crops import compute_crop_from_prediction
from model.explainability.attention_rollout import compute_attention_rollout
from model.explainability.fusion_importance import compute_fusion_importance
from model.explainability.gradcam import compute_gradcam
from model.heads.subclassifier_head import LEVEL_INDEX_MAP, SubClassifierHead
from model.pipeline import Stage2Model


def load_config(config_path: Path) -> dict:
    """Load configuration from YAML file."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def tensor_to_uint8_rgb(tensor: torch.Tensor) -> np.ndarray:
    """Convert ImageNet normalized float tensor [3, H, W] to uint8 RGB numpy array [H, W, 3]."""
    mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(3, 1, 1)
    std = np.array(IMAGENET_STD, dtype=np.float32).reshape(3, 1, 1)
    img_np = tensor.detach().cpu().numpy()
    img_np = img_np * std + mean
    img_np = np.clip(img_np * 255.0, 0.0, 255.0).astype(np.uint8)
    return np.transpose(img_np, (1, 2, 0))


def create_heatmap_overlay(
    image_rgb: np.ndarray,
    map_np: np.ndarray,
    alpha: float = 0.5,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """Blend a 2D float heatmap in [0, 1] onto an RGB image."""
    map_norm = np.clip(map_np, 0.0, 1.0)
    map_uint8 = (map_norm * 255.0).astype(np.uint8)
    heatmap_bgr = cv2.applyColorMap(map_uint8, colormap)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(image_rgb, 1.0 - alpha, heatmap_rgb, alpha, 0)
    return blended


def render_fusion_bar_chart(
    fusion_res: Dict[str, Any],
    width: int = 224,
    height: int = 224,
) -> np.ndarray:
    """Render a clean, high-contrast bar chart of CNN vs ViT gate weights across scales."""
    fig, ax = plt.subplots(figsize=(width / 100.0, height / 100.0), dpi=100)
    fig.patch.set_facecolor("#181c24")
    ax.set_facecolor("#1e232e")

    scales = ["S1", "S2", "S3", "S4"]
    cnn_w = fusion_res["cnn_weights"]
    vit_w = fusion_res["vit_weights"]

    x = np.arange(len(scales))
    bar_width = 0.36

    rects1 = ax.bar(x - bar_width / 2, cnn_w, bar_width, label="CNN (Local)", color="#3b82f6", alpha=0.9)
    rects2 = ax.bar(x + bar_width / 2, vit_w, bar_width, label="ViT (Global)", color="#10b981", alpha=0.9)

    ax.set_ylim(0, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels(scales, color="#e2e8f0", fontsize=9, fontweight="bold")
    ax.tick_params(colors="#94a3b8", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#334155")

    ax.set_ylabel("Gate Weight", color="#94a3b8", fontsize=8)
    ax.legend(facecolor="#181c24", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.5, loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.2, color="#94a3b8")

    plt.tight_layout(pad=0.8)
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    rgb = rgba[:, :, :3].copy()
    plt.close(fig)

    if rgb.shape[0] != height or rgb.shape[1] != width:
        rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)

    return rgb


def run_sanity_check(
    model: nn.Module,
    samples: List[Dict[str, Any]],
    device: torch.device,
) -> Dict[str, Any]:
    """Execute peak-in-mask hit rate verification on benchmark anomaly samples.

    For each sample:
      - Computes Grad-CAM and Attention Rollout.
      - Identifies peak activation coordinate.
      - Checks whether peak falls directly within GT mask (or reports minimum distance).
    """
    print("\n" + "=" * 90)
    print("EXPLAINABILITY SANITY CHECK: Peak-Activation-in-Mask Hit Rate")
    print("=" * 90)
    print(f"{'Idx':<4} {'Defect Type':<16} {'Grad-CAM Hit':<14} {'Grad-CAM Dist':<15} {'Attn (Final) Hit':<18} {'Attn Dist':<12}")
    print("-" * 90)

    gradcam_hits = []
    gradcam_dists = []
    attn_final_hits = []
    attn_final_dists = []
    attn_rollout_hits = []
    attn_rollout_dists = []

    for idx, sample in enumerate(samples):
        x = sample["image"].unsqueeze(0).to(device)
        mask = sample["mask"].squeeze().cpu().numpy() > 0.5
        ys, xs = np.where(mask)
        has_mask = len(ys) > 0

        defect = sample.get("defect_type", "anomaly")

        # 1. Grad-CAM
        g_res = compute_gradcam(model, x)
        g_cam = g_res["combined_cam"].squeeze().cpu().numpy()
        g_py, g_px = np.unravel_index(np.argmax(g_cam), g_cam.shape)
        g_hit = bool(mask[g_py, g_px]) if has_mask else False
        g_dist = 0.0 if g_hit else (float(np.min(np.sqrt((ys - g_py) ** 2 + (xs - g_px) ** 2))) if has_mask else -1.0)
        gradcam_hits.append(g_hit)
        gradcam_dists.append(g_dist)

        # 2. Attention Rollout - Final Block Fallback
        a_res_final = compute_attention_rollout(model, x, method="final_block")
        a_map_final = a_res_final["attention_map"].squeeze().cpu().numpy()
        af_py, af_px = np.unravel_index(np.argmax(a_map_final), a_map_final.shape)
        af_hit = bool(mask[af_py, af_px]) if has_mask else False
        af_dist = 0.0 if af_hit else (float(np.min(np.sqrt((ys - af_py) ** 2 + (xs - af_px) ** 2))) if has_mask else -1.0)
        attn_final_hits.append(af_hit)
        attn_final_dists.append(af_dist)

        # 3. Attention Rollout - Full 12-Block Rollout
        a_res_roll = compute_attention_rollout(model, x, method="rollout")
        a_map_roll = a_res_roll["attention_map"].squeeze().cpu().numpy()
        ar_py, ar_px = np.unravel_index(np.argmax(a_map_roll), a_map_roll.shape)
        ar_hit = bool(mask[ar_py, ar_px]) if has_mask else False
        ar_dist = 0.0 if ar_hit else (float(np.min(np.sqrt((ys - ar_py) ** 2 + (xs - ar_px) ** 2))) if has_mask else -1.0)
        attn_rollout_hits.append(ar_hit)
        attn_rollout_dists.append(ar_dist)

        g_hit_str = "YES (Hit)" if g_hit else "NO"
        af_hit_str = "YES (Hit)" if af_hit else "NO"
        print(f"{idx:<4} {defect:<16} {g_hit_str:<14} {g_dist:>6.1f} px        {af_hit_str:<18} {af_dist:>6.1f} px")

    total = len(samples)
    g_rate = float(np.mean(gradcam_hits))
    af_rate = float(np.mean(attn_final_hits))
    ar_rate = float(np.mean(attn_rollout_hits))

    print("-" * 90)
    print(f"Summary Results Across {total} Benchmark Anomaly Samples:")
    print(f"  • Grad-CAM Hit Rate              : {g_rate * 100:.1f}% ({sum(gradcam_hits)}/{total}) | Mean Dist: {np.mean(gradcam_dists):.1f} px")
    print(f"  • Attention Map (Final Block)    : {af_rate * 100:.1f}% ({sum(attn_final_hits)}/{total}) | Mean Dist: {np.mean(attn_final_dists):.1f} px")
    print(f"  • Attention Rollout (Full 12-Blk): {ar_rate * 100:.1f}% ({sum(attn_rollout_hits)}/{total}) | Mean Dist: {np.mean(attn_rollout_dists):.1f} px")
    print("=" * 90)

    return {
        "gradcam_hit_rate": g_rate,
        "gradcam_hits": sum(gradcam_hits),
        "attn_final_hit_rate": af_rate,
        "attn_final_hits": sum(attn_final_hits),
        "attn_rollout_hit_rate": ar_rate,
        "attn_rollout_hits": sum(attn_rollout_hits),
        "total_samples": total,
    }


def predict_subclassifier_defect(
    model: Stage2Model,
    sub_head: SubClassifierHead,
    sample: Dict[str, Any],
    anom_map: np.ndarray,
    config: dict,
    idx_to_class: Dict[int, str],
    device: torch.device,
) -> Tuple[str, float]:
    """Run Stage 3 subclassifier inference on localized anomaly crop."""
    (y1, x1, y2, x2), is_fallback = compute_crop_from_prediction(anom_map, config)

    orig_img_path = sample.get("image_path")
    if orig_img_path and Path(orig_img_path).is_file():
        pil_orig = Image.open(orig_img_path).convert("RGB")
        orig_w, orig_h = pil_orig.size
        sx = orig_w / float(anom_map.shape[1])
        sy = orig_h / float(anom_map.shape[0])
        ox1, oy1 = max(0, int(round(x1 * sx))), max(0, int(round(y1 * sy)))
        ox2, oy2 = min(orig_w, int(round(x2 * sx))), min(orig_h, int(round(y2 * sy)))
        crop_pil = pil_orig.crop((ox1, oy1, ox2, oy2)).resize((224, 224), Image.BILINEAR)
    else:
        # Fallback to cropping from tensor
        img_rgb = tensor_to_uint8_rgb(sample["image"])
        crop_np = img_rgb[y1:y2, x1:x2]
        crop_pil = Image.fromarray(crop_np).resize((224, 224), Image.BILINEAR)

    to_tensor = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    crop_tensor = to_tensor(crop_pil).unsqueeze(0).to(device)

    with torch.no_grad():
        fusion_out = model.fusion(crop_tensor)
        pyramid = fusion_out["pyramid"]
        feats = [
            F.adaptive_avg_pool2d(pyramid[LEVEL_INDEX_MAP[lvl]], (1, 1)).flatten(1)
            for lvl in sub_head.feature_levels
        ]
        feat_cat = torch.cat(feats, dim=1)
        logits = sub_head.classifier(feat_cat)
        probs = F.softmax(logits, dim=1).squeeze().cpu().numpy()

    pred_idx = int(np.argmax(probs))
    pred_cls = idx_to_class.get(pred_idx, f"class_{pred_idx}")
    confidence = float(np.max(probs))

    return pred_cls, confidence


def generate_composite_panel(
    sample: Dict[str, Any],
    image_rgb: np.ndarray,
    mask_rgb: np.ndarray,
    pred_map_overlay: np.ndarray,
    gradcam_overlay: np.ndarray,
    attn_overlay: np.ndarray,
    fusion_chart_rgb: np.ndarray,
    anomaly_score: float,
    pred_defect: Optional[str] = None,
    pred_conf: Optional[float] = None,
) -> np.ndarray:
    """Build a comprehensive 6-column visual panel with dark modern styling."""
    H, W = 224, 224
    banner_height = 68
    footer_height = 26
    total_height = banner_height + H + footer_height
    total_width = W * 6

    composite = np.zeros((total_height, total_width, 3), dtype=np.uint8)

    # 1. Header Banner
    composite[:banner_height, :] = (24, 28, 36)
    cv2.line(composite, (0, banner_height - 1), (total_width, banner_height - 1), (45, 55, 72), 1)

    stem = sample.get("sample_name", Path(sample.get("image_path", "sample")).stem)
    gt_label = sample.get("defect_type", "good" if sample.get("label", 0) == 0 else "anomaly")
    is_anomaly = anomaly_score >= 0.5

    status_str = "ANOMALY DETECTED" if is_anomaly else "NOMINAL (PASS)"
    status_color = (60, 210, 120) if not is_anomaly else (80, 100, 245)  # Green or Red in BGR

    title_left = f"Inspection: {stem}  |  True Label: [{gt_label.upper()}]  |  Score: {anomaly_score:.4f}  [{status_str}]"
    cv2.putText(composite, title_left, (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 245, 255), 1, cv2.LINE_AA)

    if is_anomaly and pred_defect:
        sub_text = f"Stage 3 Sub-Classification: Predicted Defect = '{pred_defect}'  (Confidence: {pred_conf*100:.1f}%)"
    else:
        sub_text = "Stage 3 Sub-Classification: Skipped (Nominal sample falls below defect threshold 0.50)"
    cv2.putText(composite, sub_text, (16, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (160, 175, 200), 1, cv2.LINE_AA)

    # 2. Six Visual Columns
    columns = [
        ("1. Original Image", image_rgb),
        ("2. Ground Truth Mask", mask_rgb),
        ("3. Predicted Anomaly", pred_map_overlay),
        ("4. Grad-CAM (CNN)", gradcam_overlay),
        ("5. Attention (ViT)", attn_overlay),
        ("6. Fusion Gate Weights", fusion_chart_rgb),
    ]

    y_start = banner_height
    for col_idx, (col_label, col_img) in enumerate(columns):
        x_start = col_idx * W
        composite[y_start : y_start + H, x_start : x_start + W] = col_img

        # Vertical separator
        if col_idx > 0:
            cv2.line(composite, (x_start, y_start), (x_start, y_start + H + footer_height), (35, 42, 54), 1)

    # 3. Footer Labels
    footer_y = y_start + H
    composite[footer_y:, :] = (20, 24, 30)
    for col_idx, (col_label, _) in enumerate(columns):
        x_start = col_idx * W
        cv2.putText(
            composite,
            col_label,
            (x_start + 12, footer_y + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (190, 200, 215),
            1,
            cv2.LINE_AA,
        )

    return composite


def main():
    parser = argparse.ArgumentParser(description="Explainability Verification and Preview Generator")
    parser.add_argument("--config", type=str, default="model/config.yaml", help="Path to config file")
    parser.add_argument("--category", type=str, default=None, help="Product category")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to Stage 2 checkpoint")
    parser.add_argument("--subclassifier-checkpoint", type=str, default=None, help="Path to Stage 3 checkpoint")
    parser.add_argument("--preview-dir", type=str, default=None, help="Directory to save preview PNGs")
    parser.add_argument("--num-samples", type=int, default=8, help="Number of preview panels to export")
    parser.add_argument("--attention-method", type=str, default="final_block", choices=["final_block", "rollout"])
    args = parser.parse_args()

    dotenv.load_dotenv()
    config_path = ROOT_DIR / args.config
    config = load_config(config_path)

    category = args.category or config.get("product", {}).get("category", "bottle")
    exp_cfg = config.get("explainability", {})

    preview_dir = Path(args.preview_dir or exp_cfg.get("preview_dir", "model/explainability/previews"))
    if not preview_dir.is_absolute():
        preview_dir = ROOT_DIR / preview_dir
    preview_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 90)
    print("Adaptive Vision Defect Detection — Explainability Suite Verification")
    print("=" * 90)
    print(f"Device              : {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print(f"Category            : {category}")
    print(f"Preview Directory   : {preview_dir}")
    print(f"Attention Method    : {args.attention_method}")

    # 1. Load Stage 2 Model
    s2_ckpt_path = Path(args.checkpoint or config.get("finetune", {}).get("checkpoint_path", "model/checkpoints/stage2_finetuned.pt"))
    if not s2_ckpt_path.is_absolute():
        s2_ckpt_path = ROOT_DIR / s2_ckpt_path

    print(f"Loading Stage 2 Model from: {s2_ckpt_path.name}")
    stage2_model = Stage2Model.from_config(config).to(device)
    s2_ckpt = torch.load(str(s2_ckpt_path), map_location=device)
    stage2_model.load_state_dict(s2_ckpt.get("model_state_dict", s2_ckpt))
    stage2_model.eval()

    # 2. Load Stage 3 Subclassifier Model
    s3_ckpt_path = Path(args.subclassifier_checkpoint or config.get("subclassifier", {}).get("checkpoint_path", "model/checkpoints/subclassifier_head.pt"))
    if not s3_ckpt_path.is_absolute():
        s3_ckpt_path = ROOT_DIR / s3_ckpt_path

    print(f"Loading Stage 3 Subclassifier from: {s3_ckpt_path.name}")
    s3_ckpt = torch.load(str(s3_ckpt_path), map_location=device)
    sub_head = SubClassifierHead(
        in_dim=s3_ckpt["in_dim"],
        fusion_dim=256,
        feature_levels=s3_ckpt["feature_levels"],
        head_variant=s3_ckpt["head_variant"],
        hidden_dim=s3_ckpt["hidden_dim"],
        num_classes=s3_ckpt["num_classes"],
    ).to(device)
    sub_head.load_state_dict(s3_ckpt["head_state_dict"])
    sub_head.eval()
    idx_to_class = s3_ckpt["idx_to_class"]

    # 3. Load Datasets
    bm_subset = get_real_anomaly_split(category, subset="benchmark", config=config)
    test_ds = load_category_dataset(category, split="test", config=config)
    good_indices = [i for i, s in enumerate(test_ds.samples) if s["label"] == 0]
    good_samples = [test_ds[i] for i in good_indices]

    # Run Sanity Check on the first 8 benchmark anomaly samples
    sanity_samples = [bm_subset[i] for i in range(min(8, len(bm_subset)))]
    sanity_results = run_sanity_check(stage2_model, sanity_samples, device)

    # 4. Assemble Curated Preview Collection (6-8 images: mix of defect types + good images)
    # Defect inventory in benchmark: broken_large (0..3), broken_small (4..7), contamination (8..12)
    selected_samples: List[Tuple[Dict[str, Any], str]] = []

    # Find 2 of each defect type
    defects_by_type: Dict[str, List[Dict[str, Any]]] = {}
    for s in bm_subset:
        dt = s.get("defect_type", "anomaly")
        defects_by_type.setdefault(dt, []).append(s)

    for dt, s_list in sorted(defects_by_type.items()):
        for sample in s_list[:2]:
            selected_samples.append((sample, dt))

    # Add 2 good (nominal) samples
    for g_sample in good_samples[:2]:
        selected_samples.append((g_sample, "good"))

    # Cap to requested num_samples (default: 8)
    selected_samples = selected_samples[: args.num_samples]

    print("\n" + "=" * 90)
    print(f"GENERATING QUALITATIVE PREVIEWS ({len(selected_samples)} Panels)")
    print("=" * 90)

    saved_preview_paths: List[Path] = []

    for panel_idx, (sample, sample_type) in enumerate(selected_samples, start=1):
        x = sample["image"].unsqueeze(0).to(device)
        stem = Path(sample.get("image_path", f"sample_{panel_idx}")).stem
        orig_rgb = tensor_to_uint8_rgb(sample["image"])

        # Ground truth mask
        mask_tensor = sample.get("mask")
        if mask_tensor is not None and (mask_tensor > 0.5).sum() > 0:
            m_np = (mask_tensor.squeeze().cpu().numpy() > 0.5).astype(np.uint8) * 255
            mask_rgb = cv2.cvtColor(m_np, cv2.COLOR_GRAY2RGB)
            # Tint GT mask in subtle amber for clarity
            mask_rgb[:, :, 0] = np.where(m_np > 0, 240, 0)
            mask_rgb[:, :, 1] = np.where(m_np > 0, 180, 0)
            mask_rgb[:, :, 2] = np.where(m_np > 0, 40, 0)
        else:
            # Nominal image without mask
            mask_rgb = np.zeros((224, 224, 3), dtype=np.uint8)
            mask_rgb[:] = (18, 22, 28)
            cv2.putText(mask_rgb, "Nominal / Clean", (40, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (100, 180, 130), 1, cv2.LINE_AA)
            cv2.putText(mask_rgb, "(No Ground Truth Mask)", (28, 134), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (140, 150, 165), 1, cv2.LINE_AA)

        # Stage 2 Anomaly Localization
        with torch.no_grad():
            stage2_out = stage2_model(x)
            anom_map = stage2_out["anomaly_map"].squeeze().cpu().numpy()
            anomaly_score = float(stage2_out["anomaly_score"].item())

        pred_overlay = create_heatmap_overlay(orig_rgb, anom_map, alpha=0.55, colormap=cv2.COLORMAP_JET)

        # Grad-CAM (CNN texture interpretation)
        g_res = compute_gradcam(stage2_model, x)
        gradcam_map = g_res["combined_cam"].squeeze().cpu().numpy()
        gradcam_overlay = create_heatmap_overlay(orig_rgb, gradcam_map, alpha=0.55, colormap=cv2.COLORMAP_JET)

        # Attention Rollout (Swin context interpretation)
        a_res = compute_attention_rollout(stage2_model, x, method=args.attention_method)
        attn_map = a_res["attention_map"].squeeze().cpu().numpy()
        attn_overlay = create_heatmap_overlay(orig_rgb, attn_map, alpha=0.55, colormap=cv2.COLORMAP_INFERNO)

        # Fusion Importance
        fusion_res = compute_fusion_importance(stage2_model, x)
        fusion_chart = render_fusion_bar_chart(fusion_res, width=224, height=224)

        # Stage 3 Defect Classification (if anomalous)
        is_anomalous = anomaly_score >= 0.5
        pred_defect = None
        pred_conf = None
        if is_anomalous:
            pred_defect, pred_conf = predict_subclassifier_defect(
                stage2_model, sub_head, sample, anom_map, config, idx_to_class, device
            )

        # Build Composite Panel
        panel = generate_composite_panel(
            sample=sample,
            image_rgb=orig_rgb,
            mask_rgb=mask_rgb,
            pred_map_overlay=pred_overlay,
            gradcam_overlay=gradcam_overlay,
            attn_overlay=attn_overlay,
            fusion_chart_rgb=fusion_chart,
            anomaly_score=anomaly_score,
            pred_defect=pred_defect,
            pred_conf=pred_conf,
        )

        out_name = f"panel_{panel_idx:02d}_{sample_type}_{stem}.png"
        out_path = preview_dir / out_name
        # cv2 uses BGR for saving
        cv2.imwrite(str(out_path), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
        saved_preview_paths.append(out_path)

        defect_info = f"-> Predicted: {pred_defect} ({pred_conf*100:.1f}%)" if is_anomalous else "-> Nominal"
        print(f"[{panel_idx}/{len(selected_samples)}] Saved: {out_name:<36} | Score: {anomaly_score:.4f} {defect_info}")

    print("-" * 90)
    print(f"Successfully generated {len(saved_preview_paths)} preview panels in {preview_dir}")
    print("=" * 90)


if __name__ == "__main__":
    main()
