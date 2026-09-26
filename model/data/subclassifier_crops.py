"""Stage 3 Sub-Classifier Crop Generation & Caching.

Extracts localized defect crops based on Stage 2 predicted anomaly maps,
caches cropped images with metadata, and generates preview comparisons.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import label as scipy_label
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
import yaml

import sys
# Add repository root to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))

from model.data.datasets import (
    AnomalySubsetDataset,
    IMAGENET_MEAN,
    IMAGENET_STD,
    denormalize_imagenet,
    get_real_anomaly_split,
    load_category_dataset,
)
from model.pipeline import Stage2Model

logger = logging.getLogger(__name__)


def compute_crop_from_prediction(
    anomaly_map: np.ndarray,
    config: Optional[dict] = None,
) -> Tuple[Tuple[int, int, int, int], bool]:
    """Compute crop bounding box from Stage 2 predicted anomaly map.

    Args:
        anomaly_map: 2D numpy array [H, W] in [0, 1].
        config: Optional configuration dictionary.

    Returns:
        Tuple of ((y1, x1, y2, x2), is_fallback)
    """
    sub_cfg = config.get("subclassifier", {}) if config else {}
    threshold = float(sub_cfg.get("crop_threshold", 0.5))
    padding_ratio = float(sub_cfg.get("crop_padding_ratio", 0.2))
    fallback_ratio = float(sub_cfg.get("fallback_crop_ratio", 0.6))

    H, W = anomaly_map.shape

    # Threshold anomaly map
    binary_mask = (anomaly_map >= threshold).astype(np.uint8)

    # Find connected components
    labeled, num_features = scipy_label(binary_mask)

    if num_features == 0:
        logger.warning(
            f"No connected components survived threshold={threshold} "
            f"(max map value: {anomaly_map.max():.4f}). Falling back to center crop ({fallback_ratio*100:.0f}%)."
        )
        crop_h = max(1, int(round(H * fallback_ratio)))
        crop_w = max(1, int(round(W * fallback_ratio)))
        y1 = max(0, (H - crop_h) // 2)
        y2 = min(H, y1 + crop_h)
        x1 = max(0, (W - crop_w) // 2)
        x2 = min(W, x1 + crop_w)
        return (y1, x1, y2, x2), True

    # Identify largest-area connected component
    component_sizes = np.bincount(labeled.ravel())[1:]
    largest_label = int(np.argmax(component_sizes) + 1)
    component_mask = (labeled == largest_label)

    # Bounding box of largest component
    y_indices, x_indices = np.where(component_mask)
    min_y, max_y = int(y_indices.min()), int(y_indices.max())
    min_x, max_x = int(x_indices.min()), int(x_indices.max())

    box_h = max_y - min_y + 1
    box_w = max_x - min_x + 1

    pad_y = int(round(box_h * padding_ratio))
    pad_x = int(round(box_w * padding_ratio))

    y1 = max(0, min_y - pad_y)
    y2 = min(H, max_y + 1 + pad_y)
    x1 = max(0, min_x - pad_x)
    x2 = min(W, max_x + 1 + pad_x)

    return (y1, x1, y2, x2), False


def build_subclassifier_crops(
    category: str,
    config: dict,
    subset: str = "subclassifier",
    checkpoint_path: Optional[str] = None,
    force_rebuild: bool = False,
    preview_count: int = 8,
) -> Dict[str, Any]:
    """Extract and cache localized defect crops for the subclassifier or finetune split.

    Args:
        category: Product category (e.g. 'bottle').
        config: System configuration dictionary.
        subset: Dataset subset to crop ('subclassifier' or 'finetune').
        checkpoint_path: Path to Stage 2 finetuned checkpoint.
        force_rebuild: If True, regenerates cache even if manifest exists.
        preview_count: Number of preview PNGs to generate.

    Returns:
        Dictionary containing manifest records, class mappings, and statistics.
    """
    sub_cfg = config.get("subclassifier", {})
    base_crops_dir = ROOT_DIR / sub_cfg.get("crops_cache_dir", "model/data/subclassifier_crops") / category
    crops_dir = base_crops_dir / subset
    previews_dir = ROOT_DIR / "model/data/subclassifier_previews" / category / subset

    crops_dir.mkdir(parents=True, exist_ok=True)
    previews_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = crops_dir / "manifest.json"

    # Backward compatibility check for subclassifier split
    if subset == "subclassifier" and not manifest_path.is_file():
        legacy_manifest = base_crops_dir / "manifest.json"
        if legacy_manifest.is_file() and not force_rebuild:
            print(f"Loading cached subclassifier crops from legacy path: {base_crops_dir}")
            with open(legacy_manifest, "r", encoding="utf-8") as f:
                return json.load(f)

    # Reuse cached crops if available
    if manifest_path.is_file() and not force_rebuild:
        print(f"Loading cached {subset} crops from: {crops_dir}")
        with open(manifest_path, "r", encoding="utf-8") as f:
            return json.load(f)

    # Resolve Stage 2 checkpoint
    if checkpoint_path is None:
        ft_cand = ROOT_DIR / config.get("finetune", {}).get("checkpoint_path", "model/checkpoints/stage2_finetuned.pt")
        last_cand = ROOT_DIR / "model/checkpoints/last.pt"
        checkpoint_path = str(ft_cand if ft_cand.is_file() else last_cand)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Building subclassifier crops using Stage 2 model: {Path(checkpoint_path).name} on {device}...")

    # Load frozen Stage 2 model
    stage2_model = Stage2Model.from_config(config).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    state_dict = ckpt.get("model_state_dict", ckpt)
    stage2_model.load_state_dict(state_dict)
    stage2_model.eval()

    # Load real anomaly split
    sub_dataset = get_real_anomaly_split(category, subset=subset, config=config)
    print(f"Dataset split '{subset}' size: {len(sub_dataset)} real anomaly images.")

    # Determine unique defect types dynamically
    distinct_types = sorted(list({s["defect_type"] for s in sub_dataset}))
    class_to_idx = {name: i for i, name in enumerate(distinct_types)}
    idx_to_class = {i: name for i, name in enumerate(distinct_types)}
    print(f"Distinct defect classes ({len(distinct_types)}): {class_to_idx}")

    target_size = (
        config.get("dataset", {}).get("image_size", 224),
        config.get("dataset", {}).get("image_size", 224),
    )

    manifest_records: List[Dict[str, Any]] = []
    fallback_counter = 0

    preview_saved_count = 0

    with torch.no_grad():
        for idx in range(len(sub_dataset)):
            sample = sub_dataset[idx]
            img_tensor = sample["image"].unsqueeze(0).to(device)  # [1, 3, H, W]

            # Stage 2 localization inference
            out = stage2_model(img_tensor)
            anom_map = out["anomaly_map"].squeeze().cpu().numpy()  # [H, W]
            anom_score = float(out["anomaly_score"].item())

            # Bounding box in 224x224 space
            bbox_224, is_fallback = compute_crop_from_prediction(anom_map, config)
            if is_fallback:
                fallback_counter += 1

            y1, x1, y2, x2 = bbox_224

            # Crop from original raw image for highest textural detail
            orig_img_path = sample["image_path"]
            pil_orig = Image.open(orig_img_path).convert("RGB")
            orig_w, orig_h = pil_orig.size

            # Map 224 coordinates to original resolution
            scale_x = orig_w / float(anom_map.shape[1])
            scale_y = orig_h / float(anom_map.shape[0])

            orig_x1 = max(0, int(round(x1 * scale_x)))
            orig_y1 = max(0, int(round(y1 * scale_y)))
            orig_x2 = min(orig_w, int(round(x2 * scale_x)))
            orig_y2 = min(orig_h, int(round(y2 * scale_y)))

            # Crop and resize
            pil_crop = pil_orig.crop((orig_x1, orig_y1, orig_x2, orig_y2))
            pil_crop_resized = pil_crop.resize(target_size, Image.BILINEAR)

            # Save crop to cache
            stem = Path(orig_img_path).stem
            defect_type = sample["defect_type"]
            crop_filename = f"crop_{idx:03d}_{defect_type}_{stem}.png"
            crop_path = crops_dir / crop_filename
            pil_crop_resized.save(str(crop_path))

            record = {
                "sample_idx": idx,
                "crop_path": str(crop_path.relative_to(ROOT_DIR)),
                "original_image_path": str(Path(orig_img_path).relative_to(ROOT_DIR)),
                "defect_type": defect_type,
                "label": class_to_idx[defect_type],
                "bbox_224": [int(y1), int(x1), int(y2), int(x2)],
                "bbox_orig": [orig_y1, orig_x1, orig_y2, orig_x2],
                "is_fallback": is_fallback,
                "anomaly_score": anom_score,
            }
            manifest_records.append(record)

            # Generate qualitative preview panel
            if preview_saved_count < preview_count:
                # Resize original PIL to 224 for side-by-side preview
                orig_preview = pil_orig.resize(target_size, Image.BILINEAR)
                orig_cv = cv2.cvtColor(np.array(orig_preview), cv2.COLOR_RGB2BGR)

                # Draw bounding box on original preview
                box_color = (0, 0, 255) if is_fallback else (0, 255, 0)
                cv2.rectangle(orig_cv, (x1, y1), (x2, y2), box_color, 2)
                tag = "FALLBACK" if is_fallback else "PRED CROP"
                cv2.putText(orig_cv, tag, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, box_color, 1, cv2.LINE_AA)

                crop_cv = cv2.cvtColor(np.array(pil_crop_resized), cv2.COLOR_RGB2BGR)

                # Anomaly heatmap
                pred_uint8 = np.clip(anom_map * 255.0, 0.0, 255.0).astype(np.uint8)
                heatmap_cv = cv2.applyColorMap(pred_uint8, cv2.COLORMAP_JET)

                # Header banner
                banner = np.zeros((36, target_size[0] * 3, 3), dtype=np.uint8)
                banner[:] = (25, 28, 35)
                banner_txt = f"{defect_type} ({stem}) | Box: [{x1},{y1},{x2},{y2}] | Score: {anom_score:.4f}"
                cv2.putText(banner, banner_txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 235, 245), 1, cv2.LINE_AA)

                body = np.hstack([orig_cv, heatmap_cv, crop_cv])
                cv2.putText(body, "Original + Box", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(body, "Anomaly Map", (target_size[0] + 10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(body, "Resized Crop", (2 * target_size[0] + 10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

                preview_img = np.vstack([banner, body])
                preview_file = previews_dir / f"crop_preview_{idx:02d}_{defect_type}_{stem}.png"
                cv2.imwrite(str(preview_file), preview_img)
                preview_saved_count += 1

    manifest_data = {
        "category": category,
        "total_samples": len(manifest_records),
        "fallback_count": fallback_counter,
        "fallback_ratio": fallback_counter / max(1, len(manifest_records)),
        "class_to_idx": class_to_idx,
        "idx_to_class": idx_to_class,
        "records": manifest_records,
    }

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2)

    print(f"✓ Subclassifier crops built and saved to {crops_dir}:")
    print(f"  • Total crops cached     : {len(manifest_records)}")
    print(f"  • Fallback center crops  : {fallback_counter}/{len(manifest_records)} ({fallback_counter/len(manifest_records)*100:.1f}%)")
    print(f"  • Preview panels saved   : {preview_saved_count} in {previews_dir}")

    return manifest_data


if __name__ == "__main__":
    with open(ROOT_DIR / "model/config.yaml", "r") as f:
        cfg = yaml.safe_load(f)
    build_subclassifier_crops(cfg.get("product", {}).get("category", "bottle"), cfg)
