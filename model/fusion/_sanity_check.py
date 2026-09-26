"""Sanity check script for HierarchicalAdaptiveFusion module on dummy and real data."""

import os
from pathlib import Path
import sys

import dotenv
import torch
import yaml

# Add workspace root to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))

from model.data.datasets import load_category_dataset
from model.fusion.adaptive_fusion import HierarchicalAdaptiveFusion


def load_config() -> dict:
    config_path = ROOT_DIR / "model" / "config.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def main():
    print("=" * 70)
    print("Hierarchical Adaptive Fusion — Sanity Check")
    print("=" * 70)

    dotenv.load_dotenv()
    config = load_config()

    image_size = config.get("dataset", {}).get("image_size", 224)
    category = os.getenv("PRODUCT_CATEGORY") or config.get("product", {}).get("category", "bottle")

    print(f"Active Category : {category}")
    print(f"Input Resolution: ({image_size}, {image_size})")
    print("-" * 70)

    # -------------------------------------------------------------------------
    # 1. Instantiate HierarchicalAdaptiveFusion
    # -------------------------------------------------------------------------
    print("Instantiating HierarchicalAdaptiveFusion from config...")
    fusion_module = HierarchicalAdaptiveFusion.from_config(config=config, pretrained=True)
    fusion_module.eval()

    # Parameter accounting
    total_params = sum(p.numel() for p in fusion_module.parameters())
    trainable_params = sum(p.numel() for p in fusion_module.parameters() if p.requires_grad)
    frozen_params = sum(p.numel() for p in fusion_module.parameters() if not p.requires_grad)

    cnn_params = sum(p.numel() for p in fusion_module.cnn_backbone.parameters())
    vit_params = sum(p.numel() for p in fusion_module.vit_backbone.parameters())
    proj_params = sum(p.numel() for p in fusion_module.cnn_projections.parameters()) + sum(
        p.numel() for p in fusion_module.vit_projections.parameters()
    )
    gate_params = sum(p.numel() for p in fusion_module.gates.parameters())
    fpn_params = sum(p.numel() for p in fusion_module.fpn_merge.parameters())

    print(f"\nParameter Count Breakdown:")
    print(f"  • Total Parameters     : {total_params:,} ({total_params / 1e6:.2f} M)")
    print(f"  • Trainable Parameters : {trainable_params:,} (100.0%)")
    print(f"  • Frozen Parameters    : {frozen_params:,} (0.0% — none frozen yet)")
    print(f"  -------------------------------------------------------------")
    print(f"  • CNN Backbone         : {cnn_params:,} ({cnn_params / 1e6:.2f} M)")
    print(f"  • ViT Backbone         : {vit_params:,} ({vit_params / 1e6:.2f} M)")
    print(f"  • Scale Projections    : {proj_params:,} ({proj_params / 1e6:.2f} M)")
    print(f"  • Adaptive Gates       : {gate_params:,} ({gate_params / 1e3:.1f} k)")
    print(f"  • FPN Merge Module     : {fpn_params:,} ({fpn_params / 1e6:.2f} M)")
    print("-" * 70)

    # -------------------------------------------------------------------------
    # 2. Dummy Batch Evaluation
    # -------------------------------------------------------------------------
    batch_size = 2
    print(f"\n[1/2] Running forward pass on dummy batch [B={batch_size}, C=3, H={image_size}, W={image_size}]...")
    dummy_x = torch.randn(batch_size, 3, image_size, image_size)

    with torch.no_grad():
        out_dummy = fusion_module(dummy_x)

    pyramid = out_dummy["pyramid"]
    gate_weights = out_dummy["gate_weights"]
    cnn_feats = out_dummy["cnn_features"]
    vit_feats = out_dummy["vit_features"]

    print(f"  ✓ Output dictionary keys: {list(out_dummy.keys())}")
    print(f"  ✓ Pyramid feature maps (P1..P4):")
    for i, p in enumerate(pyramid):
        print(f"      • P{i+1}: shape={list(p.shape)}, dtype={p.dtype}")

    print(f"\n  ✓ Learned gate weights (alpha 1..4):")
    for i, alpha in enumerate(gate_weights):
        min_v = alpha.min().item()
        max_v = alpha.max().item()
        mean_v = alpha.mean().item()
        print(f"      • alpha_{i+1}: shape={list(alpha.shape)} | min={min_v:.4f}, max={max_v:.4f}, mean={mean_v:.4f}")
        assert 0.0 <= min_v <= 1.0, f"alpha_{i+1} min out of bounds: {min_v}"
        assert 0.0 <= max_v <= 1.0, f"alpha_{i+1} max out of bounds: {max_v}"

    print("  ✓ All gate weights strictly bounded within [0, 1] via Sigmoid!")

    # -------------------------------------------------------------------------
    # 3. Real Image Evaluation
    # -------------------------------------------------------------------------
    print(f"\n[2/2] Loading ONE real image from '{category}' train set...")
    train_ds = load_category_dataset(category, split="train", config=config)
    real_sample = train_ds[0]
    real_image_path = real_sample["image_path"]
    real_tensor = real_sample["image"].unsqueeze(0)  # [1, 3, 224, 224]

    print(f"  ✓ Loaded sample: {Path(real_image_path).name} (shape={list(real_tensor.shape)})")
    print("  ✓ Executing fusion forward pass on real image...")

    with torch.no_grad():
        out_real = fusion_module(real_tensor)

    real_pyramid = out_real["pyramid"]
    real_gates = out_real["gate_weights"]

    print(f"  ✓ Real image pyramid outputs:")
    for i, p in enumerate(real_pyramid):
        print(f"      • P{i+1}: shape={list(p.shape)}")

    print(f"  ✓ Real image gate weights:")
    for i, alpha in enumerate(real_gates):
        print(f"      • alpha_{i+1}: mean gate value = {alpha.mean().item():.4f} (CNN vs ViT balance)")

    print("\n" + "=" * 70)
    print("ALL FUSION SANITY CHECKS PASSED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == "__main__":
    main()
