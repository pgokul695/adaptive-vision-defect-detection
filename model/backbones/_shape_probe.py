"""Shape probe script to verify spatial and channel alignment between CNN and ViT backbones."""

from pathlib import Path
import sys

import timm
import torch
import yaml

# Add workspace root to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))

from model.backbones.cnn_backbone import CNNBackbone
from model.backbones.vit_backbone import ViTBackbone


def load_config() -> dict:
    config_path = ROOT_DIR / "model" / "config.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def main():
    print("=" * 70)
    print("Backbone Hierarchical Shape Probe")
    print("=" * 70)
    print(f"timm version: {timm.__version__}")

    config = load_config()
    image_size = config.get("dataset", {}).get("image_size", 224)
    cnn_name = config.get("model", {}).get("backbones", {}).get("cnn", {}).get("name", "resnet50")
    vit_name = config.get("model", {}).get("backbones", {}).get("vit", {}).get("name", "swin_tiny_patch4_window7_224")

    print(f"Input image resolution : ({image_size}, {image_size})")
    print(f"CNN backbone model     : {cnn_name}")
    print(f"ViT backbone model     : {vit_name}")
    print("-" * 70)

    print("Instantiating backbones...")
    cnn_backbone = CNNBackbone(model_name=cnn_name, pretrained=True)
    vit_backbone = ViTBackbone(model_name=vit_name, pretrained=True)

    print(f"CNN feature_info channels: {cnn_backbone.out_channels}")
    print(f"ViT feature_info channels: {vit_backbone.out_channels}")
    print(f"ViT permute required     : {vit_backbone.needs_permute} (internal NHWC -> NCHW conversion)")
    print("-" * 70)

    dummy_input = torch.randn(1, 3, image_size, image_size)

    try:
        cnn_features = cnn_backbone(dummy_input)
    except Exception as e:
        print(f"\n[FATAL ERROR] CNN forward failed at resolution {image_size}: {e}")
        sys.exit(1)

    try:
        vit_features = vit_backbone(dummy_input)
    except Exception as e:
        print(f"\n[FATAL ERROR] ViT forward failed at resolution {image_size}: {e}")
        sys.exit(1)

    assert len(cnn_features) == 4, f"Expected 4 CNN stages, got {len(cnn_features)}"
    assert len(vit_features) == 4, f"Expected 4 ViT stages, got {len(vit_features)}"

    print(f"\nEvaluating Stage Resolutions (Input: [1, 3, {image_size}, {image_size}]):")
    print(f"{'Stage':<8} | {'CNN Shape (NCHW)':<24} | {'ViT Shape (NCHW)':<24} | {'Spatial Match?'}")
    print("-" * 70)

    all_matched = True
    for stage_idx in range(4):
        f_cnn = cnn_features[stage_idx]
        f_vit = vit_features[stage_idx]

        h_cnn, w_cnn = f_cnn.shape[2], f_cnn.shape[3]
        h_vit, w_vit = f_vit.shape[2], f_vit.shape[3]

        matched = (h_cnn == h_vit) and (w_cnn == w_vit)
        if not matched:
            all_matched = False

        status = "✓ MATCH" if matched else "✗ MISMATCH"
        print(f"Stage {stage_idx:<2} | {str(list(f_cnn.shape)):<24} | {str(list(f_vit.shape)):<24} | {status}")

    print("-" * 70)

    if not all_matched:
        print("\n[CRITICAL ERROR] One or more stages do not spatially match!")
        print("Ensure input resolution and backbone architectures are properly aligned.")
        sys.exit(1)

    print("\n✓ SUCCESS: All 4 hierarchical stages match spatial resolutions identically!")
    print("=" * 70)


if __name__ == "__main__":
    main()
