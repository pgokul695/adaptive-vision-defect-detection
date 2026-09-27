"""Verification and demonstration script for multimodal diagnostic reasoning.

Runs end-to-end reasoning on a curated set of benchmark images (including multiple defect
types and nominal good cases) using Gemini or template fallback.
Demonstrates:
1. Grounded multimodal reasoning using the Gemini API.
2. Automated consistency checking against pipeline telemetry.
3. Deterministic template fallback path for offline/error resilience.
"""

import argparse
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import cv2
import dotenv
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import torchvision.transforms as T
import yaml

# Add repository root to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))

from model.data.datasets import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    get_real_anomaly_split,
    load_category_dataset,
)
from model.data.subclassifier_crops import compute_crop_from_prediction
from model.explainability.fusion_importance import compute_fusion_importance
from model.explainability.gradcam import compute_gradcam
from model.heads.subclassifier_head import LEVEL_INDEX_MAP, SubClassifierHead
from model.pipeline import Stage2Model
from model.reasoning.evidence import build_evidence, render_overlay_image
from model.reasoning.gemini_client import get_gemini_client
from model.reasoning.iad_r1_reasoning import generate_reasoning


def load_config(config_path: Path) -> dict:
    """Load configuration from YAML file."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def predict_defect(
    stage2_model: Stage2Model,
    sub_head: SubClassifierHead,
    sample: Dict[str, Any],
    anom_map: np.ndarray,
    config: dict,
    idx_to_class: Dict[int, str],
    device: torch.device,
) -> Tuple[str, float]:
    """Run Stage 3 sub-classification on localized anomaly crop."""
    (y1, x1, y2, x2), _ = compute_crop_from_prediction(anom_map, config)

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
        mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(3, 1, 1)
        std = np.array(IMAGENET_STD, dtype=np.float32).reshape(3, 1, 1)
        arr = sample["image"].detach().cpu().numpy() * std + mean
        rgb_np = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
        rgb_np = np.transpose(rgb_np, (1, 2, 0))
        crop_pil = Image.fromarray(rgb_np[y1:y2, x1:x2]).resize((224, 224), Image.BILINEAR)

    to_tensor = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    crop_tensor = to_tensor(crop_pil).unsqueeze(0).to(device)

    with torch.no_grad():
        fusion_out = stage2_model.fusion(crop_tensor)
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


def main():
    parser = argparse.ArgumentParser(description="Multimodal Diagnostic Reasoning Verification")
    parser.add_argument("--config", type=str, default="model/config.yaml", help="Path to config file")
    parser.add_argument("--category", type=str, default=None, help="Product category override")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to Stage 2 checkpoint")
    parser.add_argument("--subclassifier-checkpoint", type=str, default=None, help="Path to Stage 3 checkpoint")
    parser.add_argument("--num-samples", type=int, default=6, help="Number of benchmark samples to evaluate")
    parser.add_argument("--force-fallback", action="store_true", help="Force template fallback across all samples")
    parser.add_argument("--mock", action="store_true", help="Run with mock Gemini output (no network/quota call)")
    args = parser.parse_args()

    dotenv.load_dotenv()
    config_path = ROOT_DIR / args.config
    config = load_config(config_path)

    category = args.category or config.get("product", {}).get("category", "bottle")
    reasoning_cfg = config.get("reasoning", {})
    if args.mock:
        reasoning_cfg["mock"] = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 90)
    print("Adaptive Vision Defect Detection — Multimodal Diagnostic Reasoning")
    print("=" * 90)
    print(f"Device              : {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print(f"Category            : {category}")
    print(f"Provider            : {reasoning_cfg.get('provider', 'gemini')}")
    print(f"Model               : {reasoning_cfg.get('model', 'gemini-3.5-flash-lite')}")
    print(f"Fallback Model      : {reasoning_cfg.get('fallback_model', 'gemini-3.6-flash')}")
    print(f"Force Fallback      : {args.force_fallback}")
    print(f"Mock Mode           : {reasoning_cfg.get('mock', False)}")

    # 1. Load Stage 2 Model
    s2_ckpt_path = Path(
        args.checkpoint
        or config.get("finetune", {}).get("checkpoint_path", "model/checkpoints/stage2_finetuned.pt")
    )
    if not s2_ckpt_path.is_absolute():
        s2_ckpt_path = ROOT_DIR / s2_ckpt_path

    print(f"Loading Stage 2 Model from: {s2_ckpt_path.name}")
    stage2_model = Stage2Model.from_config(config).to(device)
    s2_ckpt = torch.load(str(s2_ckpt_path), map_location=device)
    stage2_model.load_state_dict(s2_ckpt.get("model_state_dict", s2_ckpt))
    stage2_model.eval()

    # 2. Load Stage 3 Subclassifier Head
    s3_ckpt_path = Path(
        args.subclassifier_checkpoint
        or config.get("subclassifier", {}).get("checkpoint_path", "model/checkpoints/subclassifier_head.pt")
    )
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

    # 3. Assemble Curated Evaluation Set (~6 images: diverse defects + nominal cases)
    bm_subset = get_real_anomaly_split(category, subset="benchmark", config=config)
    test_ds = load_category_dataset(category, split="test", config=config)
    good_indices = [i for i, s in enumerate(test_ds.samples) if s["label"] == 0]
    good_samples = [test_ds[i] for i in good_indices]

    defects_by_type: Dict[str, List[Dict[str, Any]]] = {}
    for s in bm_subset:
        dt = s.get("defect_type", "anomaly")
        defects_by_type.setdefault(dt, []).append(s)

    selected: List[Tuple[Dict[str, Any], str]] = []
    # Pick 1-2 of each defect type
    for dt, s_list in sorted(defects_by_type.items()):
        if s_list:
            selected.append((s_list[0], dt))
        if len(s_list) > 1 and len(selected) < args.num_samples - 1:
            selected.append((s_list[1], dt))

    # Add 1-2 good/nominal samples
    for g in good_samples:
        if len(selected) < args.num_samples:
            selected.append((g, "good"))

    selected = selected[: args.num_samples]

    print("\n" + "=" * 90)
    print(f"RUNNING REASONING PIPELINE ON {len(selected)} SAMPLES")
    print("=" * 90)

    results_summary: List[Dict[str, Any]] = []

    for idx, (sample, sample_type) in enumerate(selected, start=1):
        stem = Path(sample.get("image_path", f"sample_{idx}")).stem
        x = sample["image"].unsqueeze(0).to(device)

        # Stage 2 Anomaly Localization
        with torch.no_grad():
            stage2_out = stage2_model(x)
            anomaly_score = float(stage2_out["anomaly_score"].item())
            anom_map = stage2_out["anomaly_map"].squeeze().cpu().numpy()

        is_anomalous = anomaly_score >= 0.50
        stage3_out = None
        if is_anomalous:
            pred_cls, conf = predict_defect(
                stage2_model, sub_head, sample, anom_map, config, idx_to_class, device
            )
            stage3_out = {"defect_type": pred_cls, "confidence": conf}

        # Grad-CAM and Fusion telemetry
        gradcam_res = compute_gradcam(stage2_model, x)
        fusion_res = compute_fusion_importance(stage2_model, x)

        # Assemble evidence package and overlay image
        evidence = build_evidence(
            stage2_output=stage2_out,
            stage3_output=stage3_out,
            gradcam_result=gradcam_res,
            fusion_importance_result=fusion_res,
            config=config,
        )
        overlay_img = render_overlay_image(sample["image"], anom_map)

        # Generate diagnostic reasoning
        reasoning_res = generate_reasoning(
            evidence=evidence,
            overlay_image=overlay_img,
            config=reasoning_cfg,
            force_fallback=args.force_fallback,
        )

        results_summary.append({
            "idx": idx,
            "sample_name": stem,
            "sample_type": sample_type,
            "decision": evidence.decision,
            "anomaly_score": anomaly_score,
            "defect_type": evidence.defect_type,
            "source": reasoning_res["source"],
            "consistency_flag": reasoning_res["consistency_flag"],
            "text": reasoning_res["text"],
        })

        # Print formatted report per sample
        print(f"\n[{idx}/{len(selected)}] SAMPLE: {stem}  (Ground Truth: {sample_type.upper()})")
        print(f"  • Telemetry Verdict : {evidence.decision.upper()} (Score: {anomaly_score:.4f}, Region: {evidence.region})")
        if evidence.decision == "anomalous":
            print(f"  • Stage 3 Defect    : '{evidence.defect_type}' (Confidence: {evidence.confidence*100:.1f}%)")
        print(f"  • Reasoning Source  : {reasoning_res['source']}")
        print(f"  • Consistency Flag  : {reasoning_res['consistency_flag']}")
        print(f"  • Diagnostic Text   :\n    \"{reasoning_res['text']}\"")
        print("-" * 90)

    # 4. Deliberate forced fallback test (demonstrating template path independently)
    if not args.force_fallback:
        print("\n" + "=" * 90)
        print("FORCED FALLBACK PATH TEST (--force-fallback verification)")
        print("=" * 90)
        test_sample, test_type = selected[0]
        x_test = test_sample["image"].unsqueeze(0).to(device)
        with torch.no_grad():
            s2_out = stage2_model(x_test)
            anom_map_test = s2_out["anomaly_map"].squeeze().cpu().numpy()
        pred_cls, conf = predict_defect(
            stage2_model, sub_head, test_sample, anom_map_test, config, idx_to_class, device
        )
        ev_test = build_evidence(
            stage2_output=s2_out,
            stage3_output={"defect_type": pred_cls, "confidence": conf},
            config=config,
        )
        fallback_res = generate_reasoning(ev_test, force_fallback=True)
        print(f"Forced Fallback Source : {fallback_res['source']}")
        print(f"Consistency Flag       : {fallback_res['consistency_flag']}")
        print(f"Generated Output Text  :\n  \"{fallback_res['text']}\"")
        print("=" * 90)

    # Summary table
    print("\n" + "=" * 90)
    print("REASONING VERIFICATION SUMMARY TABLE")
    print("=" * 90)
    print(f"{'Idx':<4} {'Sample':<16} {'GT Type':<16} {'Verdict':<12} {'Source':<18} {'Consistent':<10}")
    print("-" * 90)
    for r in results_summary:
        print(
            f"{r['idx']:<4} {r['sample_name']:<16} {r['sample_type']:<16} "
            f"{r['decision']:<12} {r['source']:<18} {str(r['consistency_flag']):<10}"
        )
    print("=" * 90)


if __name__ == "__main__":
    main()
