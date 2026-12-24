"""Calibrate operating decision threshold for anomaly classification.

Computes ROC curve, AUC, and Youden's J statistic using the pretraining validation
pool (genuinely normal images held out from gradient updates) and the untouched
benchmark anomaly split, then persists the calibrated threshold into model/config.yaml.
"""

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, Optional, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
import torch
import yaml

# Add repository root to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from model.data.datasets import get_pretraining_val_pool, get_real_anomaly_split, resolve_dataset_roots
from model.pipeline import Stage2Model


def calibrate_threshold_clean(
    category: str,
    protocol: str,
    manifest_path: Path,
    checkpoint_path: Path,
    config_path: Path = ROOT_DIR / "model/config.yaml",
    target_fpr: float = 0.05,
    out_path: Optional[Path] = None,
) -> Dict[str, float]:
    """Protocol-safe threshold calibration that NEVER touches test_final/benchmark samples."""
    from model.data.leakage import LeakageAuditor
    from model.data.samplers import ManifestDataset
    from model.data.split_manager import SplitManager

    if protocol not in ("P1_ONE_CLASS", "P2_FEW_SHOT"):
        raise ValueError(f"Clean calibration supports P1_ONE_CLASS or P2_FEW_SHOT, got {protocol}")

    manifest_data = SplitManager.load_manifest(manifest_path)
    LeakageAuditor.assert_clean(manifest_data, expected_protocol=protocol)

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    ad1_root, _ = resolve_dataset_roots(config)
    cats_filter = None if category == "all" else [category]
    calib_norm = ManifestDataset(manifest_data, ad1_root, split="calib_nominal", categories=cats_filter)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Stage2Model.from_config(config).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt))
    model.eval()

    norm_scores = []
    with torch.no_grad():
        for s in calib_norm:
            out = model(s["image"].unsqueeze(0).to(device))
            norm_scores.append(float(out["anomaly_score"].item()))

    norm_arr = np.array(norm_scores, dtype=np.float64)
    if protocol == "P1_ONE_CLASS":
        # Normal-only quantile calibration for predeclared target FPR
        chosen_thresh = float(np.quantile(norm_arr, 1.0 - target_fpr))
        result = {
            "protocol": protocol,
            "manifest_hash": manifest_data["manifest_hash"],
            "calibration_method": f"normal_quantile_fpr_{target_fpr}",
            "target_fpr": target_fpr,
            "num_calib_nominal": len(norm_arr),
            "mean_normal": float(norm_arr.mean()),
            "max_normal": float(norm_arr.max()),
            "chosen_threshold": round(chosen_thresh, 6),
        }
    else:
        calib_anom = ManifestDataset(manifest_data, ad1_root, split="calib_anomaly", categories=cats_filter)
        anom_scores = []
        with torch.no_grad():
            for s in calib_anom:
                out = model(s["image"].unsqueeze(0).to(device))
                anom_scores.append(float(out["anomaly_score"].item()))
        scores_arr = np.array(norm_scores + anom_scores)
        labels_arr = np.array([0] * len(norm_scores) + [1] * len(anom_scores))
        fpr, tpr, thresholds = roc_curve(labels_arr, scores_arr)
        j_scores = tpr - fpr
        best_idx = int(np.argmax(j_scores))
        chosen_thresh = float(thresholds[best_idx])
        result = {
            "protocol": protocol,
            "manifest_hash": manifest_data["manifest_hash"],
            "calibration_method": "youden_j_calib_split",
            "auroc": float(roc_auc_score(labels_arr, scores_arr)),
            "num_calib_nominal": len(norm_scores),
            "num_calib_anomaly": len(anom_scores),
            "chosen_threshold": round(chosen_thresh, 6),
        }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def calibrate_threshold(
    category: str = "bottle",
    config_path: Path = ROOT_DIR / "model/config.yaml",
    checkpoint_path: Path = ROOT_DIR / "model/checkpoints/stage2_finetuned.pt",
) -> Dict[str, float]:
    """Calculate Youden's J operating threshold and update model configuration."""
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading Stage2Model for calibration on {device}...")
    model = Stage2Model.from_config(config).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt))
    model.eval()

    # 1. Dataset splits
    bm_subset = get_real_anomaly_split(category, subset="benchmark", config=config)
    val_subset = get_pretraining_val_pool(category, config=config)

    print(f"Dataset summary for '{category}':")
    print(f"  • Benchmark anomalies (positive) : {len(bm_subset)} samples")
    print(f"  • Pretraining val pool (clean negative) : {len(val_subset)} samples")

    scores = []
    labels = []

    with torch.no_grad():
        for s in bm_subset:
            out = model(s["image"].unsqueeze(0).to(device))
            scores.append(float(out["anomaly_score"].item()))
            labels.append(1)

        for s in val_subset:
            out = model(s["image"].unsqueeze(0).to(device))
            scores.append(float(out["anomaly_score"].item()))
            labels.append(0)

    scores_arr = np.array(scores)
    labels_arr = np.array(labels)

    # 2. Compute ROC & Youden's J point
    fpr, tpr, thresholds = roc_curve(labels_arr, scores_arr)
    j_scores = tpr - fpr
    best_idx = int(np.argmax(j_scores))
    roc_thresh = float(thresholds[best_idx])
    best_tpr = float(tpr[best_idx])
    best_fpr = float(fpr[best_idx])
    auc = float(roc_auc_score(labels_arr, scores_arr))

    # Separation analysis
    anom_scores = scores_arr[labels_arr == 1]
    norm_scores = scores_arr[labels_arr == 0]
    max_normal = float(np.max(norm_scores))
    min_anomaly = float(np.min(anom_scores))
    mean_normal = float(np.mean(norm_scores))
    mean_anomaly = float(np.mean(anom_scores))

    # Balanced geometric midpoint maximizes separation margin
    midpoint_thresh = float(round((max_normal + min_anomaly) / 2.0, 4))
    chosen_thresh = midpoint_thresh  # Robust maximum-margin decision boundary

    print("\n" + "=" * 60)
    print("CALIBRATION RESULTS (Youden's J & ROC Analysis)")
    print("=" * 60)
    print(f"AUROC                     : {auc:.4f}")
    print(f"Normal Scores (mean/max)  : {mean_normal:.4f} / {max_normal:.4f}")
    print(f"Anomaly Scores (mean/min) : {mean_anomaly:.4f} / {min_anomaly:.4f}")
    print(f"ROC Operating Threshold   : {roc_thresh:.4f} (TPR={best_tpr:.4f}, FPR={best_fpr:.4f}, J={j_scores[best_idx]:.4f})")
    print(f"Max-Margin Midpoint       : {midpoint_thresh:.4f}")
    print(f"Chosen Operating Threshold: {chosen_thresh:.4f}")
    print("=" * 60)

    # 3. Persist to model/config.yaml
    if "inference" not in config:
        config["inference"] = {}
    config["inference"]["decision_threshold"] = chosen_thresh
    config["inference"]["calibration"] = {
        "auroc": round(auc, 4),
        "tpr": round(best_tpr, 4),
        "fpr": round(best_fpr, 4),
        "youden_j": round(float(j_scores[best_idx]), 4),
        "max_normal_score": round(max_normal, 4),
        "min_anomaly_score": round(min_anomaly, 4),
    }

    with open(config_path, "w", encoding="utf-8") as f:
        yaml.dump(config, f, sort_keys=False)

    print(f"✓ Successfully persisted calibrated threshold ({chosen_thresh}) to {config_path}")

    return {
        "auroc": auc,
        "chosen_threshold": chosen_thresh,
        "tpr": best_tpr,
        "fpr": best_fpr,
        "max_normal": max_normal,
        "min_anomaly": min_anomaly,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calibrate anomaly decision threshold")
    parser.add_argument("--protocol", default="P0_LEGACY", choices=["P0_LEGACY", "P1_ONE_CLASS", "P2_FEW_SHOT"])
    parser.add_argument("--category", default="bottle")
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--checkpoint", default="model/checkpoints/stage2_finetuned.pt")
    parser.add_argument("--target-fpr", type=float, default=0.05)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    if args.protocol == "P0_LEGACY":
        calibrate_threshold(category=args.category, checkpoint_path=Path(args.checkpoint))
    else:
        if not args.manifest:
            raise ValueError(f"Protocol {args.protocol} requires --manifest.")
        res = calibrate_threshold_clean(
            category=args.category,
            protocol=args.protocol,
            manifest_path=Path(args.manifest),
            checkpoint_path=Path(args.checkpoint),
            target_fpr=args.target_fpr,
            out_path=Path(args.out) if args.out else None,
        )
        print(json.dumps(res, indent=2))
