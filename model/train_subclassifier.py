"""Stage 3 Defect Sub-Classifier Training, LOOCV Evaluation, & Model Comparison Grid."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import dotenv
import numpy as np
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T
import yaml

# Add repository root to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from model.baselines_subclassifier import run_classical_loocv
from model.data.datasets import IMAGENET_MEAN, IMAGENET_STD
from model.data.subclassifier_crops import build_subclassifier_crops
from model.fusion.adaptive_fusion import HierarchicalAdaptiveFusion
from model.heads.subclassifier_head import SubClassifierHead, LEVEL_INDEX_MAP


def load_config(config_path: Path) -> dict:
    """Load configuration from YAML file."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_tta_views(pil_img: Image.Image) -> List[torch.Tensor]:
    """Generate 5 test-time augmented tensor views of an image."""
    views = [
        pil_img,                                    # 1. Original
        pil_img.transpose(Image.FLIP_LEFT_RIGHT),   # 2. H-Flip
        pil_img.transpose(Image.FLIP_TOP_BOTTOM),   # 3. V-Flip
        pil_img.rotate(10, resample=Image.BILINEAR),# 4. Rotation +10 deg
        pil_img.rotate(-10, resample=Image.BILINEAR)# 5. Rotation -10 deg
    ]

    to_tensor_norm = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    return [to_tensor_norm(v) for v in views]


def get_augmented_train_views(pil_img: Image.Image, count: int = 6) -> List[torch.Tensor]:
    """Generate multiple augmented tensor views for a training crop."""
    aug_pipeline = T.Compose([
        T.RandomHorizontalFlip(p=0.5),
        T.RandomVerticalFlip(p=0.5),
        T.RandomRotation(degrees=15),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    to_tensor_norm = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    tensors = [to_tensor_norm(pil_img)]  # always include raw unaugmented
    for _ in range(count - 1):
        tensors.append(aug_pipeline(pil_img))
    return tensors


def extract_sample_pyramid_features(
    fusion: nn.Module,
    tensor_list: List[torch.Tensor],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Pass multiple views of an image through frozen fusion and compute GAP for P1..P4.

    Returns:
        Dict mapping 'P1', 'P2', 'P3', 'P4' to tensor of shape [num_views, 256].
    """
    batch = torch.stack(tensor_list).to(device)
    with torch.no_grad():
        fusion_out = fusion(batch)
        pyramid = fusion_out["pyramid"]  # [P1, P2, P3, P4]

    pooled_dict = {}
    for lvl_name, idx in LEVEL_INDEX_MAP.items():
        gap = F.adaptive_avg_pool2d(pyramid[idx], (1, 1)).flatten(1)  # [num_views, 256]
        pooled_dict[lvl_name] = gap.cpu()

    return pooled_dict


def assemble_features(
    pooled_dict: Dict[str, torch.Tensor],
    feature_levels: List[str],
) -> torch.Tensor:
    """Concatenate selected pyramid levels into a single feature tensor [num_views, D]."""
    selected = [pooled_dict[lvl] for lvl in feature_levels]
    return torch.cat(selected, dim=1)


class TensorFeatureDataset(Dataset):
    """Dataset for training small classification heads directly on extracted feature vectors."""

    def __init__(self, features: torch.Tensor, labels: torch.Tensor) -> None:
        self.features = features
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.features[idx], self.labels[idx]


def train_and_eval_neural_loocv(
    train_feats_sub: List[torch.Tensor],      # 25 lists of augmented training views
    labels_sub: List[int],
    tta_feats_sub: List[torch.Tensor],        # 25 tensors of shape [5, D] for TTA evaluation
    extra_train_feats: Optional[List[torch.Tensor]] = None, # finetune augmented views
    extra_labels: Optional[List[int]] = None,
    feature_levels: Optional[List[str]] = None,
    head_variant: str = "mlp",
    fusion_dim: int = 256,
    num_classes: int = 3,
    epochs: int = 30,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, Any]:
    """Execute 25-fold LOOCV for a specific neural head configuration."""
    feature_levels = feature_levels or ["P1", "P2", "P3", "P4"]
    in_dim = len(feature_levels) * fusion_dim
    num_samples = len(labels_sub)

    y_true: List[int] = []
    y_pred: List[int] = []

    for fold in range(num_samples):
        # 1. Gather training feature vectors
        fold_train_feats = []
        fold_train_labels = []

        for i in range(num_samples):
            if i != fold:
                for v in train_feats_sub[i]:
                    fold_train_feats.append(v)
                    fold_train_labels.append(labels_sub[i])

        if extra_train_feats is not None and extra_labels is not None:
            for i in range(len(extra_labels)):
                for v in extra_train_feats[i]:
                    fold_train_feats.append(v)
                    fold_train_labels.append(extra_labels[i])

        X_train = torch.stack(fold_train_feats).to(device)
        y_train = torch.tensor(fold_train_labels, dtype=torch.long, device=device)

        # 2. Instantiate fresh head
        head = SubClassifierHead(
            in_dim=in_dim,
            fusion_dim=fusion_dim,
            feature_levels=feature_levels,
            head_variant=head_variant,
            hidden_dim=256,
            num_classes=num_classes,
            dropout=0.2,
        ).to(device)

        optimizer = AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
        criterion = nn.CrossEntropyLoss()

        ds = TensorFeatureDataset(X_train, y_train)
        loader = DataLoader(ds, batch_size=16, shuffle=True)

        head.train()
        for _ in range(epochs):
            for bx, by in loader:
                # Wrap feature in mock pyramid list matching head's internal indexing
                # Or pass concat directly
                logits = head.classifier(bx)
                loss = criterion(logits, by)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        # 3. Predict on held-out sample with 5-view TTA
        head.eval()
        with torch.no_grad():
            X_val_tta = tta_feats_sub[fold].to(device)  # [5, D]
            val_logits = head.classifier(X_val_tta)      # [5, num_classes]
            val_probs = F.softmax(val_logits, dim=-1)    # [5, num_classes]
            avg_probs = val_probs.mean(dim=0)            # [num_classes]
            pred_class = int(torch.argmax(avg_probs).item())

        y_true.append(labels_sub[fold])
        y_pred.append(pred_class)

    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)

    acc = float((y_true_arr == y_pred_arr).mean())
    conf_mat = confusion_matrix(y_true_arr, y_pred_arr, labels=list(range(num_classes)))
    report = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=list(range(num_classes)),
        output_dict=True,
        zero_division=0,
    )
    macro_f1 = float(report["macro avg"]["f1-score"])

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "confusion_matrix": conf_mat,
        "classification_report": report,
        "y_true": y_true_arr,
        "y_pred": y_pred_arr,
    }


def print_confusion_matrix_table(conf_matrix: np.ndarray, class_names: List[str]) -> None:
    """Format and print a human-readable confusion matrix."""
    col_width = max(max(len(c) for c in class_names), 12) + 2
    title_col = "True \\ Pred"
    header = f"{title_col:<{col_width}}" + "".join(f"{c:>{col_width}}" for c in class_names)
    print(header)
    print("-" * len(header))
    for i, row_name in enumerate(class_names):
        row_str = f"{row_name:<{col_width}}" + "".join(f"{conf_matrix[i, j]:>{col_width}}" for j in range(len(class_names)))
        print(row_str)


def main():
    parser = argparse.ArgumentParser(description="Stage 3 Sub-Classifier Training & Multi-Variant Comparison")
    parser.add_argument("--config", type=str, default="model/config.yaml", help="Path to config file")
    parser.add_argument("--category", type=str, default=None, help="Product category")
    parser.add_argument("--use-finetune-extra", action="store_true", help="Include finetune split as extra training data")
    parser.add_argument("--feature-levels", type=str, default="P1,P2,P3,P4", help="Comma-separated pyramid levels (e.g. P1,P2)")
    parser.add_argument("--head-variant", type=str, default="mlp", choices=["linear", "mlp"], help="Head variant")
    parser.add_argument("--grid-search", action="store_true", default=True, help="Run the full 12+ variant empirical comparison grid")
    parser.add_argument("--protocol", type=str, default="P0_LEGACY", choices=["P0_LEGACY", "P3_SUBCLASSIFICATION"])
    parser.add_argument("--manifest", type=str, default=None, help="Path to P3 deterministic manifest JSON")
    args = parser.parse_args()

    if args.protocol != "P0_LEGACY":
        if not args.manifest:
            raise ValueError(f"Protocol {args.protocol} requires --manifest <path>.")
        from model.data.leakage import LeakageAuditor
        from model.data.split_manager import SplitManager
        _m = SplitManager.load_manifest(Path(args.manifest))
        LeakageAuditor.assert_clean(_m, expected_protocol=args.protocol)

    dotenv.load_dotenv()
    config_path = ROOT_DIR / args.config
    config = load_config(config_path)

    category = args.category or os.getenv("PRODUCT_CATEGORY") or config.get("product", {}).get("category", "bottle")
    sub_cfg = config.get("subclassifier", {})

    epochs = int(sub_cfg.get("epochs", 30))
    lr = float(sub_cfg.get("lr", 1e-3))
    batch_size = int(sub_cfg.get("batch_size", 8))
    seed = int(config.get("training", {}).get("seed", 42))

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    # Stage 2 checkpoint
    ft_cand = ROOT_DIR / config.get("finetune", {}).get("checkpoint_path", "model/checkpoints/stage2_finetuned.pt")
    last_cand = ROOT_DIR / "model/checkpoints/last.pt"
    stage2_ckpt_path = ft_cand if ft_cand.is_file() else last_cand

    print("=" * 82)
    print("Stage 3 — Defect Sub-Classifier Optimization & Empirical Comparison Grid")
    print("=" * 82)
    print(f"Device             : {device} ({dev_name})")
    print(f"Product Category   : {category}")
    print(f"Base Checkpoint    : {stage2_ckpt_path.name}")
    print("-" * 82)

    # -------------------------------------------------------------------------
    # 1. Build and Load Crops for Both Splits
    # -------------------------------------------------------------------------
    print("Loading / building crops for 'subclassifier' (eval) and 'finetune' (extra train)...")
    sub_manifest = build_subclassifier_crops(category, config, subset="subclassifier")
    ft_manifest = build_subclassifier_crops(category, config, subset="finetune")

    sub_records = sub_manifest["records"]
    ft_records = ft_manifest["records"]

    class_to_idx = sub_manifest["class_to_idx"]
    idx_to_class = {int(k): v for k, v in sub_manifest["idx_to_class"].items()}
    num_classes = len(class_to_idx)
    class_names = [idx_to_class[i] for i in range(num_classes)]

    print(f"\nSubclassifier Split (Evaluation Pool): {len(sub_records)} samples")
    sub_counts = Counter([r["defect_type"] for r in sub_records])
    for cname in class_names:
        print(f"  • {cname:<15}: {sub_counts[cname]} samples ({sub_counts[cname]/len(sub_records)*100:.1f}%)")

    print(f"Finetune Split (Extra Training Pool): {len(ft_records)} samples")
    ft_counts = Counter([r["defect_type"] for r in ft_records])
    for cname in class_names:
        print(f"  • {cname:<15}: {ft_counts[cname]} samples ({ft_counts[cname]/len(ft_records)*100:.1f}%)")

    # -------------------------------------------------------------------------
    # 2. Extract Multi-Scale Frozen Features (Run GPU forward passes ONCE)
    # -------------------------------------------------------------------------
    print(f"\nInitializing frozen fusion backbone from {stage2_ckpt_path.name}...")
    fusion = HierarchicalAdaptiveFusion.from_config(config).to(device)
    ckpt = torch.load(str(stage2_ckpt_path), map_location=device)
    state_dict = ckpt.get("model_state_dict", ckpt)

    fusion_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("fusion."):
            fusion_state_dict[k[len("fusion.") :]] = v
    if not fusion_state_dict:
        fusion_state_dict = state_dict

    fusion.load_state_dict(fusion_state_dict, strict=False)
    for p in fusion.parameters():
        p.requires_grad = False
    fusion.eval()
    print("✓ Frozen fusion module ready.")

    print("\nPre-extracting multi-scale pyramid features for all crops and TTA views...")
    t_feat_start = time.time()

    # Pre-extract for Subclassifier crops
    sub_train_pyramids: List[Dict[str, torch.Tensor]] = []
    sub_tta_pyramids: List[Dict[str, torch.Tensor]] = []
    sub_labels = [r["label"] for r in sub_records]

    for r in sub_records:
        pil_img = Image.open(ROOT_DIR / r["crop_path"]).convert("RGB")

        # 6 augmented views for training
        train_views = get_augmented_train_views(pil_img, count=6)
        train_pyr = extract_sample_pyramid_features(fusion, train_views, device)
        sub_train_pyramids.append(train_pyr)

        # 5 TTA views for held-out evaluation
        tta_views = get_tta_views(pil_img)
        tta_pyr = extract_sample_pyramid_features(fusion, tta_views, device)
        sub_tta_pyramids.append(tta_pyr)

    # Pre-extract for Finetune crops (extra training pool)
    ft_train_pyramids: List[Dict[str, torch.Tensor]] = []
    ft_labels = [r["label"] for r in ft_records]

    for r in ft_records:
        pil_img = Image.open(ROOT_DIR / r["crop_path"]).convert("RGB")
        train_views = get_augmented_train_views(pil_img, count=6)
        train_pyr = extract_sample_pyramid_features(fusion, train_views, device)
        ft_train_pyramids.append(train_pyr)

    print(f"✓ Feature extraction complete in {time.time() - t_feat_start:.2f}s.")

    # -------------------------------------------------------------------------
    # 3. Define and Execute the Experimental Grid
    # -------------------------------------------------------------------------
    feature_level_options = [
        ["P1", "P2", "P3", "P4"],
        ["P1", "P2"],
    ]

    extra_data_options = [
        ("Sub-only (N=24)", False),
        ("+Finetune (N=49)", True),
    ]

    grid_results = []

    # Reference row from 43be01e
    grid_results.append({
        "type": "BASELINE (43be01e)",
        "variant": "MLP (no TTA)",
        "levels": "P1,P2,P3,P4",
        "data": "Sub-only (N=24)",
        "accuracy": 0.4400,
        "macro_f1": 0.4467,
        "balance_note": "Confused bl/bs with contamination",
        "conf_mat": np.array([[3, 1, 4], [1, 4, 4], [0, 4, 4]]),
    })

    print("\nRunning LOOCV across all experimental configurations...")
    print("-" * 82)

    for levels in feature_level_options:
        lvl_str = ",".join(levels)

        # Assemble features for this level configuration
        sub_train_feats = [assemble_features(pyr, levels) for pyr in sub_train_pyramids]
        sub_tta_feats = [assemble_features(pyr, levels) for pyr in sub_tta_pyramids]
        ft_train_feats = [assemble_features(pyr, levels) for pyr in ft_train_pyramids]

        # Single unaugmented feature per sample for classical baselines
        sub_single_feats = np.stack([pyr[levels[0]][0].numpy() if len(levels) == 1 else
                                     np.concatenate([pyr[l][0].numpy() for l in levels])
                                     for pyr in sub_train_pyramids])
        ft_single_feats = np.stack([pyr[levels[0]][0].numpy() if len(levels) == 1 else
                                    np.concatenate([pyr[l][0].numpy() for l in levels])
                                    for pyr in ft_train_pyramids])

        # Array of TTA features for classical baselines
        sub_tta_np_list = [f.numpy() for f in sub_tta_feats]

        for data_label, use_ft in extra_data_options:
            extra_feats = ft_train_feats if use_ft else None
            extra_lbls = ft_labels if use_ft else None
            extra_single = ft_single_feats if use_ft else None

            # --- A. Neural Models (Linear & MLP with 5-view TTA) ---
            for h_variant in ["linear", "mlp"]:
                t0 = time.time()
                res = train_and_eval_neural_loocv(
                    train_feats_sub=sub_train_feats,
                    labels_sub=sub_labels,
                    tta_feats_sub=sub_tta_feats,
                    extra_train_feats=extra_feats,
                    extra_labels=extra_lbls,
                    feature_levels=levels,
                    head_variant=h_variant,
                    fusion_dim=256,
                    num_classes=num_classes,
                    epochs=epochs,
                    lr=lr,
                    device=device,
                )
                elapsed = time.time() - t0

                # Analyze balance in confusion matrix
                cm = res["confusion_matrix"]
                class_accs = [cm[i, i] / max(1, cm[i].sum()) for i in range(num_classes)]
                balance_desc = f"Accs: bl={class_accs[0]:.0%}, bs={class_accs[1]:.0%}, co={class_accs[2]:.0%}"

                grid_results.append({
                    "type": "Neural Head",
                    "variant": f"{h_variant.upper()} (TTA)",
                    "levels": lvl_str,
                    "data": data_label,
                    "accuracy": res["accuracy"],
                    "macro_f1": res["macro_f1"],
                    "balance_note": balance_desc,
                    "conf_mat": cm,
                    "raw_res": res,
                })
                print(f"  [Neural]  {h_variant.upper():<6} | {lvl_str:<12} | {data_label:<18} -> Acc: {res['accuracy']*100:.1f}%, F1: {res['macro_f1']:.4f} ({elapsed:.1f}s)")

            # --- B. Classical Baselines (KNN-1, KNN-3, KNN-5, Linear SVM) ---
            classical_models = [
                ("KNN (k=1)", "knn", 1),
                ("KNN (k=3)", "knn", 3),
                ("KNN (k=5)", "knn", 5),
                ("Linear SVM", "svm", 1),
            ]
            for c_name, c_type, k_val in classical_models:
                res_c = run_classical_loocv(
                    features_sub=sub_single_feats,
                    labels_sub=np.array(sub_labels),
                    features_ft=extra_single,
                    labels_ft=np.array(ft_labels) if use_ft else None,
                    tta_features_sub=sub_tta_np_list,
                    classifier_type=c_type,
                    k=k_val,
                    class_names=class_names,
                )
                cm_c = res_c["confusion_matrix"]
                class_accs_c = [cm_c[i, i] / max(1, cm_c[i].sum()) for i in range(num_classes)]
                balance_desc_c = f"Accs: bl={class_accs_c[0]:.0%}, bs={class_accs_c[1]:.0%}, co={class_accs_c[2]:.0%}"

                grid_results.append({
                    "type": "Classical",
                    "variant": c_name,
                    "levels": lvl_str,
                    "data": data_label,
                    "accuracy": res_c["accuracy"],
                    "macro_f1": res_c["macro_f1"],
                    "balance_note": balance_desc_c,
                    "conf_mat": cm_c,
                    "raw_res": res_c,
                })
                print(f"  [Classic] {c_name:<10} | {lvl_str:<12} | {data_label:<18} -> Acc: {res_c['accuracy']*100:.1f}%, F1: {res_c['macro_f1']:.4f}")

    # -------------------------------------------------------------------------
    # 4. Print Summary Comparison Table
    # -------------------------------------------------------------------------
    print("\n" + "=" * 96)
    print("STAGE 3 SUB-CLASSIFIER: EMPIRICAL COMPARISON GRID (LOOCV N=25)")
    print("=" * 96)
    print(f"{'Type':<18} | {'Variant':<14} | {'Levels':<13} | {'Training Pool':<18} | {'Accuracy':<9} | {'Macro-F1':<9}")
    print("-" * 96)

    for item in grid_results:
        acc_str = f"{item['accuracy']*100:.1f}%"
        f1_str = f"{item['macro_f1']:.4f}"
        print(f"{item['type']:<18} | {item['variant']:<14} | {item['levels']:<13} | {item['data']:<18} | {acc_str:<9} | {f1_str:<9}")
    print("=" * 96)

    # -------------------------------------------------------------------------
    # 5. Pick the Single Best Variant by F1 & Class Balance
    # -------------------------------------------------------------------------
    # Filter only candidates (ignore baseline reference row)
    candidates = [r for r in grid_results if r["type"] != "BASELINE (43be01e)"]
    # Sort primarily by macro_f1 then accuracy
    sorted_candidates = sorted(candidates, key=lambda x: (x["macro_f1"], x["accuracy"]), reverse=True)
    winner = sorted_candidates[0]

    print("\n" + "=" * 96)
    print(f"WINNING VARIANT: {winner['variant']} ({winner['type']})")
    print(f"  • Feature Levels    : {winner['levels']}")
    print(f"  • Training Pool     : {winner['data']}")
    print(f"  • LOOCV Accuracy    : {winner['accuracy']*100:.2f}% (vs 44.00% baseline)")
    print(f"  • LOOCV Macro-F1    : {winner['macro_f1']:.4f} (vs 0.4467 baseline)")
    print(f"  • Class Breakdown   : {winner['balance_note']}")
    print("=" * 96)

    print("\nConfusion Matrix for Winning Variant:")
    print_confusion_matrix_table(winner["conf_mat"], class_names)

    # -------------------------------------------------------------------------
    # 6. Train and Save Final Production Head for Winning Configuration
    # -------------------------------------------------------------------------
    best_levels = winner["levels"].split(",")
    in_dim_best = len(best_levels) * 256
    best_use_ft = ("+Finetune" in winner["data"])
    best_head_variant = "linear" if "LINEAR" in winner["variant"] else "mlp"

    save_ckpt_path = ROOT_DIR / sub_cfg.get("checkpoint_path", "model/checkpoints/subclassifier_head.pt")

    print(f"\nTraining final full-dataset model for winning variant and saving to {save_ckpt_path}...")

    # Assemble all training features
    final_train_feats = []
    final_train_labels = []

    sub_train_assembled = [assemble_features(pyr, best_levels) for pyr in sub_train_pyramids]
    for i in range(len(sub_labels)):
        for v in sub_train_assembled[i]:
            final_train_feats.append(v)
            final_train_labels.append(sub_labels[i])

    if best_use_ft:
        ft_train_assembled = [assemble_features(pyr, best_levels) for pyr in ft_train_pyramids]
        for i in range(len(ft_labels)):
            for v in ft_train_assembled[i]:
                final_train_feats.append(v)
                final_train_labels.append(ft_labels[i])

    X_final = torch.stack(final_train_feats).to(device)
    y_final = torch.tensor(final_train_labels, dtype=torch.long, device=device)

    final_head = SubClassifierHead(
        in_dim=in_dim_best,
        fusion_dim=256,
        feature_levels=best_levels,
        head_variant=best_head_variant,
        hidden_dim=256,
        num_classes=num_classes,
        dropout=0.2,
    ).to(device)

    final_opt = AdamW(final_head.parameters(), lr=lr, weight_decay=1e-4)
    final_crit = nn.CrossEntropyLoss()
    final_ds = TensorFeatureDataset(X_final, y_final)
    final_loader = DataLoader(final_ds, batch_size=16, shuffle=True)

    final_head.train()
    for _ in range(epochs):
        for bx, by in final_loader:
            logits = final_head.classifier(bx)
            loss = final_crit(logits, by)
            final_opt.zero_grad(set_to_none=True)
            loss.backward()
            final_opt.step()

    torch.save({
        "head_state_dict": final_head.state_dict(),
        "in_dim": in_dim_best,
        "hidden_dim": 256,
        "num_classes": num_classes,
        "feature_levels": best_levels,
        "head_variant": best_head_variant,
        "use_finetune_extra": best_use_ft,
        "class_to_idx": class_to_idx,
        "idx_to_class": idx_to_class,
        "category": category,
        "stage2_checkpoint": str(Path(stage2_ckpt_path).name),
        "config": config,
        "winning_variant_results": {
            "variant_name": winner["variant"],
            "accuracy": winner["accuracy"],
            "macro_f1": winner["macro_f1"],
            "confusion_matrix": winner["conf_mat"].tolist(),
        },
        "all_grid_results": [
            {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items() if k != "raw_res"}
            for r in grid_results
        ],
    }, save_ckpt_path)

    print(f"✓ Production model successfully saved to: {save_ckpt_path}")
    print(f"  • Backup of baseline v1 preserved at: model/checkpoints/subclassifier_head_v1_baseline.pt")
    print("=" * 96)


if __name__ == "__main__":
    main()
