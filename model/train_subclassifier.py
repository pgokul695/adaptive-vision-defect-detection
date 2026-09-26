"""Stage 3 Defect Sub-Classifier Training & Leave-One-Out Cross-Validation."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Tuple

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

from model.data.datasets import IMAGENET_MEAN, IMAGENET_STD
from model.data.subclassifier_crops import build_subclassifier_crops
from model.fusion.adaptive_fusion import HierarchicalAdaptiveFusion
from model.heads.subclassifier_head import SubClassifierHead


def load_config(config_path: Path) -> dict:
    """Load configuration from YAML file."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class CropsDataset(Dataset):
    """Dataset serving cached defect crops with optional augmentations."""

    def __init__(self, records: List[Dict[str, Any]], transform=None) -> None:
        super().__init__()
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        crop_path = ROOT_DIR / rec["crop_path"]
        image = Image.open(crop_path).convert("RGB")

        if self.transform is not None:
            image_tensor = self.transform(image)
        else:
            image_tensor = T.functional.to_tensor(image)

        return {
            "image": image_tensor,
            "label": int(rec["label"]),
            "defect_type": rec["defect_type"],
            "sample_idx": rec["sample_idx"],
            "original_image_path": rec.get("original_image_path", ""),
            "crop_path": rec["crop_path"],
        }


def get_transforms() -> Tuple[T.Compose, T.Compose]:
    """Return training (augmented) and evaluation transforms for crops."""
    train_transform = T.Compose([
        T.RandomHorizontalFlip(p=0.5),
        T.RandomVerticalFlip(p=0.5),
        T.RandomRotation(degrees=15),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    eval_transform = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    return train_transform, eval_transform


def train_single_head(
    head: nn.Module,
    fusion: nn.Module,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    epochs: int,
) -> None:
    """Train head for a fixed number of epochs over train_loader with frozen fusion."""
    for _ in range(epochs):
        head.train()
        for batch in train_loader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)

            with torch.no_grad():
                fusion_out = fusion(images)
                pyramid = fusion_out["pyramid"]

            logits = head(pyramid)
            loss = criterion(logits, labels)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()


def evaluate_single_sample(
    head: nn.Module,
    fusion: nn.Module,
    sample: Dict[str, Any],
    device: torch.device,
) -> Tuple[int, List[float]]:
    """Run inference on a single held-out crop sample."""
    head.eval()
    img_tensor = sample["image"].unsqueeze(0).to(device)
    with torch.no_grad():
        fusion_out = fusion(img_tensor)
        pyramid = fusion_out["pyramid"]
        logits = head(pyramid)
        probs = F.softmax(logits, dim=-1).squeeze().cpu().numpy().tolist()
        pred_label = int(torch.argmax(logits, dim=-1).item())
    return pred_label, probs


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
    parser = argparse.ArgumentParser(description="Stage 3 Defect Sub-Classifier Training")
    parser.add_argument("--config", type=str, default="model/config.yaml", help="Path to config file")
    parser.add_argument("--category", type=str, default=None, help="Product category")
    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs per fold")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size")
    parser.add_argument("--checkpoint-path", type=str, default=None, help="Output checkpoint path")
    parser.add_argument("--rebuild-crops", action="store_true", help="Force rebuild crops cache")
    args = parser.parse_args()

    dotenv.load_dotenv()
    config_path = ROOT_DIR / args.config
    config = load_config(config_path)

    category = args.category or os.getenv("PRODUCT_CATEGORY") or config.get("product", {}).get("category", "bottle")
    sub_cfg = config.get("subclassifier", {})

    epochs = args.epochs or int(sub_cfg.get("epochs", 30))
    lr = args.lr or float(sub_cfg.get("lr", 1e-3))
    batch_size = args.batch_size or int(sub_cfg.get("batch_size", 8))
    seed = int(config.get("training", {}).get("seed", 42))

    # Stage 2 checkpoint resolution
    ft_cand = ROOT_DIR / config.get("finetune", {}).get("checkpoint_path", "model/checkpoints/stage2_finetuned.pt")
    last_cand = ROOT_DIR / "model/checkpoints/last.pt"
    stage2_ckpt_path = ft_cand if ft_cand.is_file() else last_cand

    save_ckpt_path = ROOT_DIR / (args.checkpoint_path or sub_cfg.get("checkpoint_path", "model/checkpoints/subclassifier_head.pt"))
    save_ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    # Set random seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    print("=" * 78)
    print("Stage 3 — Defect-Type Sub-Classifier Training & LOOCV Protocol")
    print("=" * 78)
    print(f"Device               : {device} ({dev_name})")
    print(f"Product Category     : {category}")
    print(f"Stage 2 Checkpoint   : {stage2_ckpt_path.name}")
    print(f"Epochs per Fold      : {epochs}")
    print(f"Learning Rate        : {lr:.1e} (batch size: {batch_size})")
    print(f"Output Head Ckpt     : {save_ckpt_path}")
    print("-" * 78)

    # -------------------------------------------------------------------------
    # 1. Build or Load Defect Crops
    # -------------------------------------------------------------------------
    manifest_data = build_subclassifier_crops(
        category=category,
        config=config,
        checkpoint_path=str(stage2_ckpt_path),
        force_rebuild=args.rebuild_crops,
    )

    records: List[Dict[str, Any]] = manifest_data["records"]
    class_to_idx: Dict[str, int] = manifest_data["class_to_idx"]
    idx_to_class: Dict[int, str] = {int(k): v for k, v in manifest_data["idx_to_class"].items()}
    num_classes = len(class_to_idx)
    class_names = [idx_to_class[i] for i in range(num_classes)]

    # Print actual defect counts
    type_counts = Counter([r["defect_type"] for r in records])
    print(f"\nSubclassifier Split Defect Distribution ({len(records)} total images):")
    for cname in class_names:
        cnt = type_counts.get(cname, 0)
        pct = (cnt / len(records)) * 100.0 if records else 0.0
        print(f"  • {cname:<15}: {cnt:>2} samples ({pct:>5.1f}%)")

    # Flag classes with sparse representation
    for cname, cnt in type_counts.items():
        if cnt < 5:
            print(f"  [NOTE] Class '{cname}' has only {cnt} samples; per-class metrics will be sensitive.")

    # -------------------------------------------------------------------------
    # 2. Initialize Shared Frozen Fusion Backbone
    # -------------------------------------------------------------------------
    print(f"\nInitializing frozen HierarchicalAdaptiveFusion from {stage2_ckpt_path.name}...")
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

    num_frozen = sum(p.numel() for p in fusion.parameters())
    print(f"✓ Frozen fusion backbone ready ({num_frozen:,} parameters, requires_grad=False).")

    train_transform, eval_transform = get_transforms()
    fusion_dim = getattr(fusion, "fusion_dim", 256)
    in_dim = 4 * fusion_dim

    # -------------------------------------------------------------------------
    # 3. Leave-One-Out Cross-Validation (LOOCV)
    # -------------------------------------------------------------------------
    num_samples = len(records)
    print(f"\nBeginning Leave-One-Out Cross-Validation ({num_samples} folds)...")
    print("-" * 78)
    print(f"{'Fold':<8} | {'Held-out Sample':<20} | {'True Class':<15} | {'Predicted Class':<15} | {'Match'}")
    print("-" * 78)

    y_true: List[int] = []
    y_pred: List[int] = []
    prediction_records: List[Dict[str, Any]] = []

    start_loocv_time = time.time()

    for fold in range(num_samples):
        # 1. Partition into 24 training crops and 1 held-out test crop
        train_records = [r for i, r in enumerate(records) if i != fold]
        val_record = records[fold]

        train_ds = CropsDataset(train_records, transform=train_transform)
        val_ds = CropsDataset([val_record], transform=eval_transform)

        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            drop_last=False,
            pin_memory=torch.cuda.is_available(),
        )

        # 2. Instantiate fresh head for this fold
        head = SubClassifierHead(
            in_dim=in_dim,
            hidden_dim=256,
            num_classes=num_classes,
            dropout=0.2,
        ).to(device)

        optimizer = AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()

        # 3. Train fold head
        train_single_head(
            head=head,
            fusion=fusion,
            train_loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            epochs=epochs,
        )

        # 4. Predict on held-out crop
        val_sample = val_ds[0]
        pred_label, probs = evaluate_single_sample(head, fusion, val_sample, device)
        true_label = val_sample["label"]

        y_true.append(true_label)
        y_pred.append(pred_label)

        stem = Path(val_record.get("original_image_path", val_record["crop_path"])).stem
        true_cname = idx_to_class[true_label]
        pred_cname = idx_to_class[pred_label]
        is_match = (true_label == pred_label)
        match_str = "✓" if is_match else "✗ (MISCLASS)"

        print(f"Fold {fold+1:>02d}/{num_samples:>02d} | {stem:<20} | {true_cname:<15} | {pred_cname:<15} | {match_str}")

        prediction_records.append({
            "fold": fold + 1,
            "sample_stem": stem,
            "true_class": true_cname,
            "predicted_class": pred_cname,
            "is_correct": is_match,
            "probabilities": {idx_to_class[c]: float(probs[c]) for c in range(num_classes)},
        })

    loocv_elapsed = time.time() - start_loocv_time
    print("-" * 78)
    print(f"LOOCV completed in {loocv_elapsed:.1f}s.")

    # -------------------------------------------------------------------------
    # 4. Compute and Print Aggregated Metrics
    # -------------------------------------------------------------------------
    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)

    overall_acc = float((y_true_arr == y_pred_arr).mean())
    conf_matrix = confusion_matrix(y_true_arr, y_pred_arr, labels=list(range(num_classes)))
    report_dict = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=list(range(num_classes)),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=list(range(num_classes)),
        target_names=class_names,
        zero_division=0,
    )

    print("\n" + "=" * 78)
    print("LOOCV SUB-CLASSIFIER EVALUATION REPORT")
    print("=" * 78)
    print(f"Overall Accuracy: {overall_acc*100:.2f}% ({int((y_true_arr == y_pred_arr).sum())}/{num_samples} correct)\n")

    print("Confusion Matrix:")
    print_confusion_matrix_table(conf_matrix, class_names)
    print("\nClassification Report (Aggregated LOOCV):")
    print(report_text)
    print("=" * 78)

    # -------------------------------------------------------------------------
    # 5. Train Final Production Head on All 25 Crops
    # -------------------------------------------------------------------------
    print(f"\nTraining final production SubClassifierHead on all {num_samples} samples ({epochs} epochs)...")
    full_ds = CropsDataset(records, transform=train_transform)
    full_loader = DataLoader(
        full_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        pin_memory=torch.cuda.is_available(),
    )

    final_head = SubClassifierHead(
        in_dim=in_dim,
        hidden_dim=256,
        num_classes=num_classes,
        dropout=0.2,
    ).to(device)

    final_optimizer = AdamW(final_head.parameters(), lr=lr, weight_decay=1e-4)
    final_criterion = nn.CrossEntropyLoss()

    train_single_head(
        head=final_head,
        fusion=fusion,
        train_loader=full_loader,
        optimizer=final_optimizer,
        criterion=final_criterion,
        device=device,
        epochs=epochs,
    )

    # Save final head checkpoint with metadata pointer to stage2 checkpoint
    torch.save({
        "head_state_dict": final_head.state_dict(),
        "in_dim": in_dim,
        "hidden_dim": 256,
        "num_classes": num_classes,
        "class_to_idx": class_to_idx,
        "idx_to_class": idx_to_class,
        "category": category,
        "stage2_checkpoint": str(Path(stage2_ckpt_path).name),
        "config": config,
        "loocv_results": {
            "accuracy": overall_acc,
            "confusion_matrix": conf_matrix.tolist(),
            "classification_report": report_dict,
            "prediction_records": prediction_records,
        },
    }, save_ckpt_path)

    print(f"✓ Production subclassifier head saved to: {save_ckpt_path}")
    print(f"  • Head parameters: {sum(p.numel() for p in final_head.parameters()):,}")
    print(f"  • Base Stage 2 reference: {Path(stage2_ckpt_path).name}")
    print("=" * 78)


if __name__ == "__main__":
    main()
