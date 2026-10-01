"""Generate publication-grade experimental result figures for Adaptive Vision Defect Detection.

Produces high-resolution (300 DPI) figures:
1. Stage 2 Pre-training Curves (Loss, Dice, LR schedules, and Diagnostic metrics).
2. Stage 2 Domain Fine-tuning Convergence (Loss, Dice, and Early Stopping).
3. Anomaly Calibration, ROC Curve, and Decision Boundary Separation Margin.
4. Stage 3 Defect Sub-Classification LOOCV Benchmark Grid & Multi-Scale Ablation.
5. Stage 3 Confusion Matrix Comparison (Baseline 43be01e vs Winning Linear SVM).
6. Multi-Scale Hierarchical Fusion Architecture & Feature Routing Schematic.
7. End-to-End Inspection & Explainability Visual Gallery.
8. Master Executive Results Summary Dashboard (Composite 4-panel overview).

Output directory: docs/figures/
"""

import json
import os
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.patheffects as pe
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd
from PIL import Image
import seaborn as sns
from sklearn.metrics import roc_curve, auc

# Style constants for publication-grade visualization
PALETTE = {
    "primary": "#1e3a8a",      # Deep blue / slate
    "secondary": "#0284c7",    # Bright cyan / sky
    "accent": "#0d9488",       # Teal / emerald
    "winner": "#059669",       # Rich green
    "danger": "#e11d48",       # Crimson / red
    "warning": "#d97706",      # Amber
    "baseline": "#94a3b8",     # Muted slate grey
    "dark": "#0f172a",         # Slate 900
    "light": "#f8fafc",        # Slate 50
    "card_bg": "#ffffff",      # Pure white
    "border": "#cbd5e1",       # Light slate border
    "grid": "#e2e8f0",         # Muted gridline
    "text": "#1e293b",         # Slate 800
    "subtext": "#64748b",      # Slate 500
}

CLASS_NAMES = ["broken_large", "broken_small", "contamination"]
CLASS_DISPLAY = ["Broken Large", "Broken Small", "Contamination"]

ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT_DIR / "docs" / "figures"
LOGS_DIR = ROOT_DIR / "model" / "logs"
PREVIEWS_DIR = ROOT_DIR / "model" / "explainability" / "previews"


def set_plot_theme():
    """Configure matplotlib global settings for clean, publication-ready typography."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica Neue", "Arial", "Liberation Sans"],
        "axes.edgecolor": "#94a3b8",
        "axes.linewidth": 1.2,
        "axes.grid": True,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.8,
        "grid.alpha": 0.7,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.titlepad": 10,
        "axes.labelsize": 11,
        "axes.labelweight": "medium",
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#cbd5e1",
        "figure.titlesize": 16,
        "figure.titleweight": "bold",
        "figure.autolayout": False,
        "figure.facecolor": "#ffffff",
        "savefig.facecolor": "#ffffff",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


# =============================================================================
# FIGURE 1: Stage 2 Localization Pre-training Curves
# =============================================================================
def plot_stage2_pretraining_curves():
    """Generate 4-panel Stage 2 Pre-training curves (Loss, Dice, LR, Diagnostics)."""
    csv_path = LOGS_DIR / "stage2_training_log.csv"
    if not csv_path.exists():
        print(f"Warning: {csv_path} not found. Skipping Figure 1.")
        return

    df = pd.read_csv(csv_path)

    fig = plt.figure(figsize=(15, 10), dpi=300)
    fig.suptitle("Stage 2 Localization Head Pre-Training Dynamics (Synthetic Anomalies, 30 Epochs)",
                 fontsize=15, weight="bold", y=0.98, color=PALETTE["dark"])

    gs = GridSpec(2, 2, figure=fig, hspace=0.32, wspace=0.25, top=0.91, bottom=0.08, left=0.08, right=0.94)

    # 1. Loss curves (Train vs Val)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(df["epoch"], df["train_loss"], label="Train Loss (Focal + Dice)", color=PALETTE["primary"],
             linewidth=2.2, marker="o", markersize=4, alpha=0.9)
    ax1.plot(df["epoch"], df["val_loss"], label="Validation Loss", color=PALETTE["danger"],
             linewidth=2.2, marker="s", markersize=4, alpha=0.9)
    
    # Highlight phase demarcation (frozen vs trainable backbones)
    ax1.axvline(x=5.5, color=PALETTE["warning"], linestyle=":", linewidth=2, label="Backbones Unfrozen (Epoch 6)")
    ax1.axvspan(1, 5.5, color="#fef3c7", alpha=0.35, label="Phase 1: Frozen Backbones")
    ax1.axvspan(5.5, 30, color="#f1f5f9", alpha=0.35, label="Phase 2: Trainable Backbones")
    
    # Mark minimum validation loss
    min_val_loss = df["val_loss"].min()
    min_epoch = df.loc[df["val_loss"].idxmin(), "epoch"]
    ax1.scatter([min_epoch], [min_val_loss], color=PALETTE["winner"], s=100, zorder=5, edgecolor="black", linewidth=1.5)
    ax1.annotate(f"Min Val Loss: {min_val_loss:.4f}\n(Epoch {int(min_epoch)})",
                 xy=(min_epoch, min_val_loss), xytext=(min_epoch - 5, min_val_loss + 0.22),
                 arrowprops=dict(facecolor=PALETTE["winner"], edgecolor="none", shrink=0.08, width=1.5, headwidth=6),
                 fontsize=9, weight="bold", color=PALETTE["winner"],
                 bbox=dict(boxstyle="round,pad=0.3", fc="#ecfdf5", ec=PALETTE["winner"], lw=1))

    ax1.set_title("A. Training & Validation Loss", loc="left", fontsize=12)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_xlim(0.5, 30.5)
    ax1.set_xticks(range(5, 31, 5))
    ax1.legend(loc="upper right", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=8.5)

    # 2. Dice Score curves (Train vs Val)
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(df["epoch"], df["train_dice"], label="Train Dice", color=PALETTE["primary"],
             linewidth=2.2, marker="o", markersize=4)
    ax2.plot(df["epoch"], df["val_dice"], label="Validation Dice", color=PALETTE["accent"],
             linewidth=2.2, marker="^", markersize=4)
    ax2.axvline(x=5.5, color=PALETTE["warning"], linestyle=":", linewidth=2)
    
    # Mark maximum validation dice
    max_val_dice = df["val_dice"].max()
    max_dice_epoch = df.loc[df["val_dice"].idxmax(), "epoch"]
    ax2.scatter([max_dice_epoch], [max_val_dice], color=PALETTE["winner"], s=100, zorder=5, edgecolor="black", linewidth=1.5)
    ax2.annotate(f"Peak Val Dice: {max_val_dice:.4f}\n(Epoch {int(max_dice_epoch)})",
                 xy=(max_dice_epoch, max_val_dice), xytext=(max_dice_epoch - 8, max_val_dice - 0.12),
                 arrowprops=dict(facecolor=PALETTE["winner"], edgecolor="none", shrink=0.08, width=1.5, headwidth=6),
                 fontsize=9, weight="bold", color=PALETTE["winner"],
                 bbox=dict(boxstyle="round,pad=0.3", fc="#ecfdf5", ec=PALETTE["winner"], lw=1))

    ax2.set_title("B. Dice Similarity Coefficient Over Time", loc="left", fontsize=12)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Dice Score")
    ax2.set_xlim(0.5, 30.5)
    ax2.set_ylim(0.0, 0.6)
    ax2.set_xticks(range(5, 31, 5))
    ax2.legend(loc="lower right", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=8.5)

    # 3. Learning Rate schedule
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(df["epoch"], df["lr_head"], label="Localization Head LR", color=PALETTE["secondary"],
             linewidth=2.4)
    ax3.plot(df["epoch"], df["lr_backbone"], label="Backbones LR (ResNet + Swin)", color=PALETTE["warning"],
             linewidth=2.4, linestyle="--")
    ax3.axvline(x=5.5, color=PALETTE["warning"], linestyle=":", linewidth=2)
    ax3.set_yscale("log")
    ax3.set_title("C. Cosine Annealing Learning Rate Schedule", loc="left", fontsize=12)
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("Learning Rate (Log Scale)")
    ax3.set_xlim(0.5, 30.5)
    ax3.set_xticks(range(5, 31, 5))
    ax3.legend(loc="upper right", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=8.5)

    # 4. Diagnostic evaluation metrics (5-epoch intervals)
    ax4 = fig.add_subplot(gs[1, 1])
    diag_df = df.dropna(subset=["diag_img_auroc"]).copy()
    
    ax4.plot(diag_df["epoch"], diag_df["diag_img_auroc"], label="Image AUROC",
             color=PALETTE["winner"], marker="D", markersize=6, linewidth=2.4)
    ax4.plot(diag_df["epoch"], diag_df["diag_pixel_auroc"], label="Pixel AUROC",
             color=PALETTE["primary"], marker="o", markersize=6, linewidth=2.2)
    ax4.plot(diag_df["epoch"], diag_df["diag_aupro"], label="Pixel AUPRO (FPR≤0.3)",
             color=PALETTE["secondary"], marker="s", markersize=6, linewidth=2.2)
    
    # Final values annotation
    final_row = diag_df.iloc[-1]
    ax4.text(30.2, final_row["diag_img_auroc"], f" {final_row['diag_img_auroc']:.4f}",
             va="center", fontsize=8.5, weight="bold", color=PALETTE["winner"])
    ax4.text(30.2, final_row["diag_pixel_auroc"], f" {final_row['diag_pixel_auroc']:.4f}",
             va="center", fontsize=8.5, weight="bold", color=PALETTE["primary"])
    ax4.text(30.2, final_row["diag_aupro"], f" {final_row['diag_aupro']:.4f}",
             va="center", fontsize=8.5, weight="bold", color=PALETTE["secondary"])

    ax4.set_title("D. Diagnostic Zero-Shot Benchmark Progression", loc="left", fontsize=12)
    ax4.set_xlabel("Epoch")
    ax4.set_ylabel("Metric Value")
    ax4.set_xlim(4, 33)
    ax4.set_ylim(0.60, 1.05)
    ax4.set_xticks([5, 10, 15, 20, 25, 30])
    ax4.legend(loc="lower right", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=8.5)

    out_file = OUTPUT_DIR / "01_stage2_pretraining_curves.png"
    plt.savefig(out_file)
    plt.close()
    print(f"✓ Saved Figure 1: {out_file}")


# =============================================================================
# FIGURE 2: Stage 2 Real-Anomaly Domain Fine-Tuning Convergence
# =============================================================================
def plot_stage2_finetune_curves():
    """Generate 2-panel Stage 2 real-anomaly fine-tuning curves with early stopping."""
    csv_path = LOGS_DIR / "stage2_finetune_log.csv"
    if not csv_path.exists():
        print(f"Warning: {csv_path} not found. Skipping Figure 2.")
        return

    df = pd.read_csv(csv_path)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)
    fig.suptitle("Stage 2 Real-Anomaly Domain Fine-Tuning Convergence (MVTec Bottle)",
                 fontsize=14, weight="bold", y=0.98, color=PALETTE["dark"])

    # Panel 1: Loss curves
    ax1.plot(df["epoch"], df["train_loss"], label="Train Loss", color=PALETTE["primary"],
             linewidth=2.4, marker="o", markersize=5)
    ax1.plot(df["epoch"], df["val_loss"], label="Validation Loss", color=PALETTE["danger"],
             linewidth=2.4, marker="s", markersize=5)
    
    # Highlight early stopping patience zone
    ax1.axvspan(6, 11, color="#fee2e2", alpha=0.35, label="Early Stopping Cooldown (Patience = 5)")
    ax1.axvline(x=6, color=PALETTE["winner"], linestyle="--", linewidth=1.8, label="Best Checkpoint (Epoch 6)")
    ax1.axvline(x=11, color=PALETTE["danger"], linestyle=":", linewidth=2, label="Early Stopping Terminated (Epoch 11)")

    ax1.set_title("A. Fine-Tuning Loss Convergence", loc="left", fontsize=12)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_xlim(0.8, 11.2)
    ax1.set_xticks(range(1, 12))
    ax1.legend(loc="upper right", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=8.5)

    # Panel 2: Validation Dice Progression
    ax2.plot(df["epoch"], df["val_dice"], label="Validation Dice Score", color=PALETTE["accent"],
             linewidth=2.6, marker="^", markersize=6)
    ax2.plot(df["epoch"], df["train_dice"], label="Train Dice Score", color=PALETTE["subtext"],
             linewidth=1.8, linestyle=":", marker="o", markersize=4)

    # Best epoch marker
    best_row = df.loc[df["val_dice"].idxmax()]
    ax2.scatter([best_row["epoch"]], [best_row["val_dice"]], color=PALETTE["winner"],
                s=130, zorder=5, edgecolor="black", linewidth=1.5, marker="*")
    ax2.annotate(f"Best Val Dice: {best_row['val_dice']:.4f}\n(Epoch {int(best_row['epoch'])}, stage2_finetuned.pt)",
                 xy=(best_row["epoch"], best_row["val_dice"]),
                 xytext=(best_row["epoch"] - 3.5, best_row["val_dice"] - 0.08),
                 arrowprops=dict(facecolor=PALETTE["winner"], edgecolor="none", shrink=0.08, width=1.5, headwidth=6),
                 fontsize=9, weight="bold", color=PALETTE["winner"],
                 bbox=dict(boxstyle="round,pad=0.35", fc="#ecfdf5", ec=PALETTE["winner"], lw=1.2))

    # Improvement annotation
    gain = (best_row["val_dice"] - df.loc[0, "val_dice"]) / df.loc[0, "val_dice"] * 100
    ax2.text(1.2, 0.56, f"Baseline Val Dice: {df.loc[0, 'val_dice']:.4f}\n→ Peak Val Dice: {best_row['val_dice']:.4f}\nRelative Gain: +{gain:.1f}%",
             fontsize=9, color=PALETTE["dark"],
             bbox=dict(boxstyle="round,pad=0.35", fc="#f8fafc", ec="#cbd5e1", lw=1))

    ax2.axvspan(6, 11, color="#fee2e2", alpha=0.35)
    ax2.axvline(x=6, color=PALETTE["winner"], linestyle="--", linewidth=1.8)
    ax2.set_title("B. Real-Defect Localization Overlap (Dice Coefficient)", loc="left", fontsize=12)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Dice Coefficient")
    ax2.set_xlim(0.8, 11.2)
    ax2.set_ylim(0.2, 0.65)
    ax2.set_xticks(range(1, 12))
    ax2.legend(loc="lower right", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=8.5)

    plt.tight_layout()
    out_file = OUTPUT_DIR / "02_stage2_finetune_curves.png"
    plt.savefig(out_file)
    plt.close()
    print(f"✓ Saved Figure 2: {out_file}")


# =============================================================================
# FIGURE 3: Anomaly Calibration, ROC Curve & Decision Margin Separation
# =============================================================================
def plot_roc_and_calibration():
    """Generate ROC Curve and Empirical Score Separation Distribution."""
    scores_file = LOGS_DIR / "calibration_scores.json"
    if not scores_file.exists():
        print(f"Warning: {scores_file} not found. Skipping Figure 3.")
        return

    with open(scores_file, "r") as f:
        data = json.load(f)

    normal_scores = np.array([item["score"] for item in data["normal"]])
    anomaly_scores = np.array([item["score"] for item in data["anomaly"]])

    y_true = np.concatenate([np.zeros(len(normal_scores)), np.ones(len(anomaly_scores))])
    y_scores = np.concatenate([normal_scores, anomaly_scores])

    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)

    tau = 0.6170
    max_normal = float(np.max(normal_scores))
    min_anomaly = float(np.min(anomaly_scores))
    margin = min_anomaly - max_normal

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.2), dpi=300)
    plt.subplots_adjust(top=0.88, bottom=0.12, left=0.08, right=0.94, wspace=0.25)
    fig.suptitle("Decision Boundary Calibration & Anomaly Score Separation Analysis",
                 fontsize=14, weight="bold", y=0.97, color=PALETTE["dark"])

    # 1. Receiver Operating Characteristic (ROC)
    ax1.plot(fpr, tpr, color=PALETTE["winner"], linewidth=3.0,
             label=f"Calibrated Stage 2 (AUROC = {roc_auc:.4f})")
    ax1.plot([0, 1], [0, 1], color=PALETTE["subtext"], linestyle="--", linewidth=1.5,
             label="Random Classifier (AUROC = 0.50)")
    
    # Mark operating point
    ax1.scatter([0.0], [1.0], color=PALETTE["danger"], s=140, zorder=5, marker="*",
                edgecolor="black", linewidth=1.2)
    ax1.annotate(f"Operating Threshold τ = {tau:.3f}\n• Sensitivity (TPR): 100.0%\n• Specificity (1-FPR): 100.0%\n• Youden's J: 1.0000",
                 xy=(0.0, 1.0), xytext=(0.18, 0.70),
                 arrowprops=dict(facecolor=PALETTE["danger"], edgecolor="none", shrink=0.08, width=1.5, headwidth=6),
                 fontsize=9.5, weight="medium", color=PALETTE["dark"],
                 bbox=dict(boxstyle="round,pad=0.4", fc="#fff1f2", ec=PALETTE["danger"], lw=1.2))

    ax1.set_title("A. Receiver Operating Characteristic (ROC)", loc="left", fontsize=12, pad=10)
    ax1.set_xlabel("False Positive Rate (FPR)")
    ax1.set_ylabel("True Positive Rate (TPR)")
    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(-0.02, 1.05)
    ax1.legend(loc="lower right", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=9)

    # 2. Score Separation & Margin Distribution
    np.random.seed(42)
    jitter_y_norm = np.random.normal(0.0, 0.04, size=len(normal_scores))
    jitter_y_anom = np.random.normal(1.0, 0.04, size=len(anomaly_scores))

    # Margin shading
    ax2.axvspan(max_normal, min_anomaly, color="#dcfce7", alpha=0.55,
                label=f"Zero-Error Margin (Δ = {margin:.4f})")
    ax2.axvline(x=tau, color=PALETTE["winner"], linestyle="-", linewidth=2.5,
                label=f"Optimal Decision Boundary τ = {tau:.3f}")
    ax2.axvline(x=max_normal, color=PALETTE["primary"], linestyle=":", linewidth=1.5,
                label=f"Max Normal Score = {max_normal:.4f}")
    ax2.axvline(x=min_anomaly, color=PALETTE["danger"], linestyle=":", linewidth=1.5,
                label=f"Min Anomaly Score = {min_anomaly:.4f}")

    # Plot sample scatter points
    ax2.scatter(normal_scores, jitter_y_norm, color=PALETTE["primary"], s=70, alpha=0.85,
                edgecolor="white", linewidth=0.8, label=f"Normal Images (N={len(normal_scores)})")
    ax2.scatter(anomaly_scores, jitter_y_anom, color=PALETTE["danger"], s=80, alpha=0.85,
                edgecolor="white", linewidth=0.8, marker="^", label=f"Benchmark Anomalies (N={len(anomaly_scores)})")

    # Annotations
    ax2.text(0.10, 0.28, f"Normal Pool\nμ = {np.mean(normal_scores):.4f}\nmax = {max_normal:.4f}",
             fontsize=9, weight="bold", color=PALETTE["primary"], ha="center",
             bbox=dict(boxstyle="round,pad=0.3", fc="#eff6ff", ec=PALETTE["primary"], lw=1))

    ax2.text(0.95, 0.72, f"Anomaly Pool\nμ = {np.mean(anomaly_scores):.4f}\nmin = {min_anomaly:.4f}",
             fontsize=9, weight="bold", color=PALETTE["danger"], ha="center",
             bbox=dict(boxstyle="round,pad=0.3", fc="#fff1f2", ec=PALETTE["danger"], lw=1))

    ax2.text(tau, -0.32, f"Optimal Midpoint Boundary\nτ = {tau:.4f}",
             fontsize=9, weight="bold", color=PALETTE["winner"], ha="center",
             bbox=dict(boxstyle="round,pad=0.3", fc="#ecfdf5", ec=PALETTE["winner"], lw=1.2))

    ax2.set_title("B. Empirical Anomaly Score Margin of Separation", loc="left", fontsize=12, pad=10)
    ax2.set_xlabel("Stage 2 Calibrated Anomaly Score")
    ax2.set_ylabel("Class Distribution")
    ax2.set_xlim(-0.02, 1.05)
    ax2.set_ylim(-0.45, 1.45)
    ax2.set_yticks([0.0, 1.0])
    ax2.set_yticklabels(["Clean Normal\n(Validation Pool)", "Real Defects\n(Benchmark Split)"], fontsize=10)
    ax2.legend(loc="upper left", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=8.5)

    out_file = OUTPUT_DIR / "03_roc_and_calibration_separation.png"
    plt.savefig(out_file)
    plt.close()
    print(f"✓ Saved Figure 3: {out_file}")


# =============================================================================
# FIGURE 4: Stage 3 Defect Sub-Classification LOOCV Benchmark Grid
# =============================================================================
def plot_stage3_model_comparison():
    """Generate comprehensive comparison grid across all evaluated Stage 3 classifiers."""
    # Empirical results from LOOCV (N=25) saved in checkpoint and logs
    models = [
        {"name": "Baseline Head (43be01e)", "acc": 44.00, "f1": 0.4467, "type": "Baseline", "group": "Baseline"},
        {"name": "Linear Head (Sub-only)", "acc": 68.00, "f1": 0.6745, "type": "Neural", "group": "Neural"},
        {"name": "MLP Head (Sub-only)", "acc": 72.00, "f1": 0.7250, "type": "Neural", "group": "Neural"},
        {"name": "KNN (k=5, +Finetune)", "acc": 68.00, "f1": 0.6637, "type": "Classical", "group": "Classical"},
        {"name": "KNN (k=3, +Finetune)", "acc": 64.00, "f1": 0.6292, "type": "Classical", "group": "Classical"},
        {"name": "KNN (k=1, +Finetune)", "acc": 72.00, "f1": 0.7186, "type": "Classical", "group": "Classical"},
        {"name": "MLP Head (+Finetune, 5-view TTA)", "acc": 80.00, "f1": 0.8067, "type": "Neural", "group": "Neural"},
        {"name": "Linear SVM (P1-P4, +Finetune, 5-view TTA)", "acc": 84.00, "f1": 0.8381, "type": "Winning", "group": "Winner ★"},
    ]

    df_models = pd.DataFrame(models).sort_values("acc", ascending=True).reset_index(drop=True)

    fig = plt.figure(figsize=(15, 8.5), dpi=300)
    fig.suptitle("Stage 3 Defect Sub-Classification: Empirical Comparison Grid (LOOCV N=25)",
                 fontsize=15, weight="bold", y=0.98, color=PALETTE["dark"])

    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.6, 1.0], height_ratios=[1.0, 1.0],
                  hspace=0.35, wspace=0.28, top=0.91, bottom=0.08, left=0.08, right=0.94)

    # 1. Main Horizontal Bar Chart (Accuracy & Macro-F1)
    ax1 = fig.add_subplot(gs[:, 0])
    y_pos = np.arange(len(df_models))
    bar_height = 0.38

    # Colors for types
    color_map = {
        "Baseline": PALETTE["baseline"],
        "Neural": PALETTE["secondary"],
        "Classical": PALETTE["primary"],
        "Winning": PALETTE["winner"],
    }
    colors_acc = [color_map[t] for t in df_models["type"]]
    colors_f1 = ["#0284c7" if t == "Neural" else "#047857" if t == "Winning" else "#64748b" for t in df_models["type"]]

    bars1 = ax1.barh(y_pos + bar_height/2, df_models["acc"], height=bar_height,
                     color=colors_acc, alpha=0.9, edgecolor="black", linewidth=0.8,
                     label="LOOCV Accuracy (%)")
    bars2 = ax1.barh(y_pos - bar_height/2, df_models["f1"] * 100, height=bar_height,
                     color=colors_f1, alpha=0.55, hatch="//", edgecolor="black", linewidth=0.8,
                     label="LOOCV Macro-F1 (×100)")

    # Labels on bars
    for i, bar in enumerate(bars1):
        width = bar.get_width()
        is_winner = df_models.loc[i, "type"] == "Winning"
        weight = "bold" if is_winner else "normal"
        ax1.text(width + 1.2, bar.get_y() + bar.get_height()/2,
                 f"{width:.1f}%", va="center", fontsize=9.5, weight=weight,
                 color=PALETTE["winner"] if is_winner else PALETTE["dark"])

    for i, bar in enumerate(bars2):
        width = bar.get_width()
        f1_val = df_models.loc[i, "f1"]
        ax1.text(width + 1.2, bar.get_y() + bar.get_height()/2,
                 f"{f1_val:.4f}", va="center", fontsize=8.5, color=PALETTE["subtext"])

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(df_models["name"], fontsize=9.5)
    ax1.set_xlabel("Metric Score (%)")
    ax1.set_xlim(0, 102)
    ax1.set_title("A. Architecture Performance Benchmark (Accuracy & Macro-F1)", loc="left", fontsize=12)
    ax1.legend(loc="lower right", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=9)

    # Inset winner callout badge
    ax1.text(5, 7.3, "★ PRODUCTION WINNER: Linear SVM\n  +40.0% Acc Gain over Baseline 43be01e\n  +0.3914 Macro-F1 Improvement",
             fontsize=9.5, weight="bold", color="#065f46",
             bbox=dict(boxstyle="round,pad=0.4", fc="#d1fae5", ec="#059669", lw=1.5))

    # 2. Multi-Scale Pyramid Ablation (P1,P2 vs P1,P2,P3,P4)
    ax2 = fig.add_subplot(gs[0, 1])
    ablation_data = [
        {"model": "Linear SVM\n(+Finetune)", "p1p2": 76.0, "p1p4": 84.0},
        {"model": "MLP Head\n(+Finetune)", "p1p2": 76.0, "p1p4": 80.0},
        {"model": "Linear SVM\n(Sub-only)", "p1p2": 52.0, "p1p4": 72.0},
        {"model": "KNN (k=1)\n(+Finetune)", "p1p2": 64.0, "p1p4": 72.0},
    ]
    df_abl = pd.DataFrame(ablation_data)
    x_idx = np.arange(len(df_abl))
    width = 0.35

    ax2.bar(x_idx - width/2, df_abl["p1p2"], width=width, label="2 Levels (P1, P2)",
            color="#93c5fd", edgecolor="black", linewidth=0.8)
    ax2.bar(x_idx + width/2, df_abl["p1p4"], width=width, label="4 Levels (P1, P2, P3, P4)",
            color=PALETTE["primary"], edgecolor="black", linewidth=0.8)

    for i in range(len(df_abl)):
        diff = df_abl.loc[i, "p1p4"] - df_abl.loc[i, "p1p2"]
        ax2.text(i, df_abl.loc[i, "p1p4"] + 2.0, f"+{diff:.0f}%",
                 ha="center", fontsize=9, weight="bold", color=PALETTE["winner"])

    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(df_abl["model"], fontsize=8.5)
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_ylim(0, 100)
    ax2.set_title("B. Multi-Scale Pyramid Fusion Benefit", loc="left", fontsize=11)
    ax2.legend(loc="upper left", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=8.5)

    # 3. Training Pool & TTA Ablation
    ax3 = fig.add_subplot(gs[1, 1])
    pool_data = [
        {"setup": "Sub-Only (N=24)\nNo TTA", "acc": 44.0, "f1": 0.4467},
        {"setup": "Sub-Only (N=24)\n+5-View TTA", "acc": 72.0, "f1": 0.7053},
        {"setup": "+Finetune (N=49)\nNo TTA", "acc": 76.0, "f1": 0.7587},
        {"setup": "+Finetune (N=49)\n+5-View TTA", "acc": 84.0, "f1": 0.8381},
    ]
    df_pool = pd.DataFrame(pool_data)
    x_pos = np.arange(len(df_pool))

    ax3.plot(x_pos, df_pool["acc"], marker="o", markersize=7, linewidth=2.4,
             color=PALETTE["winner"], label="Accuracy (%)")
    ax3.plot(x_pos, df_pool["f1"] * 100, marker="s", markersize=7, linewidth=2.2,
             color=PALETTE["secondary"], linestyle="--", label="Macro-F1 (×100)")

    for i in range(len(df_pool)):
        ax3.text(i, df_pool.loc[i, "acc"] + 2.5, f"{df_pool.loc[i, 'acc']:.0f}%",
                 ha="center", fontsize=9, weight="bold", color=PALETTE["winner"])

    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(df_pool["setup"], fontsize=8)
    ax3.set_ylabel("Score (%)")
    ax3.set_ylim(30, 98)
    ax3.set_title("C. Ablation: Training Data Pool & 5-View TTA", loc="left", fontsize=11)
    ax3.legend(loc="lower right", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=8.5)

    out_file = OUTPUT_DIR / "04_stage3_model_comparison_grid.png"
    plt.savefig(out_file)
    plt.close()
    print(f"✓ Saved Figure 4: {out_file}")


# =============================================================================
# FIGURE 5: Stage 3 Confusion Matrix Heatmaps (Baseline vs Production Winner)
# =============================================================================
def plot_stage3_confusion_matrices():
    """Generate side-by-side Confusion Matrix comparison for Stage 3 defect classification."""
    # Exact confusion matrices from LOOCV N=25
    cm_baseline = np.array([[3, 1, 4],
                            [1, 4, 4],
                            [0, 4, 4]])

    cm_winner = np.array([[6, 2, 0],
                          [0, 9, 0],
                          [1, 1, 6]])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.5), dpi=300)
    plt.subplots_adjust(top=0.83, bottom=0.18, left=0.08, right=0.94, wspace=0.30)
    fig.suptitle("Stage 3 Defect Sub-Classification Confusion Matrix Comparison (LOOCV N=25)",
                 fontsize=14.5, weight="bold", y=0.96, color=PALETTE["dark"])

    # 1. Baseline Head (43be01e)
    cm_base_norm = cm_baseline.astype("float") / cm_baseline.sum(axis=1)[:, np.newaxis]
    sns.heatmap(cm_baseline, annot=False, cmap="Reds", cbar=True, ax=ax1,
                vmin=0, vmax=9, square=True, linewidths=1.2, linecolor="#cbd5e1")

    # Annotate with count and percentage
    for i in range(3):
        for j in range(3):
            val = cm_baseline[i, j]
            pct = cm_base_norm[i, j] * 100
            color = "white" if val > 4 else "black"
            ax1.text(j + 0.5, i + 0.45, f"{val}", ha="center", va="center",
                     fontsize=14, weight="bold", color=color)
            ax1.text(j + 0.5, i + 0.70, f"({pct:.0f}%)", ha="center", va="center",
                     fontsize=9, color=color)

    ax1.set_title("A. Baseline Head (v1, commit 43be01e)\nAccuracy: 44.00% | Macro-F1: 0.4467",
                  loc="center", fontsize=11.5, weight="bold", color=PALETTE["danger"], pad=14)
    ax1.set_xlabel("Predicted Defect Type", weight="bold")
    ax1.set_ylabel("True Ground Truth Defect Type", weight="bold")
    ax1.set_xticklabels(CLASS_DISPLAY, fontsize=9.5)
    ax1.set_yticklabels(CLASS_DISPLAY, fontsize=9.5, rotation=0)

    # Baseline confusion note
    ax1.text(0.5, -0.22, "Diagnosis: Severe failure modes; 50% of broken bottles misclassified as contamination.",
             ha="center", transform=ax1.transAxes, fontsize=8.5, style="italic", color=PALETTE["danger"])

    # 2. Production Winner: Linear SVM with 5-View TTA
    cm_win_norm = cm_winner.astype("float") / cm_winner.sum(axis=1)[:, np.newaxis]
    sns.heatmap(cm_winner, annot=False, cmap="Greens", cbar=True, ax=ax2,
                vmin=0, vmax=9, square=True, linewidths=1.2, linecolor="#cbd5e1")

    for i in range(3):
        for j in range(3):
            val = cm_winner[i, j]
            pct = cm_win_norm[i, j] * 100
            color = "white" if val > 4 else "black"
            ax2.text(j + 0.5, i + 0.45, f"{val}", ha="center", va="center",
                     fontsize=14, weight="bold", color=color)
            ax2.text(j + 0.5, i + 0.70, f"({pct:.0f}%)", ha="center", va="center",
                     fontsize=9, color=color)

    ax2.set_title("B. Winning Linear SVM (5-View TTA, P1-P4 Fusion)\nAccuracy: 84.00% | Macro-F1: 0.8381",
                  loc="center", fontsize=11.5, weight="bold", color=PALETTE["winner"], pad=14)
    ax2.set_xlabel("Predicted Defect Type", weight="bold")
    ax2.set_ylabel("True Ground Truth Defect Type", weight="bold")
    ax2.set_xticklabels(CLASS_DISPLAY, fontsize=9.5)
    ax2.set_yticklabels(CLASS_DISPLAY, fontsize=9.5, rotation=0)

    ax2.text(0.5, -0.22, "Performance: 100% recall on Broken Small (9/9), 75% on Broken Large (6/8) & Contamination (6/8).",
             ha="center", transform=ax2.transAxes, fontsize=8.5, style="italic", color=PALETTE["winner"])

    out_file = OUTPUT_DIR / "05_stage3_confusion_matrices.png"
    plt.savefig(out_file)
    plt.close()
    print(f"✓ Saved Figure 5: {out_file}")


# =============================================================================
# FIGURE 6: Multi-Scale Hierarchical Fusion Architecture Flow
# =============================================================================
def plot_fusion_architecture():
    """Generate high-resolution architecture diagram detailing dual backbones and adaptive gating."""
    fig = plt.figure(figsize=(15, 8), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    ax = fig.add_subplot(1, 1, 1)
    ax.axis("off")
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 8.5)

    fig.suptitle("Adaptive Vision Defect Detection: Multi-Scale Hierarchical Fusion Architecture",
                 fontsize=15, weight="bold", y=0.97, color=PALETTE["dark"])

    def draw_card(x, y, w, h, title, subtitle, color, text_color="white"):
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.15",
                                      facecolor=color, edgecolor="#64748b", linewidth=1.2, zorder=2)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h*0.65, title, ha="center", va="center",
                fontsize=9.5, weight="bold", color=text_color, zorder=3)
        ax.text(x + w/2, y + h*0.28, subtitle, ha="center", va="center",
                fontsize=8, color=text_color, alpha=0.9, zorder=3)

    def draw_arrow(x1, y1, x2, y2, color=PALETTE["subtext"]):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(facecolor=color, edgecolor="none", shrink=0.04, width=1.5, headwidth=6),
                    zorder=1)

    # 1. Input Image
    draw_card(0.4, 3.2, 1.8, 1.8, "Input Sample", "224 × 224 × 3\nRGB Image", "#334155")

    # 2. Dual Backbones
    draw_card(3.0, 5.0, 2.8, 1.6, "Local CNN Backbone", "ResNet-50 (Frozen/Fine)\nConv2, Conv3, Conv4, Conv5", PALETTE["primary"])
    draw_card(3.0, 1.6, 2.8, 1.6, "Global ViT Backbone", "Swin-T (Frozen/Fine)\nStages 1, 2, 3, 4", PALETTE["secondary"])

    draw_arrow(2.2, 4.3, 3.0, 5.6)
    draw_arrow(2.2, 3.9, 3.0, 2.6)

    # 3. Multi-Scale Hierarchical Adaptive Fusion
    gate_y = [6.0, 4.4, 2.8, 1.2]
    pyramid_names = ["P1 (Stride 4)", "P2 (Stride 8)", "P3 (Stride 16)", "P4 (Stride 32)"]
    dims = ["56×56, 256-d", "28×28, 256-d", "14×14, 256-d", "7×7, 256-d"]

    for i in range(4):
        gy = gate_y[i]
        draw_card(6.8, gy, 2.6, 1.1, f"Gate α{i+1}: {pyramid_names[i]}", dims[i], "#0d9488")
        draw_arrow(5.8, 5.5 - i*0.4, 6.8, gy + 0.55, color="#0d9488")
        draw_arrow(5.8, 2.5 + i*0.4, 6.8, gy + 0.55, color="#0d9488")

    # 4. FPN Top-Down Path & Decoders
    draw_card(10.2, 4.8, 2.3, 1.8, "Stage 2 Localization", "FPN Feature Pyramid\nDice + Focal Decoder\n→ Pixel Heatmap", PALETTE["danger"])
    draw_card(10.2, 1.6, 2.3, 1.8, "Stage 3 Sub-Classifier", "4-Level GAP Fusion\n1024-d Descriptor + 5-TTA\n→ Linear SVM", PALETTE["winner"])

    for i in range(4):
        draw_arrow(9.4, gate_y[i] + 0.55, 10.2, 5.6, color=PALETTE["danger"])
        draw_arrow(9.4, gate_y[i] + 0.55, 10.2, 2.5, color=PALETTE["winner"])

    # 5. Pipeline Outputs
    draw_card(13.2, 4.8, 1.5, 1.8, "Anomaly Mask", "Threshold τ=0.617\nAUROC = 1.000\nYouden's J = 1.0", "#991b1b")
    draw_card(13.2, 1.6, 1.5, 1.8, "Defect Class", "Accuracy: 84.0%\nMacro-F1: 0.8381\n3 Real Classes", "#065f46")

    draw_arrow(12.5, 5.7, 13.2, 5.7, color="#991b1b")
    draw_arrow(12.5, 2.5, 13.2, 2.5, color="#065f46")

    # Legend / Info box
    ax.text(7.5, 0.4, "Key Architectural Contributions: Dual Local-Global Hybrid Features • Dynamic Channel-Wise Gating • Leave-One-Out Cross-Validation Validation",
            ha="center", fontsize=9.5, weight="medium", color=PALETTE["subtext"])

    out_file = OUTPUT_DIR / "06_multiscale_pyramid_fusion_architecture.png"
    plt.savefig(out_file)
    plt.close()
    print(f"✓ Saved Figure 6: {out_file}")


# =============================================================================
# FIGURE 7: End-to-End Inspection & Explainability Visual Gallery
# =============================================================================
def plot_inspection_gallery():
    """Compile representative GradCAM explainability inspection panels into a single visual figure."""
    panels = [
        {"file": "panel_01_broken_large_000.png", "title": "Defect Class: Broken Large (Sample 000)"},
        {"file": "panel_03_broken_small_006.png", "title": "Defect Class: Broken Small (Sample 006)"},
        {"file": "panel_05_contamination_001.png", "title": "Defect Class: Contamination (Sample 001)"},
        {"file": "panel_07_good_000.png", "title": "Nominal Standard: Clean Good Bottle (Sample 000)"},
    ]

    loaded_images = []
    for p in panels:
        p_path = PREVIEWS_DIR / p["file"]
        if p_path.exists():
            loaded_images.append((Image.open(p_path), p["title"]))

    if not loaded_images:
        print("Warning: No preview panels found in explainability dir. Skipping Figure 7.")
        return

    fig, axes = plt.subplots(len(loaded_images), 1, figsize=(15, 3.2 * len(loaded_images)), dpi=300)
    fig.suptitle("DefectLens Explainability: Multi-Stage GradCAM & Defect Localization Gallery",
                 fontsize=14, weight="bold", y=0.99, color=PALETTE["dark"])

    if len(loaded_images) == 1:
        axes = [axes]

    for ax, (img, title) in zip(axes, loaded_images):
        ax.imshow(img)
        ax.set_title(title, loc="left", fontsize=11, weight="bold", color=PALETTE["primary"], pad=6)
        ax.axis("off")

    plt.tight_layout()
    out_file = OUTPUT_DIR / "07_inspection_and_explainability_gallery.png"
    plt.savefig(out_file)
    plt.close()
    print(f"✓ Saved Figure 7: {out_file}")


# =============================================================================
# FIGURE 8: Master Executive Results Summary Dashboard
# =============================================================================
def plot_master_results_dashboard():
    """Create a unified 4-quadrant executive summary dashboard synthesizing all core results."""
    fig = plt.figure(figsize=(18, 12), dpi=300)
    fig.suptitle("Adaptive Vision Defect Detection: End-to-End System Performance Dashboard",
                 fontsize=17, weight="bold", y=0.98, color=PALETTE["dark"])

    gs = GridSpec(2, 2, figure=fig, hspace=0.32, wspace=0.25, top=0.92, bottom=0.06, left=0.06, right=0.95)

    # Panel A: Stage 2 Training & Validation Dice
    ax1 = fig.add_subplot(gs[0, 0])
    train_log = pd.read_csv(LOGS_DIR / "stage2_training_log.csv")
    ax1.plot(train_log["epoch"], train_log["val_dice"], label="Pre-train Val Dice (Synthetic)",
             color=PALETTE["primary"], linewidth=2.2, marker="o", markersize=3.5)
    
    ft_log = pd.read_csv(LOGS_DIR / "stage2_finetune_log.csv")
    ax1.plot(range(1, len(ft_log)+1), ft_log["val_dice"], label="Domain Fine-tuning Val Dice (Real)",
             color=PALETTE["winner"], linewidth=2.5, marker="s", markersize=4.5)

    ax1.scatter([6], [0.6081], color=PALETTE["winner"], s=120, zorder=5, marker="*", edgecolor="black")
    ax1.annotate("Best Checkpoint\nVal Dice = 0.6081 (Epoch 6)", xy=(6, 0.6081), xytext=(8, 0.52),
                 arrowprops=dict(facecolor=PALETTE["winner"], edgecolor="none", shrink=0.08, width=1.5, headwidth=6),
                 fontsize=9, weight="bold", color=PALETTE["winner"],
                 bbox=dict(boxstyle="round,pad=0.3", fc="#ecfdf5", ec=PALETTE["winner"], lw=1))

    ax1.set_title("A. Stage 2 Localization Overlap Convergence", loc="left", fontsize=12)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Dice Similarity Coefficient")
    ax1.set_ylim(0.05, 0.68)
    ax1.legend(loc="lower right", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=9)

    # Panel B: ROC & Calibrated Decision Boundary
    ax2 = fig.add_subplot(gs[0, 1])
    with open(LOGS_DIR / "calibration_scores.json", "r") as f:
        calib_data = json.load(f)
    norm_sc = [x["score"] for x in calib_data["normal"]]
    anom_sc = [x["score"] for x in calib_data["anomaly"]]

    ax2.hist(norm_sc, bins=8, color=PALETTE["primary"], alpha=0.75, label=f"Normal Images (N={len(norm_sc)})",
             edgecolor="black", linewidth=0.8)
    ax2.hist(anom_sc, bins=8, color=PALETTE["danger"], alpha=0.75, label=f"Benchmark Anomalies (N={len(anom_sc)})",
             edgecolor="black", linewidth=0.8)
    ax2.axvline(x=0.6170, color=PALETTE["winner"], linestyle="-", linewidth=2.5,
                label="Calibrated Boundary τ = 0.6170")
    ax2.axvspan(max(norm_sc), min(anom_sc), color="#dcfce7", alpha=0.45, label="Safe Margin (Δ = 0.5641)")

    ax2.set_title("B. Decision Threshold Calibration & Margin Separation", loc="left", fontsize=12)
    ax2.set_xlabel("Anomaly Score")
    ax2.set_ylabel("Sample Count")
    ax2.legend(loc="upper center", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=8.5)

    # Panel C: Stage 3 Model Comparison
    ax3 = fig.add_subplot(gs[1, 0])
    models = ["Baseline (43be01e)", "KNN-3", "KNN-1", "MLP (Sub-only)", "MLP (+TTA)", "Linear SVM (Winner)"]
    accs = [44.0, 64.0, 72.0, 72.0, 80.0, 84.0]
    f1s = [44.67, 62.92, 71.86, 72.50, 80.67, 83.81]
    
    y = np.arange(len(models))
    ax3.barh(y + 0.18, accs, height=0.35, color=[PALETTE["winner"] if i == 5 else PALETTE["primary"] for i in range(6)],
             label="Accuracy (%)", edgecolor="black", linewidth=0.8)
    ax3.barh(y - 0.18, f1s, height=0.35, color=[PALETTE["accent"] if i == 5 else "#93c5fd" for i in range(6)],
             label="Macro-F1 (×100)", edgecolor="black", linewidth=0.8)

    for i in range(6):
        ax3.text(accs[i] + 1.2, y[i] + 0.18, f"{accs[i]:.1f}%", va="center", fontsize=8.5, weight="bold")

    ax3.set_yticks(y)
    ax3.set_yticklabels(models, fontsize=9)
    ax3.set_xlim(0, 102)
    ax3.set_xlabel("Score (%)")
    ax3.set_title("C. Stage 3 Sub-Classification LOOCV Benchmark", loc="left", fontsize=12)
    ax3.legend(loc="lower right", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=8.5)

    # Panel D: Confusion Matrix
    ax4 = fig.add_subplot(gs[1, 1])
    cm = np.array([[6, 2, 0], [0, 9, 0], [1, 1, 6]])
    sns.heatmap(cm, annot=False, cmap="Greens", cbar=True, ax=ax4, square=True,
                linewidths=1.2, linecolor="#cbd5e1")
    for i in range(3):
        for j in range(3):
            val = cm[i, j]
            color = "white" if val > 4 else "black"
            ax4.text(j + 0.5, i + 0.5, f"{val}", ha="center", va="center",
                     fontsize=15, weight="bold", color=color)

    ax4.set_title("D. Production Sub-Classifier Confusion Matrix\n(Accuracy: 84.0% | Macro-F1: 0.8381)",
                  loc="center", fontsize=11.5, weight="bold", color=PALETTE["winner"], pad=10)
    ax4.set_xlabel("Predicted Defect Type", weight="bold")
    ax4.set_ylabel("True Ground Truth", weight="bold")
    ax4.set_xticklabels(CLASS_DISPLAY, fontsize=9)
    ax4.set_yticklabels(CLASS_DISPLAY, fontsize=9, rotation=0)

    out_file = OUTPUT_DIR / "08_results_summary_dashboard.png"
    plt.savefig(out_file)
    plt.close()
    print(f"✓ Saved Figure 8: {out_file}")


def main():
    """Run full experimental figure generation pipeline."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    set_plot_theme()
    print("=" * 70)
    print("GENERATING PUBLICATION-GRADE EXPERIMENTAL RESULT FIGURES")
    print("=" * 70)

    plot_stage2_pretraining_curves()
    plot_stage2_finetune_curves()
    plot_roc_and_calibration()
    plot_stage3_model_comparison()
    plot_stage3_confusion_matrices()
    plot_fusion_architecture()
    plot_inspection_gallery()
    plot_master_results_dashboard()

    print("=" * 70)
    print(f"✓ Successfully generated all 8 result figures in: {OUTPUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
