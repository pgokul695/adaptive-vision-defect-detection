"""Phase 3D Tasks 3D.9 & 3D.13: Generate 9 publication figures and failure analysis."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from PIL import Image

from model.data.split_manager import SplitManager
from model.data.transforms import PairedTransform

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
ARCHES = ["A0_CNN_ONLY", "A3_FIXED_FUSION", "A4_ADAPTIVE_FUSION", "A6_FILM"]
SHORT = {"A0_CNN_ONLY": "A0 (CNN)", "A3_FIXED_FUSION": "A3 (Fixed)", "A4_ADAPTIVE_FUSION": "A4 (Adapt)", "A6_FILM": "A6 (FiLM)"}
SEEDS = [42, 123, 456]


def main() -> None:
    out_dir = ROOT_DIR / "docs/phase3d"
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    run_rows = list(csv.DictReader((out_dir / "final_per_run_results.csv").open()))
    cat_rows = list(csv.DictReader((out_dir / "final_per_category_results.csv").open()))
    sum_rows = list(csv.DictReader((out_dir / "final_architecture_summary.csv").open()))
    pair_rows = list(csv.DictReader((out_dir / "paired_architecture_comparisons.csv").open()))
    res_rows = list(csv.DictReader((out_dir / "resource_performance.csv").open()))
    dev_rows = list(csv.DictReader((ROOT_DIR / "docs/phase3c2/phase3c2_per_run_results.csv").open()))

    categories = sorted({r["category"] for r in cat_rows})

    # Fig 1: Per-category architecture heatmap (mean pixel_aupr across 3 seeds)
    mat = np.zeros((len(categories), len(ARCHES)))
    for i, c in enumerate(categories):
        for j, a in enumerate(ARCHES):
            vals = [float(r["pixel_aupr"]) for r in cat_rows if r["category"] == c and r["arch"] == a]
            mat[i, j] = np.mean(vals)

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(mat, cmap="viridis", aspect="auto", vmin=0.0, vmax=0.85)
    ax.set_xticks(range(len(ARCHES)))
    ax.set_xticklabels([SHORT[a] for a in ARCHES], fontsize=10)
    ax.set_yticks(range(len(categories)))
    ax.set_yticklabels(categories, fontsize=9)
    for i in range(len(categories)):
        for j in range(len(ARCHES)):
            ax.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center", color="white" if mat[i, j] < 0.45 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, label="Real-Defect Pixel AP")
    ax.set_title("Per-Category Real-Defect Pixel AP (Mean over 3 Seeds)")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_per_category_heatmap.png", dpi=180)
    plt.close(fig)

    # Fig 2: Architecture-level performance comparison
    metrics = ["macro_pixel_aupr", "macro_pixel_aupro_0_3", "macro_image_auroc", "macro_dice"]
    labels = ["Pixel AP", "AUPRO@0.30", "Image AUROC", "Dice@0.5"]
    x = np.arange(len(metrics))
    w = 0.19
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for j, a in enumerate(ARCHES):
        sr = next(r for r in sum_rows if r["arch"] == a)
        means = [float(sr[f"{m}_mean"]) for m in metrics]
        stds = [float(sr[f"{m}_std"]) for m in metrics]
        ax.bar(x + (j - 1.5) * w, means, w, yerr=stds, capsize=3, label=SHORT[a])
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Official MVTec AD1 Real-Defect Performance (Mean ± Std, 3 Seeds)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_architecture_comparison.png", dpi=180)
    plt.close(fig)

    # Fig 3: Seed-wise paired differences (macro_pixel_aupr)
    comps = ["A4_vs_A3", "A6_vs_A4", "A4_vs_A0", "A3_vs_A0"]
    comp_lbls = ["A4 − A3", "A6 − A4", "A4 − A0", "A3 − A0"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for idx, c in enumerate(comps):
        pr = next(r for r in pair_rows if r["comparison"] == c and r["metric"] == "macro_pixel_aupr")
        diffs = [float(pr["diff_s42"]), float(pr["diff_s123"]), float(pr["diff_s456"])]
        ax.scatter([idx] * 3, diffs, color=["#1f77b4", "#ff7f0e", "#2ca02c"], zorder=3, s=55)
        ax.errorbar(idx + 0.15, float(pr["mean_diff"]), yerr=float(pr["paired_std"]), fmt="D", color="black", capsize=4, zorder=4)
    ax.axhline(0.0, color="gray", linestyle="--", linewidth=1)
    ax.axhline(0.005, color="red", linestyle=":", linewidth=1, label="Dev Screening (+0.005)")
    ax.set_xticks(range(len(comps)))
    ax.set_xticklabels(comp_lbls)
    ax.set_ylabel("Paired Δ Macro Pixel AP")
    ax.set_title("Seed-Wise Paired Differences on Official Real Defects")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_seed_paired_diffs.png", dpi=180)
    plt.close(fig)

    # Fig 4: Object vs Texture comparison
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    x = np.arange(len(ARCHES))
    obj_m = [float(next(r for r in sum_rows if r["arch"] == a)["obj_pixel_aupr_mean"]) for a in ARCHES]
    obj_s = [float(next(r for r in sum_rows if r["arch"] == a)["obj_pixel_aupr_std"]) for a in ARCHES]
    tex_m = [float(next(r for r in sum_rows if r["arch"] == a)["tex_pixel_aupr_mean"]) for a in ARCHES]
    tex_s = [float(next(r for r in sum_rows if r["arch"] == a)["tex_pixel_aupr_std"]) for a in ARCHES]
    ax.bar(x - 0.18, obj_m, 0.35, yerr=obj_s, capsize=3, label="Object (10 cats)")
    ax.bar(x + 0.18, tex_m, 0.35, yerr=tex_s, capsize=3, label="Texture (5 cats)")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[a] for a in ARCHES])
    ax.set_ylabel("Pixel AP")
    ax.set_title("Object vs Texture Real-Defect Pixel AP")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_object_vs_texture.png", dpi=180)
    plt.close(fig)

    # Fig 5: Synthetic-to-real transfer
    fig, ax = plt.subplots(figsize=(8, 4.5))
    v1_m = [np.mean([float(r["pixel_aupr"]) for r in dev_rows if r["ckpt"] == "endpoint_5460" and r["arch"] == a and r["suite"] == "V1"]) for a in ARCHES]
    v2_m = [np.mean([float(r["pixel_aupr"]) for r in dev_rows if r["ckpt"] == "endpoint_5460" and r["arch"] == a and r["suite"] == "V2"]) for a in ARCHES]
    rl_m = [float(next(r for r in sum_rows if r["arch"] == a)["macro_pixel_aupr_mean"]) for a in ARCHES]
    ax.bar(x - 0.25, v1_m, 0.25, label="V1 Synthetic")
    ax.bar(x, v2_m, 0.25, label="V2 Synthetic")
    ax.bar(x + 0.25, rl_m, 0.25, label="Official Real test_final")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[a] for a in ARCHES])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Macro Pixel AP")
    ax.set_title("Synthetic Development vs Official Real-Defect Pixel AP")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig5_synthetic_vs_real.png", dpi=180)
    plt.close(fig)

    # Fig 6: Image AUROC vs Pixel AP across all 12 runs
    fig, ax = plt.subplots(figsize=(6.8, 5))
    for a in ARCHES:
        sub = [r for r in run_rows if r["arch"] == a]
        ax.scatter([float(r["macro_image_auroc"]) for r in sub], [float(r["macro_pixel_aupr"]) for r in sub], label=SHORT[a], s=70)
    ax.set_xlabel("Macro Image AUROC")
    ax.set_ylabel("Macro Pixel AP")
    ax.set_title("Image-Level vs Pixel-Level Performance (12 Trajectories)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig6_image_vs_pixel.png", dpi=180)
    plt.close(fig)

    # Fig 8: Accuracy vs Resource (Latency & VRAM)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3))
    for a in ARCHES:
        rr = next(r for r in res_rows if r["arch"] == a)
        sr = next(r for r in sum_rows if r["arch"] == a)
        ax1.errorbar(float(rr["b1_mean_ms"]), float(sr["macro_pixel_aupr_mean"]), yerr=float(sr["macro_pixel_aupr_std"]), fmt="o", markersize=8, capsize=4, label=SHORT[a])
        ax2.errorbar(float(rr["peak_vram_mb"]), float(sr["macro_pixel_aupro_0_3_mean"]), yerr=float(sr["macro_pixel_aupro_0_3_std"]), fmt="s", markersize=8, capsize=4, label=SHORT[a])
    ax1.set_xlabel("B=1 Mean Latency (ms)")
    ax1.set_ylabel("Macro Pixel AP")
    ax1.set_title("Pixel AP vs Inference Latency")
    ax1.grid(alpha=0.3)
    ax1.legend()
    ax2.set_xlabel("Peak Inference VRAM (MB)")
    ax2.set_ylabel("Macro AUPRO@0.30")
    ax2.set_title("AUPRO@0.30 vs Peak VRAM")
    ax2.grid(alpha=0.3)
    ax2.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "fig8_accuracy_vs_resource.png", dpi=180)
    plt.close(fig)

    # Fig 9: Calibrated FPR vs Anomaly Recall (1 - FNR)
    fig, ax = plt.subplots(figsize=(6.8, 5))
    for a in ARCHES:
        sub = [r for r in run_rows if r["arch"] == a]
        fprs = [float(r["macro_fpr"]) for r in sub]
        recs = [1.0 - float(r["macro_fnr"]) for r in sub]
        ax.scatter(fprs, recs, label=SHORT[a], s=70)
    ax.axvline(0.05, color="red", linestyle="--", label="Nominal Calib Target (5%)")
    ax.set_xlabel("Realized Test Macro FPR")
    ax.set_ylabel("Macro Anomaly Recall (1 − FNR)")
    ax.set_title("Calibrated Operating Point: FPR vs Recall")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig9_fpr_vs_recall.png", dpi=180)
    plt.close(fig)

    # Fig 7 & Failure Analysis: Deterministic selection on seed=42
    spec = yaml.safe_load((ROOT_DIR / "docs/phase3c2/phase3c2_matrix.yaml").read_text(encoding="utf-8"))
    manifest = SplitManager.load_manifest(ROOT_DIR / spec["manifest_path"])
    ds_root = ROOT_DIR / spec["dataset_root"]
    gt = np.load(ROOT_DIR / "runs/phase3d/test_final_gt.npz", allow_pickle=False)
    gt_sids = gt["sample_id"].tolist()
    gt_lbls = gt["label"]
    gt_masks = gt["gt_masks"]
    gt_cats = gt["category"].tolist()
    gt_defs = gt["defect_type"].tolist()

    preds_42 = {a: np.load(ROOT_DIR / f"runs/phase3d/predictions/{a}_seed42.npz", allow_pickle=False) for a in ARCHES}
    a4_scores = preds_42["A4_ADAPTIVE_FUSION"]["anomaly_score"]
    a4_dec = preds_42["A4_ADAPTIVE_FUSION"]["calibrated_decision"]
    a4_maps = preds_42["A4_ADAPTIVE_FUSION"]["anomaly_map"]

    # Deterministic selection rules (predeclared):
    norm_tn = [i for i in range(len(gt_sids)) if gt_lbls[i] == 0 and a4_dec[i] == 0]
    norm_fp = [i for i in range(len(gt_sids)) if gt_lbls[i] == 0 and a4_dec[i] == 1]
    anom_tp = [i for i in range(len(gt_sids)) if gt_lbls[i] == 1 and a4_dec[i] == 1]
    anom_fn = [i for i in range(len(gt_sids)) if gt_lbls[i] == 1 and a4_dec[i] == 0]
    small_anom = [i for i in anom_tp if 0 < gt_masks[i].sum() < 250]
    tex_anom = [i for i in range(len(gt_sids)) if gt_lbls[i] == 1 and gt_cats[i] in {"carpet", "grid", "leather", "tile", "wood"}]

    selected = [
        ("Normal TN", norm_tn[0]),
        ("Normal FP", norm_fp[0] if norm_fp else norm_tn[1]),
        ("Detected Anom (Median)", anom_tp[len(anom_tp) // 2]),
        ("Missed Anomaly (FN)", anom_fn[0] if anom_fn else anom_tp[0]),
        ("Small Defect", small_anom[0] if small_anom else anom_tp[1]),
        ("Texture Defect", tex_anom[len(tex_anom) // 2]),
    ]

    tf_vis = PairedTransform(profile="test", image_size=224, normalize=False)
    sample_by_id = {s["sample_id"]: s for s in manifest["samples"]}

    fig, axes = plt.subplots(len(selected), 6, figsize=(15, 2.5 * len(selected)))
    col_titles = ["Input", "GT Mask", "A0 Map", "A3 Map", "A4 Map", "A6 Map"]
    for row_i, (tag, idx) in enumerate(selected):
        sid = gt_sids[idx]
        rec = sample_by_id[sid]
        pil = Image.open(ds_root / rec["image_path"]).convert("RGB")
        img_t, _, _ = tf_vis(pil, None)
        img_np = np.transpose(img_t.numpy(), (1, 2, 0))
        axes[row_i, 0].imshow(img_np)
        axes[row_i, 0].set_ylabel(f"{tag}\n{gt_cats[idx]}/{gt_defs[idx]}", fontsize=8)
        axes[row_i, 1].imshow(gt_masks[idx], cmap="gray", vmin=0, vmax=1)
        for j, a in enumerate(ARCHES):
            axes[row_i, 2 + j].imshow(preds_42[a]["anomaly_map"][idx], cmap="hot", vmin=0, vmax=1)
        for c_i in range(6):
            axes[row_i, c_i].set_xticks([])
            axes[row_i, c_i].set_yticks([])
            if row_i == 0:
                axes[row_i, c_i].set_title(col_titles[c_i], fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig7_representative_examples.png", dpi=160)
    plt.close(fig)

    fa_lines = [
        "# Failure Analysis (Phase 3D — Seed 42 Deterministic Selection)",
        "",
        "Examples selected deterministically by predeclared index rules (no cherry-picking):",
        "",
        "| Case | Sample ID | Category / Defect | GT Pixels | A0 Score | A3 Score | A4 Score | A6 Score |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for tag, idx in selected:
        sid = gt_sids[idx]
        fa_lines.append(
            f"| {tag} | `{sid}` | `{gt_cats[idx]}/{gt_defs[idx]}` | {int(gt_masks[idx].sum())} | "
            f"{float(preds_42['A0_CNN_ONLY']['anomaly_score'][idx]):.4f} | "
            f"{float(preds_42['A3_FIXED_FUSION']['anomaly_score'][idx]):.4f} | "
            f"{float(preds_42['A4_ADAPTIVE_FUSION']['anomaly_score'][idx]):.4f} | "
            f"{float(preds_42['A6_FILM']['anomaly_score'][idx]):.4f} |"
        )
    (out_dir / "failure_analysis.md").write_text("\n".join(fa_lines) + "\n", encoding="utf-8")
    print("Phase 3D figures and failure analysis complete.")


if __name__ == "__main__":
    main()

