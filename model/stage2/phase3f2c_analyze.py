"""Phase 3F.2C analysis, paired comparisons, LOCO sensitivity, and matched examples on AD2 test_public."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from model.stage2.phase3f2_prepare import verify_ad2_eval_lock
from model.stage2.phase3f2c_eval_public import verify_all_locked_artifacts

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
AD2_ROOT = ROOT_DIR / "mvtec_ad_2"


def main() -> None:
    lock = verify_ad2_eval_lock(ROOT_DIR / "docs/phase3f2b/phase3f2_final_eval_lock.json")
    verify_all_locked_artifacts(lock)

    df_cat = pd.read_csv(ROOT_DIR / "docs/phase3f2c/ad2_public_per_category_results.csv")
    df_run = pd.read_csv(ROOT_DIR / "docs/phase3f2c/ad2_public_per_run_results.csv")
    assert len(df_cat) == 56, f"Expected 56 category rows, got {len(df_cat)}"
    assert len(df_run) == 7, f"Expected 7 run rows, got {len(df_run)}"

    categories = sorted(df_cat["category"].unique().tolist())
    assert len(categories) == 8

    # Architecture means across seeds
    seeds = [42, 123, 456]
    a3_keys = [f"A3_FIXED_FUSION_seed{s}" for s in seeds]
    a0_keys = [f"A0_CNN_ONLY_seed{s}" for s in seeds]

    metrics = [
        "macro_aupro_0_05", "macro_pixel_ap", "macro_image_auroc",
        "pc_macro_recall", "pc_macro_fpr", "pc_pooled_recall", "pc_pooled_fpr",
        "gl_macro_recall", "gl_macro_fpr", "gl_pooled_recall", "gl_pooled_fpr",
    ]

    def _agg(keys: List[str]) -> Dict[str, Any]:
        sub = df_run[df_run["run_key"].isin(keys)]
        out = {}
        for m in metrics:
            vals = sub[m].values.astype(float)
            out[m] = {
                "mean": float(np.mean(vals)),
                "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "vals": [float(v) for v in vals],
            }
        return out

    p0_row = df_run[df_run["run_key"] == "P0_PATCH_NN"].iloc[0]
    a3_agg = _agg(a3_keys)
    a0_agg = _agg(a0_keys)
    a3_123_456 = _agg([f"A3_FIXED_FUSION_seed{s}" for s in [123, 456]])
    a0_123_456 = _agg([f"A0_CNN_ONLY_seed{s}" for s in [123, 456]])

    # Paired deltas
    def _paired_deltas(k1_list: List[str], k2_list: List[str]) -> Dict[str, Any]:
        res = {}
        for m in metrics:
            diffs = []
            for k1, k2 in zip(k1_list, k2_list):
                v1 = float(df_run[df_run["run_key"] == k1].iloc[0][m])
                v2 = float(df_run[df_run["run_key"] == k2].iloc[0][m])
                diffs.append(v1 - v2)
            res[m] = {
                "mean": float(np.mean(diffs)),
                "sd": float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0,
                "diffs": diffs,
            }
        return res

    p0_minus_a3 = _paired_deltas(["P0_PATCH_NN"] * 3, a3_keys)
    p0_minus_a0 = _paired_deltas(["P0_PATCH_NN"] * 3, a0_keys)
    a3_minus_a0_all = _paired_deltas(a3_keys, a0_keys)
    a3_minus_a0_123_456 = _paired_deltas(
        [f"A3_FIXED_FUSION_seed{s}" for s in [123, 456]],
        [f"A0_CNN_ONLY_seed{s}" for s in [123, 456]],
    )

    # Per-category P0 - A3_mean and P0 - A0_mean
    cat_deltas = []
    for cat in categories:
        p0c = df_cat[(df_cat["run_key"] == "P0_PATCH_NN") & (df_cat["category"] == cat)].iloc[0]
        a3c = df_cat[(df_cat["run_key"].isin(a3_keys)) & (df_cat["category"] == cat)]
        a0c = df_cat[(df_cat["run_key"].isin(a0_keys)) & (df_cat["category"] == cat)]
        cat_deltas.append({
            "category": cat,
            "n_normal": int(p0c["n_normal"]),
            "n_anom": int(p0c["n_anom"]),
            "p0_aupro": float(p0c["aupro_0_05"]),
            "a3_aupro_mean": float(a3c["aupro_0_05"].mean()),
            "a0_aupro_mean": float(a0c["aupro_0_05"].mean()),
            "p0_minus_a3_aupro": float(p0c["aupro_0_05"] - a3c["aupro_0_05"].mean()),
            "p0_ap": float(p0c["pixel_ap"]),
            "a3_ap_mean": float(a3c["pixel_ap"].mean()),
            "a0_ap_mean": float(a0c["pixel_ap"].mean()),
            "p0_minus_a3_ap": float(p0c["pixel_ap"] - a3c["pixel_ap"].mean()),
            "p0_img_auroc": float(p0c["image_auroc"]),
            "a3_img_auroc_mean": float(a3c["image_auroc"].mean()),
            "a0_img_auroc_mean": float(a0c["image_auroc"].mean()),
            "p0_minus_a3_img_auroc": float(p0c["image_auroc"] - a3c["image_auroc"].mean()),
            "p0_pc_fpr": float(p0c["pc_fpr"]),
            "a3_pc_fpr_mean": float(a3c["pc_fpr"].mean()),
            "p0_pc_recall": float(p0c["pc_recall"]),
            "a3_pc_recall_mean": float(a3c["pc_recall"].mean()),
        })

    # Leave-one-category-out (LOCO) sensitivity for P0 - A3_mean and A3_mean - A0_mean
    loco = []
    for drop_cat in categories:
        kept = [c for c in cat_deltas if c["category"] != drop_cat]
        p0_a3_aupro = float(np.mean([c["p0_minus_a3_aupro"] for c in kept]))
        p0_a3_ap = float(np.mean([c["p0_minus_a3_ap"] for c in kept]))
        p0_a3_img = float(np.mean([c["p0_minus_a3_img_auroc"] for c in kept]))
        a3_a0_aupro = float(np.mean([c["a3_aupro_mean"] - c["a0_aupro_mean"] for c in kept]))
        loco.append({
            "dropped_category": drop_cat,
            "p0_minus_a3_aupro": p0_a3_aupro,
            "p0_minus_a3_ap": p0_a3_ap,
            "p0_minus_a3_img_auroc": p0_a3_img,
            "a3_minus_a0_aupro": a3_a0_aupro,
        })

    # Generate matched visual examples for 3 representative categories
    fig_dir = ROOT_DIR / "docs/phase3f2c/figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    index_records = json.loads((ROOT_DIR / "docs/phase3f2c/test_public_index.json").read_text(encoding="utf-8"))
    rec_by_id = {r["sample_id"]: r for r in index_records}

    p0_npz = np.load(ROOT_DIR / "runs/phase3f2c/predictions/P0_PATCH_NN.npz", allow_pickle=False)
    a3_npz = np.load(ROOT_DIR / "runs/phase3f2c/predictions/A3_FIXED_FUSION_seed42.npz", allow_pickle=False)
    a0_npz = np.load(ROOT_DIR / "runs/phase3f2c/predictions/A0_CNN_ONLY_seed42.npz", allow_pickle=False)
    sid_to_idx = {str(s): i for i, s in enumerate(p0_npz["sample_id"])}

    vis_examples = []
    for cat in ["fruit_jelly", "vial", "walnuts"]:
        # Pick first anomalous image with non-empty mask
        cand = [r for r in index_records if r["category"] == cat and r["label"] == 1 and r["mask_path"] is not None]
        if not cand:
            continue
        r = cand[0]
        gi = sid_to_idx[r["sample_id"]]
        img = Image.open(AD2_ROOT / r["image_path"]).convert("RGB").resize((224, 224))
        gt = Image.open(AD2_ROOT / r["mask_path"]).convert("L").resize((224, 224), Image.NEAREST)
        m_p0 = p0_npz["anomaly_map"][gi]
        m_a3 = a3_npz["anomaly_map"][gi]
        m_a0 = a0_npz["anomaly_map"][gi]

        fig, axes = plt.subplots(1, 5, figsize=(15, 3))
        axes[0].imshow(img); axes[0].set_title(f"{cat}\nInput")
        axes[1].imshow(np.asarray(gt) > 127, cmap="gray"); axes[1].set_title("GT Mask")
        axes[2].imshow(m_p0, cmap="inferno"); axes[2].set_title(f"P0 (score={float(p0_npz['anomaly_score'][gi]):.2f})")
        axes[3].imshow(m_a3, cmap="inferno", vmin=0, vmax=1); axes[3].set_title(f"A3 s42 ({float(a3_npz['anomaly_score'][gi]):.3f})")
        axes[4].imshow(m_a0, cmap="inferno", vmin=0, vmax=1); axes[4].set_title(f"A0 s42 ({float(a0_npz['anomaly_score'][gi]):.3f})")
        for ax in axes:
            ax.axis("off")
        fig.tight_layout()
        out_png = fig_dir / f"matched_{cat}.png"
        fig.savefig(out_png, dpi=150)
        plt.close(fig)
        vis_examples.append({"category": cat, "sample_id": r["sample_id"], "figure": str(out_png.relative_to(ROOT_DIR))})

    out = {
        "p0": {m: float(p0_row[m]) for m in metrics},
        "a3_3seed": a3_agg,
        "a0_3seed": a0_agg,
        "a3_seeds_123_456": a3_123_456,
        "a0_seeds_123_456": a0_123_456,
        "p0_minus_a3": p0_minus_a3,
        "p0_minus_a0": p0_minus_a0,
        "a3_minus_a0_all": a3_minus_a0_all,
        "a3_minus_a0_seeds_123_456": a3_minus_a0_123_456,
        "per_category_deltas": cat_deltas,
        "leave_one_category_out": loco,
        "visual_examples": vis_examples,
        "post_eval_lock_verified": True,
    }
    out_path = ROOT_DIR / "docs/phase3f2c/ad2_public_comparisons.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Wrote", out_path)
    print("P0 macro_aupro_0_05:", out["p0"]["macro_aupro_0_05"], "A3 mean:", a3_agg["macro_aupro_0_05"]["mean"], "A0 mean:", a0_agg["macro_aupro_0_05"]["mean"])
    print("P0 macro_pixel_ap:", out["p0"]["macro_pixel_ap"], "A3 mean:", a3_agg["macro_pixel_ap"]["mean"], "A0 mean:", a0_agg["macro_pixel_ap"]["mean"])
    print("P0 macro_image_auroc:", out["p0"]["macro_image_auroc"], "A3 mean:", a3_agg["macro_image_auroc"]["mean"], "A0 mean:", a0_agg["macro_image_auroc"]["mean"])


if __name__ == "__main__":
    main()

