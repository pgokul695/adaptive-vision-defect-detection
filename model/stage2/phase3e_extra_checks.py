"""Phase 3E extra checks: geometry, score distributions, AD2 inspection, and matched failure modes."""
from __future__ import annotations

import json
from pathlib import Path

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


def main() -> None:
    out_dir = ROOT_DIR / "docs/phase3e"
    gt = np.load(ROOT_DIR / "runs/phase3d/test_final_gt.npz", allow_pickle=False)
    gt_sids = gt["sample_id"].tolist()
    gt_cats = gt["category"].astype(str)
    gt_defs = gt["defect_type"].astype(str)
    gt_lbls = gt["label"].astype(np.int32)
    gt_masks = gt["gt_masks"].astype(np.uint8)
    orig_h = gt["orig_h"]
    orig_w = gt["orig_w"]

    # 1. Geometry check: unique (orig_h, orig_w) pairs
    dims = sorted(set(zip(orig_h.tolist(), orig_w.tolist())))
    non_square = [(h, w) for h, w in dims if h != w]

    # 2. AD2 folder check
    ad2_dir = ROOT_DIR / "mvtec_ad_2"
    ad2_files = [str(p.relative_to(ad2_dir)) for p in ad2_dir.rglob("*")][:30] if ad2_dir.exists() else []

    # 3. Test-final normal score quantiles (seed 42)
    norm_mask = gt_lbls == 0
    score_dists = {}
    preds_42 = {}
    for a in ARCHES:
        npz = np.load(ROOT_DIR / f"runs/phase3d/predictions/{a}_seed42.npz", allow_pickle=False)
        preds_42[a] = npz
        sc_n = npz["anomaly_score"][norm_mask]
        score_dists[a] = {
            "p50": float(np.quantile(sc_n, 0.50)),
            "p90": float(np.quantile(sc_n, 0.90)),
            "p95": float(np.quantile(sc_n, 0.95)),
            "p99": float(np.quantile(sc_n, 0.99)),
            "max": float(np.max(sc_n)),
        }

    # 4. Five failure modes (seed 42, exploratory on test_final)
    a4_s = preds_42["A4_ADAPTIVE_FUSION"]["anomaly_score"]
    a4_d = preds_42["A4_ADAPTIVE_FUSION"]["calibrated_decision"]
    a4_m = preds_42["A4_ADAPTIVE_FUSION"]["anomaly_map"]

    low_score_def = [i for i in range(len(gt_sids)) if gt_lbls[i] == 1 and a4_d[i] == 0]
    high_score_off = []
    partial_large = []
    missed_small = []
    norm_fp = [i for i in range(len(gt_sids)) if gt_lbls[i] == 0 and a4_d[i] == 1]

    for i in range(len(gt_sids)):
        if gt_lbls[i] == 1:
            g_area = int(gt_masks[i].sum())
            p_bin = (a4_m[i] >= 0.5)
            inter = int((p_bin & (gt_masks[i] > 0)).sum())
            cov = inter / max(1, g_area)
            if a4_d[i] == 1 and cov < 0.05 and p_bin.sum() > 20:
                high_score_off.append(i)
            if g_area > 1500 and 0.05 <= cov <= 0.35:
                partial_large.append(i)
            if 0 < g_area < 200 and cov < 0.05:
                missed_small.append(i)

    cases = [
        ("1_LowScore_Defect", low_score_def[0]),
        ("2_HighScore_OffDefect", high_score_off[0] if high_score_off else low_score_def[1]),
        ("3_Partial_LargeDefect", partial_large[0] if partial_large else low_score_def[2]),
        ("4_Missed_SmallThin", missed_small[0] if missed_small else low_score_def[3]),
        ("5_FalseAlarm_Normal", norm_fp[0]),
    ]

    spec = yaml.safe_load((ROOT_DIR / "docs/phase3c2/phase3c2_matrix.yaml").read_text(encoding="utf-8"))
    manifest = SplitManager.load_manifest(ROOT_DIR / spec["manifest_path"])
    ds_root = ROOT_DIR / spec["dataset_root"]
    sample_by_id = {s["sample_id"]: s for s in manifest["samples"]}
    tf_vis = PairedTransform(profile="test", image_size=224, normalize=False)

    fig, axes = plt.subplots(len(cases), 6, figsize=(15, 2.5 * len(cases)))
    col_titles = ["Input", "GT Mask", "A0 Map", "A3 Map", "A4 Map", "A6 Map"]
    failure_records = []
    for r_i, (cname, idx) in enumerate(cases):
        sid = gt_sids[idx]
        rec = sample_by_id[sid]
        pil = Image.open(ds_root / rec["image_path"]).convert("RGB")
        img_t, _, _ = tf_vis(pil, None)
        axes[r_i, 0].imshow(np.transpose(img_t.numpy(), (1, 2, 0)))
        axes[r_i, 0].set_ylabel(f"{cname}\n{gt_cats[idx]}/{gt_defs[idx]}", fontsize=8)
        axes[r_i, 1].imshow(gt_masks[idx], cmap="gray", vmin=0, vmax=1)
        g_area = int(gt_masks[idx].sum())
        rec_row = {"mode": cname, "sample_id": sid, "cat_defect": f"{gt_cats[idx]}/{gt_defs[idx]}", "gt_area": g_area}
        for j, a in enumerate(ARCHES):
            pm = preds_42[a]["anomaly_map"][idx]
            axes[r_i, 2 + j].imshow(pm, cmap="hot", vmin=0, vmax=1)
            pb = pm >= 0.5
            rec_row[f"{a.split('_')[0]}_pred_area"] = int(pb.sum())
            rec_row[f"{a.split('_')[0]}_cov"] = round(float((pb & (gt_masks[idx] > 0)).sum() / max(1, g_area)), 4) if g_area > 0 else None
        failure_records.append(rec_row)
        for c_i in range(6):
            axes[r_i, c_i].set_xticks([])
            axes[r_i, c_i].set_yticks([])
            if r_i == 0:
                axes[r_i, c_i].set_title(col_titles[c_i], fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / "figures" / "failure_modes_matched.png", dpi=160)
    plt.close(fig)

    extra = {
        "unique_orig_dims": dims,
        "non_square_dims": non_square,
        "mvtec_ad_2_sample_files": ad2_files,
        "test_normal_score_quantiles_seed42": score_dists,
        "failure_mode_examples": failure_records,
    }
    (out_dir / "extra_checks.json").write_text(json.dumps(extra, indent=2), encoding="utf-8")
    print("Extra checks complete:", json.dumps({"dims": dims, "non_square": non_square, "ad2_count": len(ad2_files)}))


if __name__ == "__main__":
    main()

