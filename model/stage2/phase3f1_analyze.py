"""Phase 3F.1 Analysis: P0_PATCH_NN vs archived A0/A3, miss/FP recovery, and Phase 4 label audit."""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
import yaml

from model.data.split_manager import SplitManager
from model.data.transforms import PairedTransform
from model.stage2.aupro_reference import compute_reference_aupro

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
SEEDS = [42, 123, 456]


def main() -> None:
    docs_dir = ROOT_DIR / "docs/phase3f1"
    fig_dir = docs_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    gt = np.load(ROOT_DIR / "runs/phase3d/test_final_gt.npz", allow_pickle=False)
    gt_sids = gt["sample_id"].tolist()
    gt_cats = gt["category"].astype(str)
    gt_defs = gt["defect_type"].astype(str)
    gt_lbls = gt["label"].astype(np.int32)
    gt_masks = gt["gt_masks"].astype(np.uint8)
    categories = sorted(set(gt_cats.tolist()))

    p0_npz = np.load(ROOT_DIR / "runs/phase3f1/p0_patch_nn_test_final.npz", allow_pickle=False)
    assert p0_npz["sample_id"].tolist() == gt_sids
    p0_scores = p0_npz["anomaly_score"].astype(np.float64)
    p0_diag = p0_npz["diag_top1pct_score"].astype(np.float64)
    p0_dec = p0_npz["calibrated_decision"].astype(np.int32)
    p0_maps = p0_npz["anomaly_map"].astype(np.float32)

    calib_lock = json.loads((docs_dir / "calibration_lock.json").read_text(encoding="utf-8"))
    diag_thr = float(calib_lock["diag_top1pct_threshold"])
    p0_diag_dec = (p0_diag >= diag_thr).astype(np.int32)

    # 1. Per-category metrics for P0_PATCH_NN
    p0_cat_rows: List[Dict[str, Any]] = []
    tot_tp = tot_fp = tot_tn = tot_fn = 0
    for cat in categories:
        cm = gt_cats == cat
        sc_c = p0_scores[cm]
        dg_c = p0_diag[cm]
        l_c = gt_lbls[cm]
        d_c = p0_dec[cm]
        m_c = p0_maps[cm]
        g_c = gt_masks[cm]

        ap_c = float(average_precision_score(g_c.reshape(-1), m_c.reshape(-1)))
        au30_c = compute_reference_aupro(m_c, g_c, max_fpr=0.30, connectivity=4)["aupro"]
        au05_c = compute_reference_aupro(m_c, g_c, max_fpr=0.05, connectivity=4)["aupro"]
        img_au = float(roc_auc_score(l_c, sc_c))
        img_au_diag = float(roc_auc_score(l_c, dg_c))
        tn, fp, fn, tp = confusion_matrix(l_c, d_c, labels=[0, 1]).ravel()
        tot_tp += int(tp); tot_fp += int(fp); tot_tn += int(tn); tot_fn += int(fn)
        p0_cat_rows.append({
            "category": cat,
            "n_normal": int((l_c == 0).sum()), "n_anom": int((l_c == 1).sum()),
            "pixel_aupr": round(ap_c, 6),
            "aupro_ref_0_30": round(au30_c, 6),
            "aupro_ref_0_05": round(au05_c, 6),
            "image_auroc": round(img_au, 6),
            "diag_top1pct_auroc": round(img_au_diag, 6),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "fpr": round(float(fp / max(1, fp + tn)), 6),
            "recall": round(float(tp / max(1, tp + fn)), 6),
        })

    # Per-defect subclass for P0
    p0_def_rows: List[Dict[str, Any]] = []
    for cat in categories:
        cm = (gt_cats == cat) & (gt_lbls == 1)
        for dt in sorted(set(gt_defs[cm].tolist())):
            dm = (gt_cats == cat) & (gt_defs == dt)
            p0_def_rows.append({
                "category": cat, "defect_type": dt, "n_samples": int(dm.sum()),
                "recall": round(float(p0_dec[dm].mean()), 4),
                "pixel_aupr": round(float(average_precision_score(gt_masks[dm].reshape(-1), p0_maps[dm].reshape(-1))), 4),
                "aupro_ref_0_30": round(compute_reference_aupro(p0_maps[dm], gt_masks[dm], max_fpr=0.30)["aupro"], 4),
            })

    p0_summary = {
        "macro_pixel_ap": float(np.mean([r["pixel_aupr"] for r in p0_cat_rows])),
        "macro_aupro_ref_0_30": float(np.mean([r["aupro_ref_0_30"] for r in p0_cat_rows])),
        "macro_aupro_ref_0_05": float(np.mean([r["aupro_ref_0_05"] for r in p0_cat_rows])),
        "macro_image_auroc": float(np.mean([r["image_auroc"] for r in p0_cat_rows])),
        "diag_top1pct_macro_auroc": float(np.mean([r["diag_top1pct_auroc"] for r in p0_cat_rows])),
        "pooled_recall": float(tot_tp / 1258.0),
        "pooled_fpr": float(tot_fp / 467.0),
        "macro_fpr": float(np.mean([r["fpr"] for r in p0_cat_rows])),
        "tp": tot_tp, "fp": tot_fp, "tn": tot_tn, "fn": tot_fn,
        "diag_top1pct_pooled_recall": float(p0_diag_dec[gt_lbls == 1].mean()),
        "diag_top1pct_pooled_fpr": float(p0_diag_dec[gt_lbls == 0].mean()),
    }

    # 2. Load archived A0 & A3 metrics from Phase 3E.1 & 3D
    e1_runs = list(csv.DictReader((ROOT_DIR / "docs/phase3e1/reconciled_12_runs.csv").open()))
    d_runs = list(csv.DictReader((ROOT_DIR / "docs/phase3d/final_per_run_results.csv").open()))
    e1_sum = list(csv.DictReader((ROOT_DIR / "docs/phase3e1/reconciled_arch_summary.csv").open()))

    a3_sum = next(r for r in e1_sum if r["arch"] == "A3_FIXED_FUSION")
    a0_sum = next(r for r in e1_sum if r["arch"] == "A0_CNN_ONLY")
    a3_mean_ap = float(a3_sum["macro_pixel_aupr_mean"])
    a3_mean_au30 = float(a3_sum["macro_aupro_ref_0_30_mean"])
    a3_mean_rec = float(a3_sum["pooled_recall_mean"])
    a3_mean_mfpr = float(a3_sum["macro_fpr_mean"])
    a3_mean_pfpr = float(a3_sum["pooled_fpr_mean"])

    criteria = {
        "ap_gain_vs_a3": round(p0_summary["macro_pixel_ap"] - a3_mean_ap, 6),
        "pass_ap_ge_0_005": bool(p0_summary["macro_pixel_ap"] - a3_mean_ap >= 0.005),
        "aupro30_gain_vs_a3": round(p0_summary["macro_aupro_ref_0_30"] - a3_mean_au30, 6),
        "pass_aupro30_ge_0_005": bool(p0_summary["macro_aupro_ref_0_30"] - a3_mean_au30 >= 0.005),
        "recall_gain_vs_a3": round(p0_summary["pooled_recall"] - a3_mean_rec, 6),
        "pass_recall_ge_0_03": bool(p0_summary["pooled_recall"] - a3_mean_rec >= 0.03),
        "macro_fpr_diff_vs_a3": round(p0_summary["macro_fpr"] - a3_mean_mfpr, 6),
        "pass_macro_fpr_le_a3": bool(p0_summary["macro_fpr"] <= a3_mean_mfpr),
        "pooled_fpr_diff_vs_a3": round(p0_summary["pooled_fpr"] - a3_mean_pfpr, 6),
        "pass_pooled_fpr_le_a3": bool(p0_summary["pooled_fpr"] <= a3_mean_pfpr),
    }
    criteria["all_4_criteria_passed"] = bool(
        criteria["pass_ap_ge_0_005"] and criteria["pass_aupro30_ge_0_005"]
        and criteria["pass_recall_ge_0_03"] and criteria["pass_macro_fpr_le_a3"] and criteria["pass_pooled_fpr_le_a3"]
    )

    # 3. Miss & False-Alarm recovery vs each A3 and A0 seed
    anom_mask = gt_lbls == 1
    norm_mask = gt_lbls == 0
    p0_anom_det = p0_dec[anom_mask]
    p0_norm_fp = p0_dec[norm_mask]

    recovery_rows: List[Dict[str, Any]] = []
    for arch in ["A3_FIXED_FUSION", "A0_CNN_ONLY"]:
        seed_anom_det = []
        seed_norm_fp = []
        for seed in SEEDS:
            npz = np.load(ROOT_DIR / f"runs/phase3d/predictions/{arch}_seed{seed}.npz", allow_pickle=False)
            dec = npz["calibrated_decision"].astype(np.int32)
            a_det = dec[anom_mask]
            n_fp = dec[norm_mask]
            seed_anom_det.append(a_det)
            seed_norm_fp.append(n_fp)

            rec_miss = int(((a_det == 0) & (p0_anom_det == 1)).sum())
            new_miss = int(((a_det == 1) & (p0_anom_det == 0)).sum())
            fn_arch = int((a_det == 0).sum())
            fn_p0 = int((p0_anom_det == 0).sum())
            assert rec_miss - new_miss == fn_arch - fn_p0

            rec_fp = int(((n_fp == 1) & (p0_norm_fp == 0)).sum())
            new_fp = int(((n_fp == 0) & (p0_norm_fp == 1)).sum())
            recovery_rows.append({
                "baseline": f"{arch}_seed{seed}",
                "fn_baseline": fn_arch, "fn_p0": fn_p0,
                "recovered_misses": rec_miss, "new_misses": new_miss, "net_miss_reduction": rec_miss - new_miss,
                "fp_baseline": int(n_fp.sum()), "fp_p0": int(p0_norm_fp.sum()),
                "recovered_fps": rec_fp, "new_fps": new_fp, "net_fp_reduction": rec_fp - new_fp,
            })

        # Persistent 3/3 misses & 3/3 FPs
        pers_miss_mask = np.stack(seed_anom_det, axis=0).sum(axis=0) == 0
        pers_fp_mask = np.stack(seed_norm_fp, axis=0).sum(axis=0) == 3
        recovery_rows.append({
            "baseline": f"{arch}_3of3_persistent",
            "fn_baseline": int(pers_miss_mask.sum()),
            "fn_p0": int((pers_miss_mask & (p0_anom_det == 0)).sum()),
            "recovered_misses": int((pers_miss_mask & (p0_anom_det == 1)).sum()),
            "new_misses": 0, "net_miss_reduction": int((pers_miss_mask & (p0_anom_det == 1)).sum()),
            "fp_baseline": int(pers_fp_mask.sum()),
            "fp_p0": int((pers_fp_mask & (p0_norm_fp == 1)).sum()),
            "recovered_fps": int((pers_fp_mask & (p0_norm_fp == 0)).sum()),
            "new_fps": 0, "net_fp_reduction": int((pers_fp_mask & (p0_norm_fp == 0)).sum()),
        })

    # 4. Matched visual examples (A0 s42, A3 s42, P0)
    a0_42 = np.load(ROOT_DIR / "runs/phase3d/predictions/A0_CNN_ONLY_seed42.npz", allow_pickle=False)
    a3_42 = np.load(ROOT_DIR / "runs/phase3d/predictions/A3_FIXED_FUSION_seed42.npz", allow_pickle=False)
    anom_indices = np.where(anom_mask)[0]
    norm_indices = np.where(norm_mask)[0]
    rec_ex = [i for i in anom_indices if a3_42["calibrated_decision"][i] == 0 and p0_dec[i] == 1]
    still_miss_ex = [i for i in anom_indices if a3_42["calibrated_decision"][i] == 0 and p0_dec[i] == 0]
    new_miss_ex = [i for i in anom_indices if a3_42["calibrated_decision"][i] == 1 and p0_dec[i] == 0]
    fp_ex = [i for i in norm_indices if a3_42["calibrated_decision"][i] == 1 and p0_dec[i] == 0]
    chosen = [
        ("Recovered Miss", rec_ex[0] if rec_ex else anom_indices[0]),
        ("Persistent Miss", still_miss_ex[0] if still_miss_ex else anom_indices[1]),
        ("Newly Missed", new_miss_ex[0] if new_miss_ex else anom_indices[2]),
        ("Recovered Normal FP", fp_ex[0] if fp_ex else norm_indices[0]),
    ]

    manifest = SplitManager.load_manifest(ROOT_DIR / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json")
    ds_root = ROOT_DIR / "mvtec_anomaly_detection"
    s_by_id = {s["sample_id"]: s for s in manifest["samples"]}
    tf_vis = PairedTransform(profile="test", image_size=224, normalize=False)
    fig, axes = plt.subplots(len(chosen), 5, figsize=(13, 2.5 * len(chosen)))
    for r_i, (lbl, idx) in enumerate(chosen):
        pil = Image.open(ds_root / s_by_id[gt_sids[idx]]["image_path"]).convert("RGB")
        img_t, _, _ = tf_vis(pil, None)
        axes[r_i, 0].imshow(np.transpose(img_t.numpy(), (1, 2, 0)))
        axes[r_i, 0].set_ylabel(f"{lbl}\n{gt_cats[idx]}/{gt_defs[idx]}", fontsize=8)
        axes[r_i, 1].imshow(gt_masks[idx], cmap="gray", vmin=0, vmax=1)
        axes[r_i, 2].imshow(a0_42["anomaly_map"][idx], cmap="hot", vmin=0, vmax=1)
        axes[r_i, 3].imshow(a3_42["anomaly_map"][idx], cmap="hot", vmin=0, vmax=1)
        p0m = p0_maps[idx]
        axes[r_i, 4].imshow(p0m / max(1e-6, float(p0m.max())), cmap="hot", vmin=0, vmax=1)
        for c_i, t in enumerate(["Input", "GT Mask", "A0 (s42)", "A3 (s42)", "P0 (norm vis)"]):
            axes[r_i, c_i].set_xticks([]); axes[r_i, c_i].set_yticks([])
            if r_i == 0:
                axes[r_i, c_i].set_title(t, fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_dir / "p0_vs_a0_a3_matched.png", dpi=160)
    plt.close(fig)

    # 5. Phase 4 label-readiness inventory (from P1 test_final real defect labels)
    p4_inv = []
    for cat in categories:
        cm = (gt_cats == cat) & (gt_lbls == 1)
        counts = Counter(gt_defs[cm].tolist())
        p4_inv.append({
            "category": cat,
            "num_defect_classes": len(counts),
            "total_anomalous": int(cm.sum()),
            "min_class_count": min(counts.values()),
            "max_class_count": max(counts.values()),
            "classes_ge_10": int(sum(1 for v in counts.values() if v >= 10)),
            "class_counts": dict(sorted(counts.items())),
        })

    def _wcsv(p: Path, rows: List[Dict[str, Any]]) -> None:
        with p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    _wcsv(docs_dir / "p0_per_category_results.csv", p0_cat_rows)
    _wcsv(docs_dir / "p0_per_defect_results.csv", p0_def_rows)
    _wcsv(docs_dir / "miss_and_fp_recovery.csv", recovery_rows)
    (docs_dir / "p0_summary_and_criteria.json").write_text(json.dumps({
        "p0_summary": p0_summary,
        "a3_3seed_mean": {"macro_pixel_ap": a3_mean_ap, "macro_aupro_ref_0_30": a3_mean_au30, "pooled_recall": a3_mean_rec, "macro_fpr": a3_mean_mfpr, "pooled_fpr": a3_mean_pfpr},
        "a0_3seed_mean": {"macro_pixel_ap": float(a0_sum["macro_pixel_aupr_mean"]), "macro_aupro_ref_0_30": float(a0_sum["macro_aupro_ref_0_30_mean"]), "pooled_recall": float(a0_sum["pooled_recall_mean"]), "macro_fpr": float(a0_sum["macro_fpr_mean"]), "pooled_fpr": float(a0_sum["pooled_fpr_mean"])},
        "decision_criteria": criteria,
    }, indent=2), encoding="utf-8")
    (docs_dir / "phase4_label_inventory.json").write_text(json.dumps(p4_inv, indent=2), encoding="utf-8")
    print("P0 Summary:", json.dumps(p0_summary, indent=2))
    print("Decision Criteria:", json.dumps(criteria, indent=2))


if __name__ == "__main__":
    main()

