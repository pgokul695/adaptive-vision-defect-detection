"""Phase 3E Comprehensive Audit: Reproducibility, Metric Verification, False-Alarm & Transfer Diagnosis."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import label as scipy_label
from sklearn.metrics import average_precision_score, confusion_matrix
import yaml

from model.data.split_manager import SplitManager
from model.data.transforms import PairedTransform
from model.metrics import pixel_level_aupro
from model.stage2.evaluator import OBJECT_CATEGORIES, TEXTURE_CATEGORIES

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
ARCHES = ["A0_CNN_ONLY", "A3_FIXED_FUSION", "A4_ADAPTIVE_FUSION", "A6_FILM"]
SEEDS = [42, 123, 456]


def independent_aupro_highres(pred_maps: np.ndarray, gt_masks: np.ndarray, max_fpr: float = 0.30, n_steps: int = 1000) -> Dict[str, Any]:
    """Independent high-resolution AUPRO@0.30 using quantile + linear thresholds to avoid coarse linear-step artifacts."""
    gt_bin = (gt_masks > 0.5).astype(np.uint8)
    if gt_bin.sum() == 0:
        return {"aupro": 1.0, "fprs": [0.0, max_fpr], "pros": [0.0, 1.0]}

    component_data = []
    num_regions_total = 0
    for i in range(len(gt_bin)):
        labeled, nf = scipy_label(gt_bin[i])
        if nf > 0:
            areas = np.bincount(labeled.ravel(), minlength=nf + 1)[1:].astype(np.float64)
            component_data.append((labeled, nf, areas))
            num_regions_total += nf
        else:
            component_data.append((None, 0, None))

    # Sample thresholds from both quantiles of pred_maps (dense where pixels live) and linear range
    flat = pred_maps.ravel()
    q_ths = np.quantile(flat, np.linspace(0.0, 1.0, n_steps))
    l_ths = np.linspace(float(flat.min()), float(flat.max()), 200)
    thresholds = np.unique(np.concatenate([q_ths, l_ths]))[::-1]  # high to low -> FPR 0 to 1

    num_neg = int((gt_bin == 0).sum())
    fprs, pros = [], []
    for th in thresholds:
        bp = pred_maps >= th
        fpr = float((bp & (gt_bin == 0)).sum() / max(1, num_neg))
        reg_sum = 0.0
        for i, (labeled, nf, areas) in enumerate(component_data):
            if nf > 0:
                act = labeled[bp[i]]
                if act.size > 0:
                    cnts = np.bincount(act, minlength=nf + 1)[1:].astype(np.float64)
                    reg_sum += (cnts / areas).sum()
        pro = float(reg_sum / max(1, num_regions_total))
        fprs.append(fpr)
        pros.append(pro)
        if fpr > max_fpr and len(fprs) > 10:
            break

    fprs_arr = np.asarray(fprs, dtype=np.float64)
    pros_arr = np.asarray(pros, dtype=np.float64)
    order = np.argsort(fprs_arr)
    fprs_arr = fprs_arr[order]
    pros_arr = pros_arr[order]

    valid = fprs_arr <= max_fpr
    if valid.sum() < 2:
        return {"aupro": 0.0, "fprs": [0.0, max_fpr], "pros": [0.0, 0.0]}

    # Linear interpolation at exact max_fpr if we crossed it
    if fprs_arr[-1] > max_fpr:
        idx_hi = int(np.searchsorted(fprs_arr, max_fpr))
        idx_lo = max(0, idx_hi - 1)
        f0, f1 = fprs_arr[idx_lo], fprs_arr[idx_hi]
        p0, p1 = pros_arr[idx_lo], pros_arr[idx_hi]
        p_end = p0 + (p1 - p0) * ((max_fpr - f0) / max(1e-12, f1 - f0))
    else:
        p_end = pros_arr[valid][-1]

    f_v = np.concatenate([[0.0], fprs_arr[valid], [max_fpr]])
    p_v = np.concatenate([[0.0], pros_arr[valid], [p_end]])
    trapz_fn = getattr(np, "trapezoid", getattr(np, "trapz", None))
    aupro = float(np.clip(trapz_fn(p_v, f_v) / max_fpr, 0.0, 1.0))
    return {"aupro": aupro, "fprs": f_v.tolist(), "pros": p_v.tolist()}


def main() -> None:
    out_dir = ROOT_DIR / "docs/phase3e"
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    gt = np.load(ROOT_DIR / "runs/phase3d/test_final_gt.npz", allow_pickle=False)
    gt_sids = gt["sample_id"].tolist()
    gt_cats = gt["category"].astype(str)
    gt_defs = gt["defect_type"].astype(str)
    gt_lbls = gt["label"].astype(np.int32)
    gt_masks = gt["gt_masks"].astype(np.uint8)
    categories = sorted(set(gt_cats.tolist()))

    calib_all = json.loads((ROOT_DIR / "docs/phase3d/calibration_artifacts.json").read_text(encoding="utf-8"))
    d_per_run = list(csv.DictReader((ROOT_DIR / "docs/phase3d/final_per_run_results.csv").open()))
    d_per_cat = list(csv.DictReader((ROOT_DIR / "docs/phase3d/final_per_category_results.csv").open()))

    # -------------------------------------------------------------------------
    # 1. Reconcile Benchmark Record (IDs, ordering, full-precision paired metrics)
    # -------------------------------------------------------------------------
    preds: Dict[str, Dict[str, np.ndarray]] = {}
    full_prec_runs: Dict[tuple, Dict[str, float]] = {}
    full_prec_cats: Dict[tuple, Dict[str, float]] = {}

    for arch in ARCHES:
        for seed in SEEDS:
            rk = f"{arch}_seed{seed}"
            npz = np.load(ROOT_DIR / "runs/phase3d/predictions" / f"{rk}.npz", allow_pickle=False)
            sids = npz["sample_id"].tolist()
            assert len(sids) == 1725 and len(set(sids)) == 1725, f"Bad ID count in {rk}"
            assert sids == gt_sids, f"ID ordering mismatch in {rk}"
            preds[rk] = {
                "scores": npz["anomaly_score"].astype(np.float64),
                "decisions": npz["calibrated_decision"].astype(np.int32),
                "maps": npz["anomaly_map"].astype(np.float32),
            }
            # Recompute unrounded per-category pixel_aupr, pixel_aupro_0_3, image_auroc, fpr, fnr
            cat_ap, cat_aupro100, cat_fpr, cat_fnr = [], [], [], []
            for c in categories:
                cm = gt_cats == c
                ap_c = float(average_precision_score(gt_masks[cm].reshape(-1), preds[rk]["maps"][cm].reshape(-1)))
                au_c = float(pixel_level_aupro(preds[rk]["maps"][cm], gt_masks[cm], max_step=100, max_fpr=0.30))
                tn, fp, fn, tp = confusion_matrix(gt_lbls[cm], preds[rk]["decisions"][cm], labels=[0, 1]).ravel()
                fpr_c = float(fp / max(1, fp + tn))
                fnr_c = float(fn / max(1, fn + tp))
                full_prec_cats[(arch, seed, c)] = {
                    "pixel_aupr": ap_c, "aupro_100": au_c, "fpr": fpr_c, "fnr": fnr_c,
                    "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
                }
                cat_ap.append(ap_c)
                cat_aupro100.append(au_c)
                cat_fpr.append(fpr_c)
                cat_fnr.append(fnr_c)
            full_prec_runs[(arch, seed)] = {
                "macro_pixel_aupr": float(np.mean(cat_ap)),
                "macro_aupro_100": float(np.mean(cat_aupro100)),
                "macro_fpr": float(np.mean(cat_fpr)),
                "macro_fnr": float(np.mean(cat_fnr)),
            }
            # Check match with Phase 3D CSV
            ref = next(r for r in d_per_run if r["arch"] == arch and int(r["seed"]) == seed)
            assert abs(full_prec_runs[(arch, seed)]["macro_pixel_aupr"] - float(ref["macro_pixel_aupr"])) < 2e-4

    # Paired full-precision diffs
    pairs = [
        ("A4_vs_A3", "A4_ADAPTIVE_FUSION", "A3_FIXED_FUSION"),
        ("A6_vs_A4", "A6_FILM", "A4_ADAPTIVE_FUSION"),
        ("A4_vs_A0", "A4_ADAPTIVE_FUSION", "A0_CNN_ONLY"),
        ("A3_vs_A0", "A3_FIXED_FUSION", "A0_CNN_ONLY"),
    ]
    reconciled_pairs = []
    for pname, a, b in pairs:
        for mk in ["macro_pixel_aupr", "macro_aupro_100", "macro_fpr"]:
            diffs = [full_prec_runs[(a, s)][mk] - full_prec_runs[(b, s)][mk] for s in SEEDS]
            md = float(np.mean(diffs))
            sd = float(np.std(diffs, ddof=1))
            reconciled_pairs.append({
                "comparison": pname, "metric": mk,
                "diff_s42": round(diffs[0], 6), "diff_s123": round(diffs[1], 6), "diff_s456": round(diffs[2], 6),
                "mean_diff": round(md, 6), "paired_std": round(sd, 6),
                "abs_mean_over_sd": round(abs(md) / max(1e-12, sd), 4),
                "exceeds_1_sd": bool(abs(md) > sd),
            })

    # -------------------------------------------------------------------------
    # 2. Independently Verify Localization Metrics (100-step vs High-Res AUPRO)
    # -------------------------------------------------------------------------
    aupro_comp_rows = []
    a0_cat_curves, a3_cat_curves = {}, {}
    for arch in ["A0_CNN_ONLY", "A3_FIXED_FUSION", "A4_ADAPTIVE_FUSION", "A6_FILM"]:
        for seed in SEEDS:
            rk = f"{arch}_seed{seed}"
            hr_vals, lin_vals = [], []
            for c in categories:
                cm = gt_cats == c
                res_hr = independent_aupro_highres(preds[rk]["maps"][cm], gt_masks[cm], max_fpr=0.30, n_steps=600)
                lin_v = full_prec_cats[(arch, seed, c)]["aupro_100"]
                hr_vals.append(res_hr["aupro"])
                lin_vals.append(lin_v)
                if seed == 42 and arch == "A0_CNN_ONLY":
                    a0_cat_curves[c] = res_hr
                if seed == 42 and arch == "A3_FIXED_FUSION":
                    a3_cat_curves[c] = res_hr
                if seed == 42 and arch in ("A0_CNN_ONLY", "A3_FIXED_FUSION"):
                    aupro_comp_rows.append({
                        "arch": arch, "seed": seed, "category": c,
                        "pixel_aupr": round(full_prec_cats[(arch, seed, c)]["pixel_aupr"], 4),
                        "aupro_100_linear": round(lin_v, 4),
                        "aupro_highres": round(res_hr["aupro"], 4),
                        "delta_hr_minus_100": round(res_hr["aupro"] - lin_v, 4),
                    })
            full_prec_runs[(arch, seed)]["macro_aupro_highres"] = float(np.mean(hr_vals))
            print(f"[AUPRO-CHECK] {rk}: 100-step={np.mean(lin_vals):.4f} vs high-res={np.mean(hr_vals):.4f}")

    # Plot PRO curves for A0 vs A3 across 15 categories (seed 42)
    fig, axes = plt.subplots(3, 5, figsize=(16, 9), sharex=True, sharey=True)
    for idx, c in enumerate(categories):
        ax = axes[idx // 5, idx % 5]
        ax.plot(a0_cat_curves[c]["fprs"], a0_cat_curves[c]["pros"], label=f"A0 ({a0_cat_curves[c]['aupro']:.2f})", linewidth=1.6)
        ax.plot(a3_cat_curves[c]["fprs"], a3_cat_curves[c]["pros"], label=f"A3 ({a3_cat_curves[c]['aupro']:.2f})", linewidth=1.6)
        ax.set_title(c, fontsize=9)
        ax.legend(fontsize=7, loc="lower right")
        ax.grid(alpha=0.25)
    fig.suptitle("Independent High-Resolution PRO Curves (FPR ≤ 0.30, Seed 42): A0_CNN_ONLY vs A3_FIXED_FUSION", fontsize=12)
    fig.tight_layout()
    fig.savefig(fig_dir / "pro_curves_a0_vs_a3.png", dpi=160)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # 3. Explain False-Positive Gap (calib_nominal vs VN vs test_final normals)
    # -------------------------------------------------------------------------
    c2_runs = list(csv.DictReader((ROOT_DIR / "docs/phase3c2/phase3c2_per_run_results.csv").open()))
    fp_summary_rows = []
    for arch in ARCHES:
        for seed in SEEDS:
            rk = f"{arch}_seed{seed}"
            cal = calib_all["runs"][rk]
            norm_mask = gt_lbls == 0
            anom_mask = gt_lbls == 1
            test_rej = int(preds[rk]["decisions"][norm_mask].sum())
            test_tot = int(norm_mask.sum())
            test_det = int(preds[rk]["decisions"][anom_mask].sum())
            test_anom_tot = int(anom_mask.sum())
            vn_row = next(r for r in c2_runs if r["arch"] == arch and int(r["seed"]) == seed and r["ckpt"] == "endpoint_5460" and r["suite"] == "VN")
            fp_summary_rows.append({
                "arch": arch, "seed": seed,
                "img_thr": cal["global_image_threshold"],
                "calib_emp_fpr": cal["global_empirical_calib_fpr"],
                "vn_rejected": int(vn_row["vn_rejected_count"]),
                "vn_total": int(vn_row["vn_total_count"]),
                "vn_pooled_fpr": round(float(vn_row["vn_img_fpr"]), 4),
                "test_norm_rejected": test_rej,
                "test_norm_total": test_tot,
                "test_pooled_fpr": round(test_rej / test_tot, 4),
                "test_macro_fpr": round(full_prec_runs[(arch, seed)]["macro_fpr"], 4),
                "test_anom_detected": test_det,
                "test_anom_total": test_anom_tot,
                "test_anom_missed": test_anom_tot - test_det,
                "test_anom_recall": round(test_det / test_anom_tot, 4),
            })

    # Per-category false alarms across 12 runs (average rejected/total and calib count)
    cat_fp_rows = []
    for c in categories:
        cm = gt_cats == c
        norm_c = int((gt_lbls[cm] == 0).sum())
        cal_n = calib_all["runs"]["A0_CNN_ONLY_seed42"]["per_category"][c]["num_samples"]
        mean_fp = np.mean([full_prec_cats[(a, s, c)]["fp"] for a in ARCHES for s in SEEDS])
        mean_fpr = np.mean([full_prec_cats[(a, s, c)]["fpr"] for a in ARCHES for s in SEEDS])
        cat_fp_rows.append({
            "category": c,
            "calib_n": cal_n,
            "min_calib_granularity": round(1.0 / max(1, cal_n), 4),
            "test_normal_n": norm_c,
            "mean_fp_across_12_runs": round(float(mean_fp), 2),
            "mean_fpr_across_12_runs": round(float(mean_fpr), 4),
        })

    # -------------------------------------------------------------------------
    # 4. Synthetic vs Real Per-Category Transfer & Deterministic Failure Modes
    # -------------------------------------------------------------------------
    c2_cats = list(csv.DictReader((ROOT_DIR / "docs/phase3c2/phase3c2_per_category_results.csv").open()))
    transfer_cat_rows = []
    for c in categories:
        cm = gt_cats == c
        prev = float(gt_masks[cm].mean())
        row_t: Dict[str, Any] = {"category": c, "real_pos_pixel_pct": round(prev * 100.0, 3)}
        for a in ARCHES:
            v1_ap = np.mean([float(r["pixel_aupr"]) for r in c2_cats if r["ckpt"] == "endpoint_5460" and r["suite"] == "V1" and r["arch"] == a and r["category"] == c])
            rl_ap = np.mean([full_prec_cats[(a, s, c)]["pixel_aupr"] for s in SEEDS])
            short = a.split("_")[0]
            row_t[f"{short}_v1_ap"] = round(float(v1_ap), 4)
            row_t[f"{short}_real_ap"] = round(float(rl_ap), 4)
            row_t[f"{short}_gap"] = round(float(rl_ap - v1_ap), 4)
        transfer_cat_rows.append(row_t)

    # Save CSVs & JSONs
    def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    _write_csv(out_dir / "reconciled_paired_metrics.csv", reconciled_pairs)
    _write_csv(out_dir / "aupro_verification_seed42.csv", aupro_comp_rows)
    _write_csv(out_dir / "false_alarm_and_recall_summary.csv", fp_summary_rows)
    _write_csv(out_dir / "per_category_false_alarms.csv", cat_fp_rows)
    _write_csv(out_dir / "per_category_transfer.csv", transfer_cat_rows)

    # Summary JSON for quick inspection
    summary = {
        "id_reconciliation_passed": True,
        "num_runs_verified": 12,
        "num_ids_per_run": 1725,
        "aupro_comparison_mean_over_12_runs": {
            a: {
                "100_step_linear": round(float(np.mean([full_prec_runs[(a, s)]["macro_aupro_100"] for s in SEEDS])), 4),
                "high_res_600_quantile": round(float(np.mean([full_prec_runs[(a, s)]["macro_aupro_highres"] for s in SEEDS])), 4),
            }
            for a in ARCHES
        },
        "reconciled_paired": reconciled_pairs,
    }
    (out_dir / "audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Phase 3E audit script complete.")


if __name__ == "__main__":
    main()

