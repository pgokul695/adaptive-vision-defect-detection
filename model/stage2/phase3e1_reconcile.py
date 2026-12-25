"""Phase 3E.1 Sections 3 & 4: Reconcile all 180 rows (12 runs x 15 cats) and operational errors."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix

from model.metrics import pixel_level_aupro
from model.stage2.aupro_reference import compute_reference_aupro

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
ARCHES = ["A0_CNN_ONLY", "A3_FIXED_FUSION", "A4_ADAPTIVE_FUSION", "A6_FILM"]
SEEDS = [42, 123, 456]


def main() -> None:
    out_dir = ROOT_DIR / "docs/phase3e1"
    out_dir.mkdir(parents=True, exist_ok=True)

    gt = np.load(ROOT_DIR / "runs/phase3d/test_final_gt.npz", allow_pickle=False)
    gt_sids = gt["sample_id"].tolist()
    gt_cats = gt["category"].astype(str)
    gt_lbls = gt["label"].astype(np.int32)
    gt_masks = gt["gt_masks"].astype(np.uint8)
    categories = sorted(set(gt_cats.tolist()))

    assert len(gt_sids) == 1725
    assert int((gt_lbls == 0).sum()) == 467
    assert int((gt_lbls == 1).sum()) == 1258

    calib_all = json.loads((ROOT_DIR / "docs/phase3d/calibration_artifacts.json").read_text(encoding="utf-8"))

    rows_180: List[Dict[str, Any]] = []
    run_rows: List[Dict[str, Any]] = []
    fa_rows: List[Dict[str, Any]] = []
    run_metrics: Dict[tuple, Dict[str, float]] = {}

    # Track per-architecture unique image failure counts across 3 seeds
    arch_decisions: Dict[str, List[np.ndarray]] = {a: [] for a in ARCHES}

    for arch in ARCHES:
        for seed in SEEDS:
            rk = f"{arch}_seed{seed}"
            npz = np.load(ROOT_DIR / "runs/phase3d/predictions" / f"{rk}.npz", allow_pickle=False)
            assert npz["sample_id"].tolist() == gt_sids
            scores = npz["anomaly_score"].astype(np.float64)
            maps = npz["anomaly_map"].astype(np.float32)
            assert maps.dtype == np.float32 and maps.shape == (1725, 224, 224)

            img_thr = float(calib_all["runs"][rk]["global_image_threshold"])
            decisions = (scores >= img_thr).astype(np.int32)
            assert np.array_equal(decisions, npz["calibrated_decision"].astype(np.int32)), f"Decision mismatch in {rk}"
            arch_decisions[arch].append(decisions)

            c_ap, c_au100, c_ref30, c_ref30_c8, c_ref05, c_fpr, c_fnr = [], [], [], [], [], [], []
            tot_tp = tot_fp = tot_tn = tot_fn = 0
            wc_fp = 0

            for cat in categories:
                cm = gt_cats == cat
                m_c = maps[cm]
                g_c = gt_masks[cm]
                l_c = gt_lbls[cm]
                d_c = decisions[cm]

                ap_c = float(average_precision_score(g_c.reshape(-1), m_c.reshape(-1)))
                au100_c = float(pixel_level_aupro(m_c, g_c, max_step=100, max_fpr=0.30))
                ref30_c = compute_reference_aupro(m_c, g_c, max_fpr=0.30, connectivity=4)["aupro"]
                ref30_c8 = compute_reference_aupro(m_c, g_c, max_fpr=0.30, connectivity=8)["aupro"]
                ref05_c = compute_reference_aupro(m_c, g_c, max_fpr=0.05, connectivity=4)["aupro"]

                tn, fp, fn, tp = confusion_matrix(l_c, d_c, labels=[0, 1]).ravel()
                fpr_c = float(fp / max(1, fp + tn))
                fnr_c = float(fn / max(1, fn + tp))

                tot_tp += int(tp); tot_fp += int(fp); tot_tn += int(tn); tot_fn += int(fn)
                if cat in ("wood", "cable"):
                    wc_fp += int(fp)

                rows_180.append({
                    "arch": arch, "seed": seed, "category": cat,
                    "n_normal": int((l_c == 0).sum()), "n_anom": int((l_c == 1).sum()),
                    "pixel_aupr": round(ap_c, 6),
                    "aupro_100_linear": round(au100_c, 6),
                    "aupro_ref_0_30": round(ref30_c, 6),
                    "aupro_ref_0_30_conn8": round(ref30_c8, 6),
                    "aupro_ref_0_05": round(ref05_c, 6),
                    "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
                    "fpr": round(fpr_c, 6), "fnr": round(fnr_c, 6),
                })
                c_ap.append(ap_c); c_au100.append(au100_c)
                c_ref30.append(ref30_c); c_ref30_c8.append(ref30_c8); c_ref05.append(ref05_c)
                c_fpr.append(fpr_c); c_fnr.append(fnr_c)

            assert tot_tn + tot_fp == 467 and tot_tp + tot_fn == 1258
            rm = {
                "macro_pixel_aupr": float(np.mean(c_ap)),
                "macro_aupro_100_linear": float(np.mean(c_au100)),
                "macro_aupro_ref_0_30": float(np.mean(c_ref30)),
                "macro_aupro_ref_0_30_conn8": float(np.mean(c_ref30_c8)),
                "macro_aupro_ref_0_05": float(np.mean(c_ref05)),
                "macro_fpr": float(np.mean(c_fpr)),
                "pooled_fpr": float(tot_fp / 467.0),
                "macro_fnr": float(np.mean(c_fnr)),
                "pooled_recall": float(tot_tp / 1258.0),
            }
            run_metrics[(arch, seed)] = rm
            run_rows.append({"arch": arch, "seed": seed, **{k: round(v, 6) for k, v in rm.items()}})
            fa_rows.append({
                "arch": arch, "seed": seed, "img_thr": img_thr,
                "tn": tot_tn, "fp": tot_fp, "fn": tot_fn, "tp": tot_tp,
                "pooled_fpr": round(rm["pooled_fpr"], 6),
                "macro_fpr": round(rm["macro_fpr"], 6),
                "wood_cable_fp": wc_fp,
                "wood_cable_fp_share": round(wc_fp / max(1, tot_fp), 6),
                "pooled_recall": round(rm["pooled_recall"], 6),
            })
            print(f"[RECON] {rk}: pixAP={rm['macro_pixel_aupr']:.4f} au100={rm['macro_aupro_100_linear']:.4f} ref30={rm['macro_aupro_ref_0_30']:.4f} ref05={rm['macro_aupro_ref_0_05']:.4f} wc_share={wc_fp}/{tot_fp}")

    assert len(rows_180) == 180

    # Architecture summary (mean & sample SD over 3 seeds)
    arch_sum_rows = []
    for arch in ARCHES:
        r = {"arch": arch}
        for mk in ["macro_pixel_aupr", "macro_aupro_100_linear", "macro_aupro_ref_0_30", "macro_aupro_ref_0_30_conn8", "macro_aupro_ref_0_05", "pooled_fpr", "macro_fpr", "pooled_recall"]:
            vals = [run_metrics[(arch, s)][mk] for s in SEEDS]
            r[f"{mk}_mean"] = round(float(np.mean(vals)), 6)
            r[f"{mk}_sd"] = round(float(np.std(vals, ddof=1)), 6)
        arch_sum_rows.append(r)

    # Paired deltas: A3-A0, A4-A3, A6-A4, A6-A3
    pairs = [
        ("A3_minus_A0", "A3_FIXED_FUSION", "A0_CNN_ONLY"),
        ("A4_minus_A3", "A4_ADAPTIVE_FUSION", "A3_FIXED_FUSION"),
        ("A6_minus_A4", "A6_FILM", "A4_ADAPTIVE_FUSION"),
        ("A6_minus_A3", "A6_FILM", "A3_FIXED_FUSION"),
    ]
    paired_rows = []
    for pname, a, b in pairs:
        for mk in ["macro_pixel_aupr", "macro_aupro_100_linear", "macro_aupro_ref_0_30", "macro_aupro_ref_0_05"]:
            diffs = [run_metrics[(a, s)][mk] - run_metrics[(b, s)][mk] for s in SEEDS]
            paired_rows.append({
                "comparison": pname, "metric": mk,
                "delta_s42": round(diffs[0], 6), "delta_s123": round(diffs[1], 6), "delta_s456": round(diffs[2], 6),
                "mean_delta": round(float(np.mean(diffs)), 6),
                "paired_sd": round(float(np.std(diffs, ddof=1)), 6),
            })

    # Unique image failure persistence across 3 seeds
    persist_rows = []
    norm_idx = gt_lbls == 0
    anom_idx = gt_lbls == 1
    for arch in ARCHES:
        decs = np.stack(arch_decisions[arch], axis=0)  # (3, 1725)
        fp_counts = decs[:, norm_idx].sum(axis=0)  # 0..3
        fn_counts = (1 - decs[:, anom_idx]).sum(axis=0)  # 0..3
        persist_rows.append({
            "arch": arch,
            "norm_total": int(norm_idx.sum()),
            "norm_fp_0_of_3": int((fp_counts == 0).sum()),
            "norm_fp_1_or_2_of_3": int(((fp_counts == 1) | (fp_counts == 2)).sum()),
            "norm_fp_3_of_3": int((fp_counts == 3).sum()),
            "anom_total": int(anom_idx.sum()),
            "anom_fn_0_of_3": int((fn_counts == 0).sum()),
            "anom_fn_1_or_2_of_3": int(((fn_counts == 1) | (fn_counts == 2)).sum()),
            "anom_fn_3_of_3": int((fn_counts == 3).sum()),
        })

    def _wcsv(p: Path, rows: List[Dict[str, Any]]) -> None:
        with p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    _wcsv(out_dir / "reconciled_180_rows.csv", rows_180)
    _wcsv(out_dir / "reconciled_12_runs.csv", run_rows)
    _wcsv(out_dir / "reconciled_arch_summary.csv", arch_sum_rows)
    _wcsv(out_dir / "reconciled_paired_deltas.csv", paired_rows)
    _wcsv(out_dir / "false_alarm_reconciliation.csv", fa_rows)
    _wcsv(out_dir / "failure_persistence_unique_images.csv", persist_rows)
    print("Phase 3E.1 reconciliation complete.")


if __name__ == "__main__":
    main()

