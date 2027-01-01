"""Phase 8L — Post-Hoc Exploratory Audit of Sealed VisA Step B Results (CPU-only).

Reads ONLY sealed Step B predictions, private_test_key.json, VisA_20220922.tar
masks, step_a_thresholds_lock.json, and step_b_scores.json. Zero new inference,
training, calibration, or threshold sweeps.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import resource
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score

from model.stage2.phase8k_fit_step_a import ARMS, CATEGORIES, MAX_RSS_HARD_STOP_BYTES
from model.stage2.phase8k_score_step_b import (
    binarize_raw_mask,
    load_tar_mask_bytes,
    stratified_bootstrap_ci,
    verify_prediction_seal,
)


def size_tier(area_frac: float) -> str:
    if area_frac <= 0.005:
        return "tiny_le_0.5pct"
    if area_frac <= 0.02:
        return "small_0.5_to_2pct"
    if area_frac <= 0.10:
        return "medium_2_to_10pct"
    return "large_gt_10pct"


def run_phase8l_audit(root: Path) -> dict[str, Any]:
    docs_8l = root / "docs/phase8l"
    docs_8l.mkdir(parents=True, exist_ok=True)

    seal_path = root / "docs/phase8k/step_b_prediction_seal.json"
    seal = verify_prediction_seal(root, seal_path)
    th_lock = json.loads((root / "docs/phase8k/step_a_thresholds_lock.json").read_text(encoding="utf-8"))
    step_b_scores = json.loads((root / "docs/phase8k/step_b_scores.json").read_text(encoding="utf-8"))
    priv_key = json.loads((root / "runs/phase8k/step_b_private/private_test_key.json").read_text(encoding="utf-8"))
    key_by_opaque = {r["opaque_id"]: r for r in priv_key["records"]}

    mask_relpaths = {r["mask_relpath"] for r in priv_key["records"] if r["label"] != "normal"}
    tar_masks = load_tar_mask_bytes(root / "runs/phase8k/raw/VisA_20220922.tar", mask_relpaths)

    # Verify confusion matrices & 2,162 IDs per arm
    confusion: dict[str, dict[str, int]] = {}
    per_cat_ap: dict[str, dict[str, np.ndarray]] = {arm: {} for arm in ARMS}
    per_cat_tiny: dict[str, dict[str, np.ndarray]] = {arm: {} for arm in ARMS}
    per_cat_dec: dict[str, dict[str, np.ndarray]] = {arm: {} for arm in ARMS}
    per_cat_y: dict[str, np.ndarray] = {}
    per_cat_sc_g3: dict[str, np.ndarray] = {}
    per_cat_area: dict[str, np.ndarray] = {}
    per_cat_def_ids: dict[str, list[str]] = {}

    for arm in ARMS:
        tp = fp = tn = fn = 0
        seen_ids: set[str] = set()
        for cat in CATEGORIES:
            meta = json.loads(Path(seal["shards"][arm][cat]["meta_path"]).read_text(encoding="utf-8"))
            sids = meta["sample_ids"]
            seen_ids.update(sids)
            decs = np.array(meta["decisions"], dtype=np.int32)
            y = np.array([0 if key_by_opaque[s]["label"] == "normal" else 1 for s in sids], dtype=np.int32)
            tp += int(((y == 1) & (decs == 1)).sum())
            fp += int(((y == 0) & (decs == 1)).sum())
            tn += int(((y == 0) & (decs == 0)).sum())
            fn += int(((y == 1) & (decs == 0)).sum())
            per_cat_dec[arm][cat] = decs
            if arm == "G3_J3":
                per_cat_y[cat] = y
                per_cat_sc_g3[cat] = np.array(meta["scores"], dtype=np.float64)
        assert len(seen_ids) == 2162
        confusion[arm] = {"tp": tp, "fn": fn, "fp": fp, "tn": tn}
        assert confusion[arm]["tp"] == step_b_scores["arms"][arm]["tp"]
        assert confusion[arm]["fp"] == step_b_scores["arms"][arm]["fp"]

    # Process 1 category at a time to compute per-defective-image native AP and area_frac
    for cat in CATEGORIES:
        z_by_arm = {arm: np.load(seal["shards"][arm][cat]["npz_path"], allow_pickle=False) for arm in ARMS}
        sids = [str(s) for s in z_by_arm["G3_J3"]["sample_ids"]]
        for arm in ARMS[1:]:
            assert [str(s) for s in z_by_arm[arm]["sample_ids"]] == sids

        def_indices = [i for i, s in enumerate(sids) if key_by_opaque[s]["label"] != "normal"]
        per_cat_def_ids[cat] = [sids[i] for i in def_indices]
        areas = np.empty(len(def_indices), dtype=np.float64)
        aps_arm = {arm: np.empty(len(def_indices), dtype=np.float64) for arm in ARMS}

        for j, idx in enumerate(def_indices):
            sid = sids[idx]
            rec = key_by_opaque[sid]
            with Image.open(rec["staged_image_path"]) as im:
                w, h = im.size
            raw_m = cv2.imdecode(
                np.frombuffer(tar_masks[rec["mask_relpath"].lstrip("./")], np.uint8), cv2.IMREAD_UNCHANGED
            )
            gt = binarize_raw_mask(raw_m)
            areas[j] = float(gt.mean())
            gt_flat = gt.ravel()
            for arm in ARMS:
                amap = cv2.resize(z_by_arm[arm]["maps_448"][idx], (w, h), interpolation=cv2.INTER_LINEAR)
                aps_arm[arm][j] = float(average_precision_score(gt_flat, amap.ravel()))

        per_cat_area[cat] = areas
        tiny_mask = areas <= 0.005
        for arm in ARMS:
            per_cat_ap[arm][cat] = aps_arm[arm]
            per_cat_tiny[arm][cat] = aps_arm[arm][tiny_mask]
            z_by_arm[arm].close()
        gc.collect()
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        if rss > MAX_RSS_HARD_STOP_BYTES:
            raise MemoryError(f"RSS {rss} > 8 GiB hard stop")

    # 1. Paired comparisons across 12 products + macro + tiny/non-tiny + transitions
    contrasts = [
        ("ADAPTIVE_SPATIAL_minus_LEARNED_PRODUCT", "ADAPTIVE_SPATIAL", "LEARNED_PRODUCT"),
        ("ADAPTIVE_SPATIAL_minus_ADAPTIVE_SHUFFLED", "ADAPTIVE_SPATIAL", "ADAPTIVE_SHUFFLED"),
        ("ADAPTIVE_SPATIAL_minus_G3_J3", "ADAPTIVE_SPATIAL", "G3_J3"),
        ("LEARNED_PRODUCT_minus_G3_J3", "LEARNED_PRODUCT", "G3_J3"),
    ]
    paired_rows: list[dict[str, Any]] = []
    lopo_rows: list[dict[str, Any]] = []
    contrast_summary: dict[str, Any] = {}

    for cname, a_arm, b_arm in contrasts:
        diffs_all = {c: per_cat_ap[a_arm][c] - per_cat_ap[b_arm][c] for c in CATEGORIES}
        obs, lo, hi = stratified_bootstrap_ci(diffs_all, n_boot=2000, seed=42)
        diffs_tiny = {c: per_cat_tiny[a_arm][c] - per_cat_tiny[b_arm][c] for c in CATEGORIES if len(per_cat_tiny[a_arm][c]) > 0}
        t_obs, t_lo, t_hi = stratified_bootstrap_ci(diffs_tiny, n_boot=2000, seed=42)
        diffs_nontiny = {
            c: (per_cat_ap[a_arm][c][per_cat_area[c] > 0.005] - per_cat_ap[b_arm][c][per_cat_area[c] > 0.005])
            for c in CATEGORIES
            if (per_cat_area[c] > 0.005).any()
        }
        nt_obs, nt_lo, nt_hi = stratified_bootstrap_ci(diffs_nontiny, n_boot=2000, seed=42)

        cat_wins = cat_losses = cat_ties = 0
        for c in CATEGORIES:
            d = diffs_all[c]
            mean_d = float(d.mean())
            if mean_d > 1e-4:
                cat_wins += 1
            elif mean_d < -1e-4:
                cat_losses += 1
            else:
                cat_ties += 1
            w = int((d > 1e-4).sum())
            l = int((d < -1e-4).sum())
            t = int((np.abs(d) <= 1e-4).sum())
            y = per_cat_y[c]
            da = per_cat_dec[a_arm][c][y == 1]
            db = per_cat_dec[b_arm][c][y == 1]
            paired_rows.append({
                "contrast": cname,
                "category": c,
                "n_def": len(d),
                "mean_ap_diff": round(mean_d, 6),
                "img_wins": w,
                "img_losses": l,
                "img_ties": t,
                "tiny_mean_diff": round(float(diffs_tiny[c].mean()), 6) if c in diffs_tiny else None,
                "nontiny_mean_diff": round(float(diffs_nontiny[c].mean()), 6) if c in diffs_nontiny else None,
                "both_tp": int(((da == 1) & (db == 1)).sum()),
                "a_only_tp": int(((da == 1) & (db == 0)).sum()),
                "b_only_tp": int(((da == 0) & (db == 1)).sum()),
                "both_fn": int(((da == 0) & (db == 0)).sum()),
            })

            # LOPO excluding category c
            rem = {k: diffs_all[k] for k in CATEGORIES if k != c}
            l_obs, l_lo, l_hi = stratified_bootstrap_ci(rem, n_boot=2000, seed=42)
            lopo_rows.append({
                "contrast": cname,
                "excluded_category": c,
                "lopo_mean_ap_diff": round(l_obs, 6),
                "lopo_ci_low": round(l_lo, 6),
                "lopo_ci_high": round(l_hi, 6),
            })

        contrast_summary[cname] = {
            "macro_diff": obs,
            "ci95": [lo, hi],
            "tiny_macro_diff": t_obs,
            "tiny_ci95": [t_lo, t_hi],
            "nontiny_macro_diff": nt_obs,
            "nontiny_ci95": [nt_lo, nt_hi],
            "product_wins_losses_ties_1e4": [cat_wins, cat_losses, cat_ties],
        }

    # 2. Diagnose G3_J3's 427 misses
    missed_rows: list[dict[str, Any]] = []
    tier_stats: dict[str, dict[str, int]] = {}
    miss_near_thresh = 0
    miss_deep_nom = 0
    miss_good_loc = 0
    miss_poor_loc = 0
    all_def_aps, tp_aps, fn_aps = [], [], []
    tp_ranks, fn_ranks, tn_ranks, fp_ranks = [], [], [], []
    tp_margins, fn_margins, tn_margins, fp_margins = [], [], [], []

    for cat in CATEGORIES:
        th_info = th_lock["thresholds"]["G3_J3"][cat]
        tau = float(th_info["tau"])
        cal_sc = np.sort(np.array(th_info["calib_scores"], dtype=np.float64))
        y = per_cat_y[cat]
        sc = per_cat_sc_g3[cat]
        decs = per_cat_dec["G3_J3"][cat]
        areas = per_cat_area[cat]
        aps = per_cat_ap["G3_J3"][cat]

        def_ptr = 0
        cat_miss_by_tier: dict[str, int] = {}
        cat_tot_by_tier: dict[str, int] = {}
        for i in range(len(y)):
            rank = int(np.searchsorted(cal_sc, sc[i], side="right"))  # 0..59
            margin = float(sc[i] - tau)
            if y[i] == 1:
                ap_i = float(aps[def_ptr])
                area_i = float(areas[def_ptr])
                tier = size_tier(area_i)
                cat_tot_by_tier[tier] = cat_tot_by_tier.get(tier, 0) + 1
                all_def_aps.append(ap_i)
                if decs[i] == 1:
                    tp_aps.append(ap_i)
                    tp_ranks.append(rank)
                    tp_margins.append(margin)
                else:
                    fn_aps.append(ap_i)
                    fn_ranks.append(rank)
                    fn_margins.append(margin)
                    cat_miss_by_tier[tier] = cat_miss_by_tier.get(tier, 0) + 1
                    if margin >= -0.5 or rank >= 50:
                        miss_near_thresh += 1
                    else:
                        miss_deep_nom += 1
                    if ap_i >= 0.50:
                        miss_good_loc += 1
                    elif ap_i < 0.20:
                        miss_poor_loc += 1
                def_ptr += 1
            else:
                if decs[i] == 1:
                    fp_ranks.append(rank)
                    fp_margins.append(margin)
                else:
                    tn_ranks.append(rank)
                    tn_margins.append(margin)

        for t_name, t_tot in sorted(cat_tot_by_tier.items()):
            t_miss = cat_miss_by_tier.get(t_name, 0)
            missed_rows.append({
                "category": cat,
                "size_tier": t_name,
                "total_defects": t_tot,
                "missed_fn": t_miss,
                "detected_tp": t_tot - t_miss,
                "miss_rate": round(t_miss / t_tot, 4),
            })
            st = tier_stats.setdefault(t_name, {"total": 0, "missed": 0})
            st["total"] += t_tot
            st["missed"] += t_miss

    with open(docs_8l / "paired_comparisons.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(paired_rows[0].keys()))
        w.writeheader()
        w.writerows(paired_rows)

    with open(docs_8l / "leave_one_product_out.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(lopo_rows[0].keys()))
        w.writeheader()
        w.writerows(lopo_rows)

    with open(docs_8l / "missed_defects_audit.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(missed_rows[0].keys()))
        w.writeheader()
        w.writerows(missed_rows)

    summary = {
        "confusion_matrices": confusion,
        "contrasts": contrast_summary,
        "g3_missed_diagnosis": {
            "total_missed": len(fn_aps),
            "near_threshold_misses_margin_ge_neg0p5_or_rank_ge_50": miss_near_thresh,
            "deep_nominal_misses": miss_deep_nom,
            "missed_with_ap_ge_0p50": miss_good_loc,
            "missed_with_ap_lt_0p20": miss_poor_loc,
            "mean_ap_all_defects": float(np.mean(all_def_aps)),
            "mean_ap_detected_tp": float(np.mean(tp_aps)),
            "mean_ap_missed_fn": float(np.mean(fn_aps)),
            "median_calib_rank": {
                "tp": float(np.median(tp_ranks)),
                "fn": float(np.median(fn_ranks)),
                "fp": float(np.median(fp_ranks)),
                "tn": float(np.median(tn_ranks)),
            },
            "median_margin_score_minus_tau": {
                "tp": float(np.median(tp_margins)),
                "fn": float(np.median(fn_margins)),
                "fp": float(np.median(fp_margins)),
                "tn": float(np.median(tn_margins)),
            },
            "by_size_tier": tier_stats,
        },
        "peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / (1024 ** 3), 3),
    }
    (docs_8l / "audit_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8L CPU-only post-hoc VisA audit")
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    res = run_phase8l_audit(args.root.resolve())
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

