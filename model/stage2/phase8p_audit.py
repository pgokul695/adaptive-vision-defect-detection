"""Phase 8P — CPU-Only Paired Audit of Two-Output Pipeline P1 (A decision + C map).

Reads ONLY archived Phase 8M/8N/8O maps, thresholds, and resource profiles.
Zero GPU use, zero new inference, zero threshold tuning.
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
from sklearn.metrics import average_precision_score

from model.stage2.phase8m_run import size_tier, topk_mean_score
from tests.test_phase8n_tiled import seam_mask_896

ROOT = Path(__file__).resolve().parents[2]
AD1_DIR = ROOT / "mvtec_anomaly_detection"
RUNS_8M = ROOT / "runs/phase8m"
RUNS_8N = ROOT / "runs/phase8n"
RUNS_8O = ROOT / "runs/phase8o"
DOCS_8O = ROOT / "docs/phase8o"
DOCS_8P = ROOT / "docs/phase8p"
CATS = ["screw", "cable", "grid", "capsule", "wood"]


def detection_weighted_utility(aps: np.ndarray, det: np.ndarray) -> np.ndarray:
    return np.where(det > 0, aps, 0.0).astype(np.float64)


def oracle_better_ap(aps_a: np.ndarray, aps_c: np.ndarray) -> np.ndarray:
    return np.maximum(aps_a, aps_c).astype(np.float64)


def _bootstrap_paired_diff(
    vals_by_cat: dict[str, tuple[np.ndarray, np.ndarray, list[str]]],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Product-stratified source-grouped bootstrap for paired per-image differences."""
    rng = np.random.Generator(np.random.PCG64(seed))
    active_cats = [c for c in CATS if c in vals_by_cat and len(vals_by_cat[c][0]) > 0]
    if not active_cats:
        return {"macro_diff": None, "pooled_diff": None, "macro_ci95": None, "pooled_ci95": None}

    grouped: dict[str, list[np.ndarray]] = {}
    for c in active_cats:
        _, _, grps = vals_by_cat[c]
        by_g: dict[str, list[int]] = {}
        for i, g in enumerate(grps):
            by_g.setdefault(g, []).append(i)
        grouped[c] = [np.array(v, dtype=np.int32) for v in by_g.values()]

    obs_cat_a = [float(vals_by_cat[c][0].mean()) for c in active_cats]
    obs_cat_b = [float(vals_by_cat[c][1].mean()) for c in active_cats]
    all_a = np.concatenate([vals_by_cat[c][0] for c in active_cats])
    all_b = np.concatenate([vals_by_cat[c][1] for c in active_cats])

    boot_macro, boot_pooled = np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        m_diffs, p_num, p_den = [], 0.0, 0
        for c in active_cats:
            va, vb, _ = vals_by_cat[c]
            gs = grouped[c]
            sel = np.concatenate([gs[g] for g in rng.integers(0, len(gs), size=len(gs))])
            da, db = va[sel], vb[sel]
            m_diffs.append(float((db - da).mean()))
            p_num += float((db - da).sum())
            p_den += len(sel)
        boot_macro[b] = float(np.mean(m_diffs))
        boot_pooled[b] = p_num / p_den

    return {
        "n_images": int(len(all_a)),
        "n_categories": len(active_cats),
        "macro_p0": float(np.mean(obs_cat_a)),
        "macro_p1": float(np.mean(obs_cat_b)),
        "macro_diff": float(np.mean(obs_cat_b) - np.mean(obs_cat_a)),
        "macro_ci95": [round(float(x), 6) for x in np.percentile(boot_macro, [2.5, 97.5])],
        "pooled_p0": float(all_a.mean()),
        "pooled_p1": float(all_b.mean()),
        "pooled_diff": float((all_b - all_a).mean()),
        "pooled_ci95": [round(float(x), 6) for x in np.percentile(boot_pooled, [2.5, 97.5])],
    }


def run_phase8p_audit(root: Path) -> dict[str, Any]:
    DOCS_8P.mkdir(parents=True, exist_ok=True)
    p1 = json.loads((root / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    by_sid = {str(s["sample_id"]): s for s in p1["samples"]}
    th = json.loads((DOCS_8O / "calibration_threshold_lock.json").read_text(encoding="utf-8"))

    sm448 = seam_mask_896(8)
    per_cat_records: dict[str, list[dict[str, Any]]] = {}
    transition_rows: list[dict[str, Any]] = []
    tot_counts = {a: {"tp": 0, "fp": 0, "tn": 0, "fn": 0, "tiny_tp": 0, "tiny_tot": 0} for a in ["A", "B", "C"]}

    for cat in CATS:
        za = np.load(RUNS_8M / "maps" / cat / "g3_j3_maps.npz", allow_pickle=False)
        zb = np.load(RUNS_8N / "maps" / cat / "b_tiled_896_maps.npz", allow_pickle=False)
        zc = np.load(RUNS_8O / "maps" / cat / "c_overlap_896_maps.npz", allow_pickle=False)
        sids = [str(s) for s in za["test_sids"]]
        assert sids == [str(s) for s in zb["test_sids"]] == [str(s) for s in zc["test_sids"]]
        y = za["test_y"].astype(np.int32)

        sa = np.array([topk_mean_score(za["test_scores_448"][i], 2008) for i in range(len(sids))], dtype=np.float64)
        sb = np.array([topk_mean_score(zb["test_maps_896"][i], 8029) for i in range(len(sids))], dtype=np.float64)
        sc = np.array([topk_mean_score(zc["test_maps_896"][i], 8029) for i in range(len(sids))], dtype=np.float64)

        da = (sa > th["A_448"][cat]["tau"]).astype(np.int32)
        db = (sb > th["B_TILED_896"][cat]["tau"]).astype(np.int32)
        dc = (sc > th["C_OVERLAP_896"][cat]["tau"]).astype(np.int32)

        for name, dec in [("A", da), ("B", db), ("C", dc)]:
            tot_counts[name]["tp"] += int(((y == 1) & (dec == 1)).sum())
            tot_counts[name]["fp"] += int(((y == 0) & (dec == 1)).sum())
            tot_counts[name]["tn"] += int(((y == 0) & (dec == 0)).sum())
            tot_counts[name]["fn"] += int(((y == 1) & (dec == 0)).sum())

        cat_recs: list[dict[str, Any]] = []
        for i, sid in enumerate(sids):
            rec_m = by_sid[sid]
            grp = str(rec_m.get("source_group", sid))
            if y[i] == 1:
                raw_m = cv2.imread(str(AD1_DIR / rec_m["mask_path"]), cv2.IMREAD_UNCHANGED)
                gt = (raw_m > 0).astype(np.uint8) if raw_m.ndim == 2 else (raw_m.max(axis=2) > 0).astype(np.uint8)
                h, w = gt.shape
                tr = size_tier(float(gt.mean()))
                is_tiny = tr == "tiny"
                if is_tiny:
                    for name, dec in [("A", da[i]), ("B", db[i]), ("C", dc[i])]:
                        tot_counts[name]["tiny_tot"] += 1
                        tot_counts[name]["tiny_tp"] += int(dec)
                nat_a = cv2.resize(za["test_scores_448"][i], (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
                nat_c = cv2.resize(zc["test_maps_896"][i], (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
                ap_a = float(average_precision_score(gt.ravel(), nat_a.ravel()))
                ap_c = float(average_precision_score(gt.ravel(), nat_c.ravel()))
                gt_896 = cv2.resize(gt, (896, 896), interpolation=cv2.INTER_NEAREST) > 0
                in_seam = bool((gt_896 & sm448).any())
                b_seam_fp = False
            else:
                tr = "normal"
                is_tiny = False
                ap_a = ap_c = float("nan")
                in_seam = False
                py_b, px_b = divmod(int(np.argmax(zb["test_maps_896"][i])), 896)
                b_seam_fp = bool(db[i] == 1 and sm448[py_b, px_b])

            row = {
                "category": cat, "sample_id": sid, "source_group": grp, "y": int(y[i]),
                "size_tier": tr, "is_tiny": is_tiny, "in_seam_448": in_seam,
                "da": int(da[i]), "db": int(db[i]), "dc": int(dc[i]),
                "sa": float(sa[i]), "sc": float(sc[i]),
                "ap_a": ap_a, "ap_c": ap_c, "b_seam_fp": b_seam_fp,
            }
            cat_recs.append(row)
            if int(da[i]) != int(dc[i]) or b_seam_fp:
                transition_rows.append(row)
        per_cat_records[cat] = cat_recs
        za.close(); zb.close(); zc.close()
        gc.collect()

    assert tot_counts["A"]["tp"] == 403 and tot_counts["A"]["fp"] == 17 and tot_counts["A"]["tiny_tp"] == 161
    assert tot_counts["B"]["tp"] == 391 and tot_counts["B"]["fp"] == 22 and tot_counts["B"]["tiny_tp"] == 158
    assert tot_counts["C"]["tp"] == 378 and tot_counts["C"]["fp"] == 18 and tot_counts["C"]["tiny_tp"] == 150
    (DOCS_8P / "reconciliation.json").write_text(json.dumps(tot_counts, indent=2) + "\n", encoding="utf-8")

    # 1. Primary comparison: P1 vs P0 on exact 403 A-detected defects
    def _subset_boot(pred_fn):
        sub = {}
        for cat in CATS:
            recs = [r for r in per_cat_records[cat] if pred_fn(r)]
            if recs:
                sub[cat] = (
                    np.array([r["ap_a"] for r in recs]),
                    np.array([r["ap_c"] for r in recs]),
                    [r["source_group"] for r in recs],
                )
        return _bootstrap_paired_diff(sub, n_boot=2000, seed=42)

    subgroups = {
        "a_detected_all_403": lambda r: r["y"] == 1 and r["da"] == 1,
        "a_detected_tiny": lambda r: r["y"] == 1 and r["da"] == 1 and r["is_tiny"],
        "a_detected_nontiny": lambda r: r["y"] == 1 and r["da"] == 1 and not r["is_tiny"],
        "a_detected_seam": lambda r: r["y"] == 1 and r["da"] == 1 and r["in_seam_448"],
        "a_detected_interior": lambda r: r["y"] == 1 and r["da"] == 1 and not r["in_seam_448"],
        "a_detected_leave_screw_out": lambda r: r["y"] == 1 and r["da"] == 1 and r["category"] != "screw",
        "a_detected_tiny_leave_screw_out": lambda r: r["y"] == 1 and r["da"] == 1 and r["is_tiny"] and r["category"] != "screw",
        "all_defects_437": lambda r: r["y"] == 1,
    }
    p1_table: list[dict[str, Any]] = []
    p1_results: dict[str, Any] = {}
    for sname, fn in subgroups.items():
        res = _subset_boot(fn)
        all_recs = [r for c in CATS for r in per_cat_records[c] if fn(r)]
        wins = sum((r["ap_c"] - r["ap_a"]) > 1e-4 for r in all_recs)
        losses = sum((r["ap_c"] - r["ap_a"]) < -1e-4 for r in all_recs)
        ties = len(all_recs) - wins - losses
        res.update({"wins_1e4": wins, "losses_1e4": losses, "ties_1e4": ties})
        p1_results[sname] = res
        p1_table.append({"subgroup": sname, **res})

    for cat in CATS:
        res = _subset_boot(lambda r, c=cat: r["category"] == c and r["y"] == 1 and r["da"] == 1)
        all_recs = [r for r in per_cat_records[cat] if r["y"] == 1 and r["da"] == 1]
        wins = sum((r["ap_c"] - r["ap_a"]) > 1e-4 for r in all_recs)
        losses = sum((r["ap_c"] - r["ap_a"]) < -1e-4 for r in all_recs)
        ties = len(all_recs) - wins - losses
        res.update({"wins_1e4": wins, "losses_1e4": losses, "ties_1e4": ties})
        p1_table.append({"subgroup": f"a_detected_{cat}", **res})

    with open(DOCS_8P / "p1_vs_p0_primary.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(p1_table[0].keys())); w.writeheader(); w.writerows(p1_table)

    # 2. Supplementary end-to-end utility on all 437 defects
    util_by_pipe = {}
    for pname, det_key, ap_key in [("P0", "da", "ap_a"), ("P1", "da", "ap_c"), ("P2", "dc", "ap_c")]:
        cat_means, all_u = [], []
        for cat in CATS:
            recs = [r for r in per_cat_records[cat] if r["y"] == 1]
            u = detection_weighted_utility(np.array([r[ap_key] for r in recs]), np.array([r[det_key] for r in recs]))
            cat_means.append(float(u.mean()))
            all_u.extend(u.tolist())
        util_by_pipe[pname] = {"macro_utility_437": float(np.mean(cat_means)), "pooled_utility_437": float(np.mean(all_u))}

    # 3. Branch complementarity, A misses, B seam FPs, descriptive OR/AND, label-aware oracle
    all_flat = [r for c in CATS for r in per_cat_records[c]]
    defs = [r for r in all_flat if r["y"] == 1]
    norms = [r for r in all_flat if r["y"] == 0]
    a_misses_c_good = [r for r in defs if r["da"] == 0 and r["ap_c"] >= 0.50]
    b_seam_fps = [r for r in norms if r["b_seam_fp"]]

    # Oracle better-of-A-or-C AP
    def _oracle_stats(fn):
        ora_cats, a_cats, c_cats, best_per_prod = [], [], [], []
        for cat in CATS:
            recs = [r for r in per_cat_records[cat] if fn(r)]
            apa = np.array([r["ap_a"] for r in recs])
            apc = np.array([r["ap_c"] for r in recs])
            ora = oracle_better_ap(apa, apc)
            a_cats.append(float(apa.mean())); c_cats.append(float(apc.mean()))
            ora_cats.append(float(ora.mean()))
            best_per_prod.append(max(float(apa.mean()), float(apc.mean())))
        return {
            "macro_a": float(np.mean(a_cats)), "macro_c": float(np.mean(c_cats)),
            "macro_better_fixed_per_product": float(np.mean(best_per_prod)),
            "macro_per_image_oracle": float(np.mean(ora_cats)),
        }

    comp = {
        "defect_quadrants": {
            "both_tp": [r["sample_id"] for r in defs if r["da"] == 1 and r["dc"] == 1],
            "a_only_tp": [r["sample_id"] for r in defs if r["da"] == 1 and r["dc"] == 0],
            "c_only_tp": [r["sample_id"] for r in defs if r["da"] == 0 and r["dc"] == 1],
            "both_fn": [r["sample_id"] for r in defs if r["da"] == 0 and r["dc"] == 0],
        },
        "normal_quadrants": {
            "both_fp": [r["sample_id"] for r in norms if r["da"] == 1 and r["dc"] == 1],
            "a_only_fp": [r["sample_id"] for r in norms if r["da"] == 1 and r["dc"] == 0],
            "c_only_fp": [r["sample_id"] for r in norms if r["da"] == 0 and r["dc"] == 1],
            "both_tn": [r["sample_id"] for r in norms if r["da"] == 0 and r["dc"] == 0],
        },
        "a_misses_where_c_ap_ge_0p50": {
            "total": len(a_misses_c_good),
            "c_detected": [r["sample_id"] for r in a_misses_c_good if r["dc"] == 1],
            "c_missed": [r["sample_id"] for r in a_misses_c_good if r["dc"] == 0],
        },
        "b_nine_seam_fps_outcomes": [
            {"sample_id": r["sample_id"], "category": r["category"], "a_fp": r["da"], "c_fp": r["dc"]}
            for r in b_seam_fps
        ],
        "descriptive_or_and": {
            "a_or_c_tp": sum(1 for r in defs if r["da"] == 1 or r["dc"] == 1),
            "a_or_c_fp": sum(1 for r in norms if r["da"] == 1 or r["dc"] == 1),
            "a_and_c_tp": sum(1 for r in defs if r["da"] == 1 and r["dc"] == 1),
            "a_and_c_fp": sum(1 for r in norms if r["da"] == 1 and r["dc"] == 1),
        },
    }
    (DOCS_8P / "branch_complementarity.json").write_text(json.dumps(comp, indent=2) + "\n", encoding="utf-8")

    with open(DOCS_8P / "paired_source_transitions.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(transition_rows[0].keys())); w.writeheader(); w.writerows(transition_rows)

    ora_util = {
        "detection_weighted_utility": util_by_pipe,
        "oracle_all_437": _oracle_stats(lambda r: r["y"] == 1),
        "oracle_a_detected_403": _oracle_stats(lambda r: r["y"] == 1 and r["da"] == 1),
    }
    (DOCS_8P / "oracle_and_utility.json").write_text(json.dumps(ora_util, indent=2) + "\n", encoding="utf-8")

    # 4. Compute & latency estimate for C-on-A-alarms only
    prof_o = json.loads((DOCS_8O / "resource_profile.json").read_text(encoding="utf-8"))["profiles"]
    mean_c_sec = float(np.mean([r["ms_per_test_image"] for r in prof_o])) / 1000.0
    n_alarms_bench = tot_counts["A"]["tp"] + tot_counts["A"]["fp"]  # 420 / 599
    n_alarms_norm = tot_counts["A"]["fp"]  # 17 / 162
    est = {
        "c_mean_sec_per_image_from_8o": round(mean_c_sec, 4),
        "benchmark_alarm_rate": round(n_alarms_bench / 599.0, 4),
        "benchmark_alarms": n_alarms_bench,
        "benchmark_extra_c_sec_mean_per_img": round((n_alarms_bench / 599.0) * mean_c_sec, 4),
        "normal_only_alarm_rate": round(n_alarms_norm / 162.0, 4),
        "normal_only_extra_c_sec_mean_per_img": round((n_alarms_norm / 162.0) * mean_c_sec, 4),
        "note": "Estimates combine observed Phase 8O/8P alarm rates with archived Phase 8O per-image C latency.",
    }
    (DOCS_8P / "compute_estimate.json").write_text(json.dumps(est, indent=2) + "\n", encoding="utf-8")

    p1_main = p1_results["a_detected_all_403"]
    p1_tiny = p1_results["a_detected_tiny"]
    screen_passed = bool(
        p1_main["macro_diff"] >= 0.010
        and p1_main["macro_ci95"][0] > 0.0
        and (p1_tiny["macro_diff"] >= -0.005)
    )
    summary = {
        "p1_vs_p0_primary_403": p1_main,
        "p1_vs_p0_tiny": p1_tiny,
        "p1_advancement_screen_passed": screen_passed,
        "peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / (1024 ** 3), 3),
    }
    (DOCS_8P / "audit_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8P CPU-only paired P1 audit")
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    res = run_phase8p_audit(args.root.resolve())
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

