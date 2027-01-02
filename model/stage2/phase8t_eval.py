"""Phase 8T — One-Step Stricter Normal-Only Calibration (Rank 58/59) for S0 and S3.

Stage 1 (--calibrate-only): verifies feasibility, computes rank-57 and rank-58
thresholds from the 59 held-out calibration normals per product (strict >),
and saves + hashes calibration_thresholds.json before any test access.
Stage 2 (--eval-test): evaluates S0_57, S0_58, S3_57, S3_58 on all 599 AD1
test images without modifying frozen scores or thresholds.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import resource
import shutil
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score

from model.stage2.phase8m_run import size_tier, topk_mean_score
from model.stage2.phase8q_run import CATS

ROOT = Path(__file__).resolve().parents[2]
AD1_DIR = ROOT / "mvtec_anomaly_detection"
RUNS_8M = ROOT / "runs/phase8m"
RUNS_8O = ROOT / "runs/phase8o"
DOCS_8J = ROOT / "docs/phase8j"
DOCS_8S = ROOT / "docs/phase8s"
DOCS_8T = ROOT / "docs/phase8t"


def rank_threshold_from_59(scores: np.ndarray, rank_1based: int) -> dict[str, Any]:
    """Order-statistic threshold on 59 normals (rank 57 or 58), strict >."""
    arr = np.asarray(scores, dtype=np.float64)
    if arr.shape != (59,):
        raise ValueError(f"Expected 59 calibration scores, got {arr.shape}")
    if rank_1based not in (57, 58):
        raise ValueError(f"Unsupported rank {rank_1based}; only 57 or 58 allowed")
    s_sorted = np.sort(arr)
    tau = float(s_sorted[rank_1based - 1])
    return {
        "tau": tau,
        "k": rank_1based,
        "n_calib": 59,
        "calib_self_fp": int((arr > tau).sum()),
        "calib_eq_tau": int((arr == tau).sum()),
    }


def calibrate_phase8t(root: Path) -> dict[str, Any]:
    """Compute and hash rank-57/58 thresholds from calibration arrays ONLY."""
    DOCS_8T.mkdir(parents=True, exist_ok=True)
    free_gib = shutil.disk_usage(root).free / (1024 ** 3)
    if free_gib < 15.0:
        raise RuntimeError(f"Insufficient free disk: {free_gib:.2f} GiB < 15.0 GiB")

    inv = json.loads((DOCS_8J / "nominal_source_inventory.json").read_text(encoding="utf-8"))
    s_lock = json.loads((DOCS_8S / "calibration_threshold_lock.json").read_text(encoding="utf-8"))["thresholds"]

    thresholds: dict[str, dict[str, Any]] = {"S0_57": {}, "S0_58": {}, "S3_57": {}, "S3_58": {}}
    max_avg_vs_fused_diff = 0.0

    for cat in CATS:
        za = np.load(RUNS_8M / "maps" / cat / "g3_j3_maps.npz", allow_pickle=False)
        zc = np.load(RUNS_8O / "maps" / cat / "c_overlap_896_maps.npz", allow_pickle=False)
        es = [str(s) for s in za["exp_sids"]]
        cs = [str(s) for s in zc["cal_sids"]]
        fit_sids = set(inv[cat]["rebuilt_fit_ids"])
        assert es == cs and len(es) == 59
        assert not (set(es) & fit_sids)

        a_cal = za["exp_scores_448"]
        c_cal = zc["cal_maps_896"]
        s0_sc = np.array([topk_mean_score(a_cal[i], 2008) for i in range(59)], dtype=np.float64)
        s3_sc = np.empty(59, dtype=np.float64)
        for i in range(59):
            a_up = cv2.resize(a_cal[i], (896, 896), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            s1_i = topk_mean_score(a_up, 8029)
            s2_i = topk_mean_score(c_cal[i], 8029)
            s3_sc[i] = topk_mean_score(0.5 * a_up + 0.5 * c_cal[i], 8029)
            max_avg_vs_fused_diff = max(max_avg_vs_fused_diff, abs(s3_sc[i] - 0.5 * (s1_i + s2_i)))
        za.close(); zc.close()

        thresholds["S0_57"][cat] = rank_threshold_from_59(s0_sc, 57)
        thresholds["S0_58"][cat] = rank_threshold_from_59(s0_sc, 58)
        thresholds["S3_57"][cat] = rank_threshold_from_59(s3_sc, 57)
        thresholds["S3_58"][cat] = rank_threshold_from_59(s3_sc, 58)

        assert abs(thresholds["S0_57"][cat]["tau"] - float(s_lock["S0"][cat]["tau"])) < 1e-12
        assert abs(thresholds["S3_57"][cat]["tau"] - float(s_lock["S3"][cat]["tau"])) < 1e-12
        assert thresholds["S0_58"][cat]["tau"] >= thresholds["S0_57"][cat]["tau"]
        assert thresholds["S3_58"][cat]["tau"] >= thresholds["S3_57"][cat]["tau"]

    assert max_avg_vs_fused_diff > 1e-3, "S3 must pool fused map, not average branch scores"
    payload = {
        "thresholds": thresholds,
        "max_abs_diff_s3_vs_avg_branch_scores_calib": max_avg_vs_fused_diff,
    }
    cal_path = DOCS_8T / "calibration_thresholds.json"
    cal_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    cal_hash = hashlib.sha256(cal_path.read_bytes()).hexdigest()
    (DOCS_8T / "calibration_thresholds_lock.json").write_text(
        json.dumps({"file": "docs/phase8t/calibration_thresholds.json", "sha256": cal_hash}, indent=2) + "\n",
        encoding="utf-8",
    )
    return {"sha256": cal_hash, "max_avg_vs_fused_diff": max_avg_vs_fused_diff}


def eval_phase8t(root: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    cal_path = DOCS_8T / "calibration_thresholds.json"
    cal_lock = json.loads((DOCS_8T / "calibration_thresholds_lock.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(cal_path.read_bytes()).hexdigest() == cal_lock["sha256"]
    th = json.loads(cal_path.read_text(encoding="utf-8"))["thresholds"]

    p1 = json.loads((root / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    by_sid = {str(s["sample_id"]): s for s in p1["samples"]}
    inv = json.loads((DOCS_8J / "nominal_source_inventory.json").read_text(encoding="utf-8"))

    arms = ["S0_57", "S0_58", "S3_57", "S3_58"]
    records: list[dict[str, Any]] = []
    max_avg_vs_fused_test = 0.0

    for cat in CATS:
        za = np.load(RUNS_8M / "maps" / cat / "g3_j3_maps.npz", allow_pickle=False)
        zc = np.load(RUNS_8O / "maps" / cat / "c_overlap_896_maps.npz", allow_pickle=False)
        sids = [str(s) for s in za["test_sids"]]
        assert sids == [str(s) for s in zc["test_sids"]]
        assert not (set(sids) & set(inv[cat]["rebuilt_fit_ids"]))
        y = za["test_y"].astype(np.int32)

        for i, sid in enumerate(sids):
            ma_448 = za["test_scores_448"][i]
            mc_896 = zc["test_maps_896"][i]
            ma_896 = cv2.resize(ma_448, (896, 896), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            s0 = topk_mean_score(ma_448, 2008)
            s1 = topk_mean_score(ma_896, 8029)
            s2 = topk_mean_score(mc_896, 8029)
            s3 = topk_mean_score(0.5 * ma_896 + 0.5 * mc_896, 8029)
            max_avg_vs_fused_test = max(max_avg_vs_fused_test, abs(s3 - 0.5 * (s1 + s2)))

            is_tiny = False
            if y[i] == 1:
                raw_m = cv2.imread(str(AD1_DIR / by_sid[sid]["mask_path"]), cv2.IMREAD_UNCHANGED)
                gt = (raw_m > 0).astype(np.uint8) if raw_m.ndim == 2 else (raw_m.max(axis=2) > 0).astype(np.uint8)
                is_tiny = size_tier(float(gt.mean())) == "tiny"

            dec = {
                "S0_57": int(s0 > th["S0_57"][cat]["tau"]),
                "S0_58": int(s0 > th["S0_58"][cat]["tau"]),
                "S3_57": int(s3 > th["S3_57"][cat]["tau"]),
                "S3_58": int(s3 > th["S3_58"][cat]["tau"]),
            }
            records.append({
                "category": cat, "sample_id": sid, "y": int(y[i]), "is_tiny": is_tiny,
                "s0": s0, "s3": s3, "s2_gt": int(s2 > json.loads((ROOT / "docs/phase8o/calibration_threshold_lock.json").read_text(encoding="utf-8"))["C_OVERLAP_896"][cat]["tau"]),
                "decisions": dec,
            })
        za.close(); zc.close(); gc.collect()

    assert len(records) == 599
    assert max_avg_vs_fused_test > 1e-3

    # Assert zero newly introduced alarms from rank 57 to 58
    for r in records:
        assert not (r["decisions"]["S0_57"] == 0 and r["decisions"]["S0_58"] == 1)
        assert not (r["decisions"]["S3_57"] == 0 and r["decisions"]["S3_58"] == 1)

    def _counts(arm: str, pred=lambda r: True) -> dict[str, int]:
        sub = [r for r in records if pred(r)]
        return {
            "tp": sum(1 for r in sub if r["y"] == 1 and r["decisions"][arm] == 1),
            "fn": sum(1 for r in sub if r["y"] == 1 and r["decisions"][arm] == 0),
            "fp": sum(1 for r in sub if r["y"] == 0 and r["decisions"][arm] == 1),
            "tn": sum(1 for r in sub if r["y"] == 0 and r["decisions"][arm] == 0),
        }

    assert (_counts("S0_57")["tp"], _counts("S0_57")["fp"]) == (403, 17)
    assert (_counts("S3_57")["tp"], _counts("S3_57")["fp"]) == (407, 18)
    assert _counts("S0_57", lambda r: r["is_tiny"])["tp"] == 161
    assert _counts("S3_57", lambda r: r["is_tiny"])["tp"] == 170

    arm_rows = []
    per_prod_rows = []
    for a in arms:
        sc_key = "s0" if a.startswith("S0") else "s3"
        cnt = _counts(a)
        rec_c, fpr_c, aur_c, paur_c = [], [], [], []
        for c in CATS:
            cc = _counts(a, lambda r, cat=c: r["category"] == cat)
            sub_c = [r for r in records if r["category"] == c]
            yc = [r["y"] for r in sub_c]
            sc = [r[sc_key] for r in sub_c]
            rec_c.append(cc["tp"] / (cc["tp"] + cc["fn"]))
            fpr_c.append(cc["fp"] / (cc["fp"] + cc["tn"]))
            aur_c.append(float(roc_auc_score(yc, sc)))
            paur_c.append(float(roc_auc_score(yc, sc, max_fpr=0.05)))
            per_prod_rows.append({
                "arm": a, "category": c, **cc,
                "recall": round(rec_c[-1], 6), "fpr": round(fpr_c[-1], 6),
                "auroc": round(aur_c[-1], 6), "pauroc_0_05": round(paur_c[-1], 6),
            })
        tiny_c = _counts(a, lambda r: r["is_tiny"])
        nontiny_c = _counts(a, lambda r: r["y"] == 1 and not r["is_tiny"])
        lso_c = _counts(a, lambda r: r["category"] != "screw")
        arm_rows.append({
            "arm": a, **cnt,
            "pooled_recall": round(cnt["tp"] / 437.0, 6),
            "macro_recall": round(float(np.mean(rec_c)), 6),
            "pooled_fpr": round(cnt["fp"] / 162.0, 6),
            "macro_fpr": round(float(np.mean(fpr_c)), 6),
            "macro_auroc": round(float(np.mean(aur_c)), 6),
            "macro_pauroc_0_05": round(float(np.mean(paur_c)), 6),
            "tiny_tp_188": tiny_c["tp"],
            "nontiny_tp_249": nontiny_c["tp"],
            "lso_tp": lso_c["tp"], "lso_fp": lso_c["fp"],
            "meets_90_5": bool(cnt["tp"] >= 394 and cnt["fp"] <= 8),
        })

    with open(DOCS_8T / "arm_comparison.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(arm_rows[0].keys())); w.writeheader(); w.writerows(arm_rows)
    with open(DOCS_8T / "per_product_comparison.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_prod_rows[0].keys())); w.writeheader(); w.writerows(per_prod_rows)

    # Transitions: 57->58 for S0 and S3, S3_58 vs S0_58, and 9 shared A&C FPs
    def _pair_trans(arm_a: str, arm_b: str, pred=lambda r: True) -> dict[str, Any]:
        sub = [r for r in records if pred(r)]
        return {
            "tp_both": sum(1 for r in sub if r["y"] == 1 and r["decisions"][arm_a] == 1 and r["decisions"][arm_b] == 1),
            "b_only_tp": sum(1 for r in sub if r["y"] == 1 and r["decisions"][arm_a] == 0 and r["decisions"][arm_b] == 1),
            "a_only_tp": sum(1 for r in sub if r["y"] == 1 and r["decisions"][arm_a] == 1 and r["decisions"][arm_b] == 0),
            "fn_both": sum(1 for r in sub if r["y"] == 1 and r["decisions"][arm_a] == 0 and r["decisions"][arm_b] == 0),
            "fp_both": sum(1 for r in sub if r["y"] == 0 and r["decisions"][arm_a] == 1 and r["decisions"][arm_b] == 1),
            "b_only_fp": sum(1 for r in sub if r["y"] == 0 and r["decisions"][arm_a] == 0 and r["decisions"][arm_b] == 1),
            "a_only_fp": sum(1 for r in sub if r["y"] == 0 and r["decisions"][arm_a] == 1 and r["decisions"][arm_b] == 0),
            "tn_both": sum(1 for r in sub if r["y"] == 0 and r["decisions"][arm_a] == 0 and r["decisions"][arm_b] == 0),
        }

    nine_shared = [
        {
            "category": r["category"], "sample_id": r["sample_id"],
            "S0_57": r["decisions"]["S0_57"], "S0_58": r["decisions"]["S0_58"],
            "S3_57": r["decisions"]["S3_57"], "S3_58": r["decisions"]["S3_58"],
        }
        for r in records if r["y"] == 0 and r["decisions"]["S0_57"] == 1 and r["s2_gt"] == 1
    ]
    assert len(nine_shared) == 9

    transitions = {
        "S0_57_to_S0_58": {"overall": _pair_trans("S0_57", "S0_58"), "per_cat": {c: _pair_trans("S0_57", "S0_58", lambda r, cat=c: r["category"] == cat) for c in CATS}},
        "S3_57_to_S3_58": {"overall": _pair_trans("S3_57", "S3_58"), "per_cat": {c: _pair_trans("S3_57", "S3_58", lambda r, cat=c: r["category"] == cat) for c in CATS}},
        "S3_58_vs_S0_58": {
            "overall": _pair_trans("S0_58", "S3_58"),
            "tiny_188": _pair_trans("S0_58", "S3_58", lambda r: r["is_tiny"]),
            "per_cat": {c: _pair_trans("S0_58", "S3_58", lambda r, cat=c: r["category"] == cat) for c in CATS},
        },
        "nine_shared_ac_fp_normals": nine_shared,
    }
    (DOCS_8T / "paired_transitions.json").write_text(json.dumps(transitions, indent=2) + "\n", encoding="utf-8")

    # 2,000 paired product-by-class stratified bootstrap replicates (PCG64(42))
    rng = np.random.Generator(np.random.PCG64(42))
    by_cc = {(c, cls): [r for r in records if r["category"] == c and r["y"] == cls] for c in CATS for cls in (0, 1)}
    pairs_boot = [("S3_58", "S0_58"), ("S0_58", "S0_57"), ("S3_58", "S3_57")]
    boot_res: dict[str, Any] = {}
    for arm_b, arm_a in pairs_boot:
        dm_rec, dp_rec, dm_fpr, dp_fpr = [], [], [], []
        for _ in range(2000):
            rc, fc = [], []
            tpb = tpa = np_tot = fpb = fpa = nn_tot = 0
            for c in CATS:
                pos = by_cc[(c, 1)]; neg = by_cc[(c, 0)]
                sp = [pos[j] for j in rng.integers(0, len(pos), size=len(pos))]
                sn = [neg[j] for j in rng.integers(0, len(neg), size=len(neg))]
                tb = sum(r["decisions"][arm_b] for r in sp); ta = sum(r["decisions"][arm_a] for r in sp)
                fb = sum(r["decisions"][arm_b] for r in sn); fa = sum(r["decisions"][arm_a] for r in sn)
                tpb += tb; tpa += ta; np_tot += len(sp); fpb += fb; fpa += fa; nn_tot += len(sn)
                rc.append((tb - ta) / len(sp)); fc.append((fb - fa) / len(sn))
            dm_rec.append(float(np.mean(rc))); dp_rec.append((tpb - tpa) / np_tot)
            dm_fpr.append(float(np.mean(fc))); dp_fpr.append((fpb - fpa) / nn_tot)

        rb = [r for r in arm_rows if r["arm"] == arm_b][0]
        ra = [r for r in arm_rows if r["arm"] == arm_a][0]
        boot_res[f"{arm_b}_minus_{arm_a}"] = {
            "macro_recall": {"diff": round(rb["macro_recall"] - ra["macro_recall"], 6), "ci95": [round(float(x), 6) for x in np.percentile(dm_rec, [2.5, 97.5])]},
            "pooled_recall": {"diff": round(rb["pooled_recall"] - ra["pooled_recall"], 6), "ci95": [round(float(x), 6) for x in np.percentile(dp_rec, [2.5, 97.5])]},
            "macro_fpr": {"diff": round(rb["macro_fpr"] - ra["macro_fpr"], 6), "ci95": [round(float(x), 6) for x in np.percentile(dm_fpr, [2.5, 97.5])]},
            "pooled_fpr": {"diff": round(rb["pooled_fpr"] - ra["pooled_fpr"], 6), "ci95": [round(float(x), 6) for x in np.percentile(dp_fpr, [2.5, 97.5])]},
        }
    (DOCS_8T / "paired_bootstrap.json").write_text(json.dumps(boot_res, indent=2) + "\n", encoding="utf-8")

    summary = {
        "duration_sec": round(time.perf_counter() - t0, 2),
        "peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / (1024 ** 3), 3),
        "free_disk_gib": round(shutil.disk_usage(root).free / (1024 ** 3), 2),
        "max_avg_vs_fused_test": round(max_avg_vs_fused_test, 6),
        "arm_rows": arm_rows,
    }
    (DOCS_8T / "resource_and_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8T rank-58 calibration evaluation")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--calibrate-only", action="store_true")
    parser.add_argument("--eval-test", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.calibrate_only:
        print(json.dumps(calibrate_phase8t(root), indent=2))
    elif args.eval_test:
        print(json.dumps(eval_phase8t(root), indent=2))
    else:
        raise SystemExit("Specify --calibrate-only or --eval-test")


if __name__ == "__main__":
    main()

