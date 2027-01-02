"""Phase 8S — Fixed Multi-Resolution Map Fusion as an Image-Level Detector on AD1.

Evaluates S0 (A_448), S1 (upsampled A_896), S2 (C_OVERLAP_896), and
S3 (0.5 * upsampled_A_896 + 0.5 * C_OVERLAP_896) on archived MVTec AD1 maps.
Enforces key-level separation between calibration and test scoring.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import resource
import shutil
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from model.stage2.phase8m_run import size_tier, topk_mean_score
from model.stage2.phase8q_run import CATS

ROOT = Path(__file__).resolve().parents[2]
AD1_DIR = ROOT / "mvtec_anomaly_detection"
RUNS_8M = ROOT / "runs/phase8m"
RUNS_8O = ROOT / "runs/phase8o"
DOCS_8J = ROOT / "docs/phase8j"
DOCS_8O = ROOT / "docs/phase8o"
DOCS_8Q2 = ROOT / "docs/phase8q2"
DOCS_8S = ROOT / "docs/phase8s"

ARMS = ["S0", "S1", "S2", "S3"]


def c1_threshold_from_59(scores: np.ndarray) -> dict[str, Any]:
    """C1 rule on 59 normals: 57th ascending order statistic (index 56), strict >."""
    arr = np.asarray(scores, dtype=np.float64)
    if arr.shape != (59,):
        raise ValueError(f"Expected 59 calibration scores, got {arr.shape}")
    s_sorted = np.sort(arr)
    tau = float(s_sorted[56])
    n_gt = int((arr > tau).sum())
    n_eq = int((arr == tau).sum())
    return {"tau": tau, "k": 57, "n_calib": 59, "calib_self_fp": n_gt, "calib_eq_tau": n_eq}


def check_feasibility(root: Path) -> dict[str, Any]:
    """Verify paired cal/test archives, SID parity, and fitting disjointness."""
    inv = json.loads((DOCS_8J / "nominal_source_inventory.json").read_text(encoding="utf-8"))
    per_cat = {}
    for cat in CATS:
        za = np.load(RUNS_8M / "maps" / cat / "g3_j3_maps.npz", allow_pickle=False, mmap_mode="r")
        zc = np.load(RUNS_8O / "maps" / cat / "c_overlap_896_maps.npz", allow_pickle=False, mmap_mode="r")
        es = [str(s) for s in za["exp_sids"]]
        cs = [str(s) for s in zc["cal_sids"]]
        ts_a = [str(s) for s in za["test_sids"]]
        ts_c = [str(s) for s in zc["test_sids"]]
        fit_sids = set(inv[cat]["rebuilt_fit_ids"])
        assert es == cs and len(es) == 59
        assert ts_a == ts_c
        assert not (set(es) & fit_sids)
        assert not (set(ts_a) & fit_sids)
        assert not (set(es) & set(ts_a))
        per_cat[cat] = {
            "n_calib": len(es),
            "n_test": len(ts_a),
            "n_fit": len(fit_sids),
            "a_cal_shape": list(za["exp_scores_448"].shape),
            "c_cal_shape": list(zc["cal_maps_896"].shape),
            "a_test_shape": list(za["test_scores_448"].shape),
            "c_test_shape": list(zc["test_maps_896"].shape),
        }
        za.close(); zc.close()
    return {
        "feasible": True,
        "prior_equal_blend_as_detector": False,
        "per_category": per_cat,
    }


def calibrate_s0_to_s3() -> dict[str, Any]:
    """Key-separated calibration: reads ONLY exp_scores_448 and cal_maps_896."""
    hist_lock = json.loads((DOCS_8O / "calibration_threshold_lock.json").read_text(encoding="utf-8"))
    cal_lock: dict[str, dict[str, Any]] = {a: {} for a in ARMS}
    replay_diffs: dict[str, dict[str, float]] = {"S0": {}, "S2": {}}

    for cat in CATS:
        za = np.load(RUNS_8M / "maps" / cat / "g3_j3_maps.npz", allow_pickle=False)
        zc = np.load(RUNS_8O / "maps" / cat / "c_overlap_896_maps.npz", allow_pickle=False)
        assert [str(s) for s in za["exp_sids"]] == [str(s) for s in zc["cal_sids"]]
        a_cal = za["exp_scores_448"]
        c_cal = zc["cal_maps_896"]

        s0_sc = np.array([topk_mean_score(a_cal[i], 2008) for i in range(59)], dtype=np.float64)
        s1_sc = np.empty(59, dtype=np.float64)
        s2_sc = np.array([topk_mean_score(c_cal[i], 8029) for i in range(59)], dtype=np.float64)
        s3_sc = np.empty(59, dtype=np.float64)
        for i in range(59):
            a_up = cv2.resize(a_cal[i], (896, 896), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            s1_sc[i] = topk_mean_score(a_up, 8029)
            s3_sc[i] = topk_mean_score(0.5 * a_up + 0.5 * c_cal[i], 8029)
        za.close(); zc.close()

        cal_lock["S0"][cat] = c1_threshold_from_59(s0_sc)
        cal_lock["S1"][cat] = c1_threshold_from_59(s1_sc)
        cal_lock["S2"][cat] = c1_threshold_from_59(s2_sc)
        cal_lock["S3"][cat] = c1_threshold_from_59(s3_sc)

        replay_diffs["S0"][cat] = abs(cal_lock["S0"][cat]["tau"] - float(hist_lock["A_448"][cat]["tau"]))
        replay_diffs["S2"][cat] = abs(cal_lock["S2"][cat]["tau"] - float(hist_lock["C_OVERLAP_896"][cat]["tau"]))
        assert replay_diffs["S0"][cat] < 1e-12
        assert replay_diffs["S2"][cat] < 1e-12

    out = {"thresholds": cal_lock, "replay_max_abs_diff": replay_diffs}
    (DOCS_8S / "calibration_threshold_lock.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def run_phase8s_eval(root: Path) -> dict[str, Any]:
    DOCS_8S.mkdir(parents=True, exist_ok=True)
    free_gib = shutil.disk_usage(root).free / (1024 ** 3)
    if free_gib < 15.0:
        raise RuntimeError(f"Insufficient free disk: {free_gib:.2f} GiB < 15.0 GiB")

    t0 = time.perf_counter()
    feas = check_feasibility(root)
    (DOCS_8S / "feasibility_and_parity.json").write_text(json.dumps(feas, indent=2) + "\n", encoding="utf-8")

    cal_out = calibrate_s0_to_s3()
    th = cal_out["thresholds"]

    p1 = json.loads((root / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    by_sid = {str(s["sample_id"]): s for s in p1["samples"]}

    records: list[dict[str, Any]] = []
    t_score0 = time.perf_counter()

    for cat in CATS:
        za = np.load(RUNS_8M / "maps" / cat / "g3_j3_maps.npz", allow_pickle=False)
        zc = np.load(RUNS_8O / "maps" / cat / "c_overlap_896_maps.npz", allow_pickle=False)
        sids = [str(s) for s in za["test_sids"]]
        y = za["test_y"].astype(np.int32)

        for i, sid in enumerate(sids):
            ma_448 = za["test_scores_448"][i]
            mc_896 = zc["test_maps_896"][i]
            ma_896 = cv2.resize(ma_448, (896, 896), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            m_s3 = 0.5 * ma_896 + 0.5 * mc_896

            sc = {
                "S0": topk_mean_score(ma_448, 2008),
                "S1": topk_mean_score(ma_896, 8029),
                "S2": topk_mean_score(mc_896, 8029),
                "S3": topk_mean_score(m_s3, 8029),
            }
            dec = {a: int(sc[a] > th[a][cat]["tau"]) for a in ARMS}

            is_tiny = False
            ap_s3 = float("nan")
            if y[i] == 1:
                raw_m = cv2.imread(str(AD1_DIR / by_sid[sid]["mask_path"]), cv2.IMREAD_UNCHANGED)
                gt = (raw_m > 0).astype(np.uint8) if raw_m.ndim == 2 else (raw_m.max(axis=2) > 0).astype(np.uint8)
                h, w = gt.shape
                is_tiny = size_tier(float(gt.mean())) == "tiny"
                nat_s3 = cv2.resize(m_s3, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
                ap_s3 = float(average_precision_score(gt.ravel(), nat_s3.ravel()))

            records.append({
                "category": cat,
                "sample_id": sid,
                "source_group": str(by_sid[sid].get("source_group", sid)),
                "y": int(y[i]),
                "is_tiny": is_tiny,
                "scores": sc,
                "decisions": dec,
                "ap_q2_s3": ap_s3,
            })
        za.close(); zc.close()
        gc.collect()

    cpu_scoring_sec = time.perf_counter() - t_score0

    # Verify S0 = 403/17, S2 = 378/18, and Q2 map parity
    def _counts(arm: str, subset_fn=lambda r: True) -> dict[str, int]:
        sub = [r for r in records if subset_fn(r)]
        tp = sum(1 for r in sub if r["y"] == 1 and r["decisions"][arm] == 1)
        fn = sum(1 for r in sub if r["y"] == 1 and r["decisions"][arm] == 0)
        fp = sum(1 for r in sub if r["y"] == 0 and r["decisions"][arm] == 1)
        tn = sum(1 for r in sub if r["y"] == 0 and r["decisions"][arm] == 0)
        return {"tp": tp, "fn": fn, "fp": fp, "tn": tn}

    c_s0 = _counts("S0")
    c_s2 = _counts("S2")
    assert (c_s0["tp"], c_s0["fp"]) == (403, 17), f"S0 mismatch: {c_s0}"
    assert (c_s2["tp"], c_s2["fp"]) == (378, 18), f"S2 mismatch: {c_s2}"

    # Verify Q2_EQUAL_STATIC AP parity against Phase 8Q.2
    q2_rows = {r["arm"]: r for r in csv.DictReader((DOCS_8Q2 / "arm_comparison.csv").read_text(encoding="utf-8").splitlines())}
    q2_403 = float(np.mean([np.mean([r["ap_q2_s3"] for r in records if r["category"] == c and r["y"] == 1 and r["decisions"]["S0"] == 1]) for c in CATS]))
    q2_437 = float(np.mean([np.mean([r["ap_q2_s3"] for r in records if r["category"] == c and r["y"] == 1]) for c in CATS]))
    assert abs(q2_403 - float(q2_rows["Q2_EQUAL_STATIC"]["macro_ap_403"])) < 1e-6
    assert abs(q2_437 - float(q2_rows["Q2_EQUAL_STATIC"]["macro_ap_437"])) < 1e-6

    s1_vs_s0_changed = sum(1 for r in records if r["decisions"]["S1"] != r["decisions"]["S0"])

    # Summary metrics per arm
    arm_rows = []
    for a in ARMS:
        cnt = _counts(a)
        rec_cats = [
            sum(1 for r in records if r["category"] == c and r["y"] == 1 and r["decisions"][a] == 1)
            / sum(1 for r in records if r["category"] == c and r["y"] == 1)
            for c in CATS
        ]
        fpr_cats = [
            sum(1 for r in records if r["category"] == c and r["y"] == 0 and r["decisions"][a] == 1)
            / sum(1 for r in records if r["category"] == c and r["y"] == 0)
            for c in CATS
        ]
        aur_cats = [
            float(roc_auc_score([r["y"] for r in records if r["category"] == c], [r["scores"][a] for r in records if r["category"] == c]))
            for c in CATS
        ]
        paur_cats = [
            float(roc_auc_score([r["y"] for r in records if r["category"] == c], [r["scores"][a] for r in records if r["category"] == c], max_fpr=0.05))
            for c in CATS
        ]
        tiny_tp = sum(1 for r in records if r["y"] == 1 and r["is_tiny"] and r["decisions"][a] == 1)
        lso_cnt = _counts(a, lambda r: r["category"] != "screw")
        util_437 = float(np.mean([np.mean([r["ap_q2_s3"] if r["decisions"][a] == 1 else 0.0 for r in records if r["category"] == c and r["y"] == 1]) for c in CATS]))
        arm_rows.append({
            "arm": a,
            "tp": cnt["tp"], "fn": cnt["fn"], "fp": cnt["fp"], "tn": cnt["tn"],
            "pooled_recall": round(cnt["tp"] / 437.0, 6),
            "macro_recall": round(float(np.mean(rec_cats)), 6),
            "pooled_fpr": round(cnt["fp"] / 162.0, 6),
            "macro_fpr": round(float(np.mean(fpr_cats)), 6),
            "macro_auroc": round(float(np.mean(aur_cats)), 6),
            "macro_pauroc_0_05": round(float(np.mean(paur_cats)), 6),
            "tiny_tp_188": tiny_tp,
            "lso_tp": lso_cnt["tp"], "lso_fp": lso_cnt["fp"],
            "custom_utility_437": round(util_437, 6),
        })

    with open(DOCS_8S / "arm_comparison.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(arm_rows[0].keys()))
        w.writeheader()
        w.writerows(arm_rows)

    # S3 vs S0 transitions by product, size, and 9 both-AC-FP normals
    transitions: dict[str, Any] = {"per_category": {}, "overall": {}, "tiny_188": {}, "lso": {}, "nine_both_ac_fp_normals": []}
    for label, pred in [("overall", lambda r: True), ("tiny_188", lambda r: r["is_tiny"]), ("lso", lambda r: r["category"] != "screw")] + [(f"cat_{c}", lambda r, cat=c: r["category"] == cat) for c in CATS]:
        sub = [r for r in records if pred(r)]
        d = {
            "tp_both": sum(1 for r in sub if r["y"] == 1 and r["decisions"]["S0"] == 1 and r["decisions"]["S3"] == 1),
            "s3_recovered_tp": sum(1 for r in sub if r["y"] == 1 and r["decisions"]["S0"] == 0 and r["decisions"]["S3"] == 1),
            "s3_new_fn": sum(1 for r in sub if r["y"] == 1 and r["decisions"]["S0"] == 1 and r["decisions"]["S3"] == 0),
            "fn_both": sum(1 for r in sub if r["y"] == 1 and r["decisions"]["S0"] == 0 and r["decisions"]["S3"] == 0),
            "fp_both": sum(1 for r in sub if r["y"] == 0 and r["decisions"]["S0"] == 1 and r["decisions"]["S3"] == 1),
            "s3_removed_fp": sum(1 for r in sub if r["y"] == 0 and r["decisions"]["S0"] == 1 and r["decisions"]["S3"] == 0),
            "s3_new_fp": sum(1 for r in sub if r["y"] == 0 and r["decisions"]["S0"] == 0 and r["decisions"]["S3"] == 1),
            "tn_both": sum(1 for r in sub if r["y"] == 0 and r["decisions"]["S0"] == 0 and r["decisions"]["S3"] == 0),
        }
        if label.startswith("cat_"):
            transitions["per_category"][label[4:]] = d
        else:
            transitions[label] = d

    for r in records:
        if r["y"] == 0 and r["decisions"]["S0"] == 1 and r["decisions"]["S2"] == 1:
            transitions["nine_both_ac_fp_normals"].append({
                "category": r["category"],
                "sample_id": r["sample_id"],
                "s3_decision": r["decisions"]["S3"],
                "s3_score": round(r["scores"]["S3"], 6),
                "s3_tau": round(th["S3"][r["category"]]["tau"], 6),
            })
    (DOCS_8S / "transitions_s3_vs_s0.json").write_text(json.dumps(transitions, indent=2) + "\n", encoding="utf-8")

    # 2,000 paired source-image bootstrap replicates stratified by product and class (PCG64(42))
    rng = np.random.Generator(np.random.PCG64(42))
    by_cat_cls: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for c in CATS:
        for cls in (0, 1):
            by_cat_cls[(c, cls)] = [r for r in records if r["category"] == c and r["y"] == cls]

    d_rec_m, d_rec_p, d_fpr_m, d_fpr_p, d_aur, d_paur = [], [], [], [], [], []
    for _ in range(2000):
        rec_c, fpr_c, aur_c, paur_c = [], [], [], []
        tp_s3 = tp_s0 = n_pos = fp_s3 = fp_s0 = n_neg = 0
        for c in CATS:
            pos = by_cat_cls[(c, 1)]
            neg = by_cat_cls[(c, 0)]
            ip = rng.integers(0, len(pos), size=len(pos))
            ineg = rng.integers(0, len(neg), size=len(neg))
            sp = [pos[j] for j in ip]
            sn = [neg[j] for j in ineg]
            tp3 = sum(r["decisions"]["S3"] for r in sp); tp0 = sum(r["decisions"]["S0"] for r in sp)
            fp3 = sum(r["decisions"]["S3"] for r in sn); fp0 = sum(r["decisions"]["S0"] for r in sn)
            tp_s3 += tp3; tp_s0 += tp0; n_pos += len(sp)
            fp_s3 += fp3; fp_s0 += fp0; n_neg += len(sn)
            rec_c.append((tp3 - tp0) / len(sp))
            fpr_c.append((fp3 - fp0) / len(sn))
            yb = np.array([1] * len(sp) + [0] * len(sn))
            sc3 = np.array([r["scores"]["S3"] for r in sp] + [r["scores"]["S3"] for r in sn])
            sc0 = np.array([r["scores"]["S0"] for r in sp] + [r["scores"]["S0"] for r in sn])
            aur_c.append(float(roc_auc_score(yb, sc3) - roc_auc_score(yb, sc0)))
            paur_c.append(float(roc_auc_score(yb, sc3, max_fpr=0.05) - roc_auc_score(yb, sc0, max_fpr=0.05)))
        d_rec_m.append(float(np.mean(rec_c))); d_rec_p.append((tp_s3 - tp_s0) / n_pos)
        d_fpr_m.append(float(np.mean(fpr_c))); d_fpr_p.append((fp_s3 - fp_s0) / n_neg)
        d_aur.append(float(np.mean(aur_c))); d_paur.append(float(np.mean(paur_c)))

    r_s3 = [r for r in arm_rows if r["arm"] == "S3"][0]
    r_s0 = [r for r in arm_rows if r["arm"] == "S0"][0]

    def _ci(arr: list[float], obs: float) -> dict[str, Any]:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return {"diff": round(obs, 6), "ci95": [round(float(lo), 6), round(float(hi), 6)]}

    boot = {
        "S3_minus_S0": {
            "macro_recall": _ci(d_rec_m, r_s3["macro_recall"] - r_s0["macro_recall"]),
            "pooled_recall": _ci(d_rec_p, r_s3["pooled_recall"] - r_s0["pooled_recall"]),
            "macro_fpr": _ci(d_fpr_m, r_s3["macro_fpr"] - r_s0["macro_fpr"]),
            "pooled_fpr": _ci(d_fpr_p, r_s3["pooled_fpr"] - r_s0["pooled_fpr"]),
            "macro_auroc": _ci(d_aur, r_s3["macro_auroc"] - r_s0["macro_auroc"]),
            "macro_pauroc_0_05": _ci(d_paur, r_s3["macro_pauroc_0_05"] - r_s0["macro_pauroc_0_05"]),
        }
    }
    (DOCS_8S / "paired_bootstrap.json").write_text(json.dumps(boot, indent=2) + "\n", encoding="utf-8")

    summary = {
        "s0_tp": r_s0["tp"], "s0_fp": r_s0["fp"],
        "s2_tp": [r for r in arm_rows if r["arm"] == "S2"][0]["tp"],
        "s2_fp": [r for r in arm_rows if r["arm"] == "S2"][0]["fp"],
        "s3_tp": r_s3["tp"], "s3_fp": r_s3["fp"],
        "s1_vs_s0_decision_changes": s1_vs_s0_changed,
        "q2_parity_403": q2_403, "q2_parity_437": q2_437,
        "meets_90_5": bool(r_s3["tp"] >= 394 and r_s3["fp"] <= 8),
        "strictly_dominates_s0": bool((r_s3["tp"] > r_s0["tp"] and r_s3["fp"] <= r_s0["fp"]) or (r_s3["fp"] < r_s0["fp"] and r_s3["tp"] >= r_s0["tp"])),
        "cpu_scoring_sec": round(cpu_scoring_sec, 2),
        "total_duration_sec": round(time.perf_counter() - t0, 2),
        "peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / (1024 ** 3), 3),
        "free_disk_gib": round(shutil.disk_usage(root).free / (1024 ** 3), 2),
    }
    (DOCS_8S / "resource_and_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8S fixed multi-resolution detection audit")
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    print(json.dumps(run_phase8s_eval(args.root.resolve()), indent=2))


if __name__ == "__main__":
    main()

