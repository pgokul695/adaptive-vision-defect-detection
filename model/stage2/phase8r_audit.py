"""Phase 8R — CPU-Only Audit of Image-Specific Resolution Weighting vs Reassignment.

Reconciles Phase 8P vs 8Q.2 (Q0 1-step vs 2-step bilinear, Q1 exact parity,
lock tolerance check, archive inventory), then evaluates Q6_T2_IMAGE_MEAN vs
100 seeded within-product derangements and static/learned scalar baselines
on the 403 A-detected MVTec AD1 defective images.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gc
import json
import os
import resource
import shutil
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score
import torch

from model.stage2.phase8m_run import topk_mean_score
from model.stage2.phase8q1_audit import forward_with_temperature
from model.stage2.phase8q_run import CATS, ResolutionSpatialGate, build_8ch_gate_input

ROOT = Path(__file__).resolve().parents[2]
AD1_DIR = ROOT / "mvtec_anomaly_detection"
RUNS_8M = ROOT / "runs/phase8m"
RUNS_8O = ROOT / "runs/phase8o"
RUNS_8Q = ROOT / "runs/phase8q"
DOCS_8O = ROOT / "docs/phase8o"
DOCS_8P = ROOT / "docs/phase8p"
DOCS_8Q2 = ROOT / "docs/phase8q2"
DOCS_8R = ROOT / "docs/phase8r"

N_DERANGEMENTS = 100
N_BOOT = 2000


def exact_ap_fast(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact Average Precision matching sklearn.metrics.average_precision_score."""
    order = np.argsort(-y_score, kind="quicksort")
    s_sorted = y_score[order]
    y_sorted = y_true[order]
    distinct = np.flatnonzero(np.diff(s_sorted))
    idx = np.append(distinct, s_sorted.size - 1)
    tps = np.cumsum(y_sorted, dtype=np.float64)[idx]
    total_pos = tps[-1]
    if total_pos <= 0:
        return 0.0
    prec = tps / (idx + 1.0)
    rec = tps / total_pos
    rec_prev = np.empty_like(rec)
    rec_prev[0] = 0.0
    rec_prev[1:] = rec[:-1]
    return float(np.sum((rec - rec_prev) * prec))


def generate_derangement(n: int, seed: int) -> np.ndarray:
    """Generate a deterministic strict derangement (pi[i] != i for all i)."""
    if n < 2:
        raise ValueError(f"Cannot derange n={n} < 2")
    rng = np.random.Generator(np.random.PCG64(seed))
    while True:
        perm = rng.permutation(n)
        if not np.any(perm == np.arange(n)):
            return perm


def reconcile_8p_8q2(root: Path) -> dict[str, Any]:
    """Reconcile Phase 8P vs 8Q.2 Q0/Q1 parity, lock tolerances, and archive inventory."""
    p1_csv = (DOCS_8P / "p1_vs_p0_primary.csv").read_text(encoding="utf-8").splitlines()
    row_8p = next(csv.DictReader(p1_csv))
    q2_rows = {r["arm"]: r for r in csv.DictReader((DOCS_8Q2 / "arm_comparison.csv").read_text(encoding="utf-8").splitlines())}
    q2_proto = (DOCS_8Q2 / "phase8q2_protocol.yaml").read_text(encoding="utf-8")
    q2_lock = json.loads((DOCS_8Q2 / "phase8q2_protocol_lock.json").read_text(encoding="utf-8"))

    p1 = json.loads((root / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    by_sid = {str(s["sample_id"]): s for s in p1["samples"]}
    th = json.loads((DOCS_8O / "calibration_threshold_lock.json").read_text(encoding="utf-8"))

    per_cat = {}
    q0_1s_cats, q0_2s_cats, q1_cats = [], [], []
    for cat in CATS:
        za = np.load(RUNS_8M / "maps" / cat / "g3_j3_maps.npz", allow_pickle=False)
        zc = np.load(RUNS_8O / "maps" / cat / "c_overlap_896_maps.npz", allow_pickle=False)
        sids = [str(s) for s in za["test_sids"]]
        y = za["test_y"].astype(np.int32)
        sa = np.array([topk_mean_score(za["test_scores_448"][i], 2008) for i in range(len(sids))])
        da = (sa > th["A_448"][cat]["tau"]).astype(np.int32)
        c1, c2, cq1 = [], [], []
        for i, sid in enumerate(sids):
            if y[i] == 1 and da[i] == 1:
                raw_m = cv2.imread(str(AD1_DIR / by_sid[sid]["mask_path"]), cv2.IMREAD_UNCHANGED)
                gt = (raw_m > 0).astype(np.uint8) if raw_m.ndim == 2 else (raw_m.max(axis=2) > 0).astype(np.uint8)
                h, w = gt.shape
                n1 = cv2.resize(za["test_scores_448"][i], (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
                m896 = cv2.resize(za["test_scores_448"][i], (896, 896), interpolation=cv2.INTER_LINEAR)
                n2 = cv2.resize(m896.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
                nc = cv2.resize(zc["test_maps_896"][i], (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
                c1.append(exact_ap_fast(gt.ravel(), n1.ravel()))
                c2.append(exact_ap_fast(gt.ravel(), n2.ravel()))
                cq1.append(exact_ap_fast(gt.ravel(), nc.ravel()))
        za.close(); zc.close()
        per_cat[cat] = {
            "n_a_detected": len(c1),
            "q0_1step": float(np.mean(c1)),
            "q0_2step": float(np.mean(c2)),
            "q0_diff": float(np.mean(c2) - np.mean(c1)),
            "q1_1step": float(np.mean(cq1)),
        }
        q0_1s_cats.append(float(np.mean(c1)))
        q0_2s_cats.append(float(np.mean(c2)))
        q1_cats.append(float(np.mean(cq1)))

    return {
        "q0_8p_reported_unrounded": float(row_8p["macro_p0"]),
        "q0_8q2_reported": float(q2_rows["Q0_GLOBAL"]["macro_ap_403"]),
        "q0_reproduced_1step_448_to_native": float(np.mean(q0_1s_cats)),
        "q0_reproduced_2step_448_to_896_to_native": float(np.mean(q0_2s_cats)),
        "q0_bilinear_resampling_diff": float(np.mean(q0_2s_cats) - np.mean(q0_1s_cats)),
        "q1_8p_reported_unrounded": float(row_8p["macro_p1"]),
        "q1_8q2_reported": float(q2_rows["Q1_FINE"]["macro_ap_403"]),
        "q1_reproduced_1step_896_to_native": float(np.mean(q1_cats)),
        "q1_abs_diff": float(abs(float(row_8p["macro_p1"]) - float(np.mean(q1_cats)))),
        "per_category": per_cat,
        "q2_lock_specified_parity_tolerance": ("tolerance" in q2_proto.lower() or "parity" in q2_proto.lower()),
        "q2_lock_files": list(q2_lock.get("files", {}).keys()),
        "inventory": {
            "a_maps_saved": all((RUNS_8M / "maps" / c / "g3_j3_maps.npz").exists() for c in CATS),
            "c_maps_saved": all((RUNS_8O / "maps" / c / "c_overlap_896_maps.npz").exists() for c in CATS),
            "checkpoint_saved": (RUNS_8Q / "checkpoints/phase8q_gates.pt").exists(),
            "train_streams_saved": all((RUNS_8Q / "streams" / c / "train_streams.npz").exists() for c in CATS),
            "q6_per_image_gate_means_saved_on_disk": False,
            "q6_shuffle_assignments_saved_on_disk": False,
            "q6_reproducible_deterministically_on_cpu": True,
        },
    }


def _eval_single_image(task: tuple[Any, ...]) -> dict[str, Any]:
    """Worker: evaluate 5 scalar arms + 100 deranged scalars for one A-detected defective image."""
    cat, idx, sid, source_group, is_tiny, mask_rel, w_q2, w_q3, w_q4, w_q6p, w_img, w_deranged = task
    za = np.load(RUNS_8M / "maps" / cat / "g3_j3_maps.npz", allow_pickle=False, mmap_mode="r")
    zc = np.load(RUNS_8O / "maps" / cat / "c_overlap_896_maps.npz", allow_pickle=False, mmap_mode="r")
    ma_448 = np.array(za["test_scores_448"][idx], dtype=np.float32)
    mc_896 = np.array(zc["test_maps_896"][idx], dtype=np.float32)
    za.close(); zc.close()

    raw_m = cv2.imread(str(AD1_DIR / mask_rel), cv2.IMREAD_UNCHANGED)
    gt = (raw_m > 0).astype(np.uint8) if raw_m.ndim == 2 else (raw_m.max(axis=2) > 0).astype(np.uint8)
    h, w = gt.shape
    gt_flat = gt.ravel()

    ma_896 = cv2.resize(ma_448, (896, 896), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    ma_nat = cv2.resize(ma_896, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32).ravel()
    mc_nat = cv2.resize(mc_896, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32).ravel()

    diff_ca = mc_nat - ma_nat
    map_l1_vs_5050 = float(abs(w_img - 0.5) * np.mean(np.abs(diff_ca)))
    map_rel_vs_5050 = float(map_l1_vs_5050 / max(float(np.mean(np.abs(0.5 * ma_nat + 0.5 * mc_nat))), 1e-8))

    aps = {
        "Q2_EQUAL_STATIC": exact_ap_fast(gt_flat, ma_nat + w_q2 * diff_ca),
        "Q3_LEARNED_GLOBAL": exact_ap_fast(gt_flat, ma_nat + w_q3 * diff_ca),
        "Q4_LEARNED_PRODUCT": exact_ap_fast(gt_flat, ma_nat + w_q4 * diff_ca),
        "Q6_T2_PRODUCT_MEAN": exact_ap_fast(gt_flat, ma_nat + w_q6p * diff_ca),
        "Q6_T2_IMAGE_MEAN": exact_ap_fast(gt_flat, ma_nat + w_img * diff_ca),
    }
    der_aps = [exact_ap_fast(gt_flat, ma_nat + float(wd) * diff_ca) for wd in w_deranged]

    return {
        "category": cat,
        "sample_id": sid,
        "source_group": source_group,
        "is_tiny": is_tiny,
        "w_img": w_img,
        "map_l1_vs_5050": map_l1_vs_5050,
        "map_rel_vs_5050": map_rel_vs_5050,
        "aps": aps,
        "der_aps": der_aps,
    }


def run_phase8r_audit(root: Path, max_workers: int = 4) -> dict[str, Any]:
    DOCS_8R.mkdir(parents=True, exist_ok=True)
    free_gib = shutil.disk_usage(root).free / (1024 ** 3)
    if free_gib < 15.0:
        raise RuntimeError(f"Insufficient free disk: {free_gib:.2f} GiB < 15.0 GiB")

    t0 = time.perf_counter()
    rec_8p_8q2 = reconcile_8p_8q2(root)
    (DOCS_8R / "reconciliation_8p_8q2.json").write_text(json.dumps(rec_8p_8q2, indent=2) + "\n", encoding="utf-8")

    # CPU-only gate forward for deterministic per-image scalar means and product means
    ckpt = torch.load(RUNS_8Q / "checkpoints/phase8q_gates.pt", map_location="cpu", weights_only=True)
    q6_gate = ResolutionSpatialGate().to("cpu")
    q6_gate.load_state_dict(ckpt["q6_state_dict"])
    q6_gate.eval()

    prod_means_t2: dict[str, float] = {}
    with torch.no_grad():
        for cat in CATS:
            z = np.load(RUNS_8Q / "streams" / cat / "train_streams.npz", allow_pickle=False)
            tr_idx = np.flatnonzero(~z["is_dev"].astype(bool))
            ma_c = z["clean_a"][tr_idx].astype(np.float32)
            mc_c = z["clean_c"][tr_idx].astype(np.float32)
            z.close()
            vals = []
            for st in range(0, len(tr_idx), 16):
                x8 = build_8ch_gate_input(torch.from_numpy(ma_c[st:st + 16]), torch.from_numpy(mc_c[st:st + 16]))
                vals.append(forward_with_temperature(q6_gate, x8, 2.0).mean().item() * len(ma_c[st:st + 16]))
            prod_means_t2[cat] = float(sum(vals) / len(tr_idx))

    p1 = json.loads((root / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    by_sid = {str(s["sample_id"]): s for s in p1["samples"]}
    th = json.loads((DOCS_8O / "calibration_threshold_lock.json").read_text(encoding="utf-8"))

    tot_tp = tot_fn = tot_fp = tot_tn = 0
    tasks: list[tuple[Any, ...]] = []
    scalar_stats: dict[str, Any] = {}

    for cat_idx, cat in enumerate(CATS):
        za = np.load(RUNS_8M / "maps" / cat / "g3_j3_maps.npz", allow_pickle=False)
        zc = np.load(RUNS_8O / "maps" / cat / "c_overlap_896_maps.npz", allow_pickle=False)
        sids = [str(s) for s in za["test_sids"]]
        y = za["test_y"].astype(np.int32)
        sa = np.array([topk_mean_score(za["test_scores_448"][i], 2008) for i in range(len(sids))], dtype=np.float64)
        da = (sa > th["A_448"][cat]["tau"]).astype(np.int32)

        tot_tp += int(((y == 1) & (da == 1)).sum())
        tot_fn += int(((y == 1) & (da == 0)).sum())
        tot_fp += int(((y == 0) & (da == 1)).sum())
        tot_tn += int(((y == 0) & (da == 0)).sum())

        ma_224 = np.stack([cv2.resize(za["test_scores_448"][i], (224, 224), interpolation=cv2.INTER_AREA) for i in range(len(sids))])
        mc_224 = np.stack([cv2.resize(zc["test_maps_896"][i], (224, 224), interpolation=cv2.INTER_AREA) for i in range(len(sids))])
        za.close(); zc.close()

        w_list = []
        with torch.no_grad():
            for st in range(0, len(sids), 16):
                x8 = build_8ch_gate_input(torch.from_numpy(ma_224[st:st + 16]), torch.from_numpy(mc_224[st:st + 16]))
                a_batch = forward_with_temperature(q6_gate, x8, 2.0).numpy()
                w_list.append(a_batch.mean(axis=(1, 2)))
        w_all = np.concatenate(w_list, axis=0).astype(np.float64)

        # 100 predeclared seeded within-product derangements over full product test_sids
        perms = [generate_derangement(len(sids), 80000 + d * 100 + cat_idx) for d in range(N_DERANGEMENTS)]
        w_det = w_all[(y == 1) & (da == 1)]
        scalar_stats[cat] = {
            "n_all_test": int(len(sids)),
            "n_a_detected": int(len(w_det)),
            "mean_all": float(w_all.mean()),
            "std_all": float(w_all.std()),
            "mean_det": float(w_det.mean()),
            "std_det": float(w_det.std()),
            "min_det": float(w_det.min()),
            "p10_det": float(np.percentile(w_det, 10)),
            "p50_det": float(np.percentile(w_det, 50)),
            "p90_det": float(np.percentile(w_det, 90)),
            "max_det": float(w_det.max()),
            "mean_abs_dev_from_050_det": float(np.mean(np.abs(w_det - 0.5))),
        }

        for i, sid in enumerate(sids):
            if y[i] == 1 and da[i] == 1:
                raw_m = cv2.imread(str(AD1_DIR / by_sid[sid]["mask_path"]), cv2.IMREAD_UNCHANGED)
                gt = (raw_m > 0).astype(np.uint8) if raw_m.ndim == 2 else (raw_m.max(axis=2) > 0).astype(np.uint8)
                is_tiny = float(gt.mean()) <= 0.005
                w_der = [float(w_all[p[i]]) for p in perms]
                tasks.append((
                    cat, i, sid,
                    str(by_sid[sid].get("source_group", sid)),
                    is_tiny,
                    str(by_sid[sid]["mask_path"]),
                    0.5,
                    float(ckpt["q3_alpha"]),
                    float(ckpt["q4_alphas"][cat]),
                    prod_means_t2[cat],
                    float(w_all[i]),
                    w_der,
                ))

    assert (tot_tp, tot_fn, tot_fp, tot_tn) == (403, 34, 17, 145)
    assert len(tasks) == 403
    gc.collect()

    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        for res in ex.map(_eval_single_image, tasks, chunksize=4):
            results.append(res)

    by_cat: dict[str, list[dict[str, Any]]] = {c: [] for c in CATS}
    for r in results:
        by_cat[r["category"]].append(r)

    for cat in CATS:
        scalar_stats[cat]["mean_map_l1_vs_5050"] = float(np.mean([r["map_l1_vs_5050"] for r in by_cat[cat]]))
        scalar_stats[cat]["mean_map_rel_vs_5050"] = float(np.mean([r["map_rel_vs_5050"] for r in by_cat[cat]]))
    scalar_stats["MACRO_403"] = {
        "mean_map_l1_vs_5050": float(np.mean([scalar_stats[c]["mean_map_l1_vs_5050"] for c in CATS])),
        "mean_map_rel_vs_5050": float(np.mean([scalar_stats[c]["mean_map_rel_vs_5050"] for c in CATS])),
    }
    (DOCS_8R / "scalar_variation.json").write_text(json.dumps(scalar_stats, indent=2) + "\n", encoding="utf-8")

    # Add mean deranged AP to each record
    for r in results:
        r["aps"]["Q6_T2_IMAGE_MEAN_REASSIGNED"] = float(np.mean(r["der_aps"]))

    arms = [
        "Q2_EQUAL_STATIC",
        "Q3_LEARNED_GLOBAL",
        "Q4_LEARNED_PRODUCT",
        "Q6_T2_PRODUCT_MEAN",
        "Q6_T2_IMAGE_MEAN",
        "Q6_T2_IMAGE_MEAN_REASSIGNED",
    ]
    arm_rows = []
    for arm in arms:
        cat_means = {c: float(np.mean([r["aps"][arm] for r in by_cat[c]])) for c in CATS}
        tiny_means = {c: float(np.mean([r["aps"][arm] for r in by_cat[c] if r["is_tiny"]])) for c in CATS}
        arm_rows.append({
            "arm": arm,
            "macro_ap_403": round(float(np.mean([cat_means[c] for c in CATS])), 6),
            "macro_tiny_ap_161": round(float(np.mean([tiny_means[c] for c in CATS])), 6),
            "macro_lso_403": round(float(np.mean([cat_means[c] for c in CATS if c != "screw"])), 6),
            "screw_ap": round(cat_means["screw"], 6),
            "cable_ap": round(cat_means["cable"], 6),
            "grid_ap": round(cat_means["grid"], 6),
            "capsule_ap": round(cat_means["capsule"], 6),
            "wood_ap": round(cat_means["wood"], 6),
        })
    with open(DOCS_8R / "arm_comparison.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(arm_rows[0].keys()))
        w.writeheader()
        w.writerows(arm_rows)

    # Derangement-to-derangement distribution across the 100 permutations
    der_macro_403 = []
    der_diffs_403 = []
    obs_img_mean_403 = float(np.mean([np.mean([r["aps"]["Q6_T2_IMAGE_MEAN"] for r in by_cat[c]]) for c in CATS]))
    for d in range(N_DERANGEMENTS):
        dm = float(np.mean([np.mean([r["der_aps"][d] for r in by_cat[c]]) for c in CATS]))
        der_macro_403.append(dm)
        der_diffs_403.append(obs_img_mean_403 - dm)
    der_dist = {
        "n_derangements": N_DERANGEMENTS,
        "reassigned_macro_403_mean": float(np.mean(der_macro_403)),
        "reassigned_macro_403_sd": float(np.std(der_macro_403, ddof=1)),
        "reassigned_macro_403_min": float(np.min(der_macro_403)),
        "reassigned_macro_403_max": float(np.max(der_macro_403)),
        "img_mean_minus_reassigned_mean": float(np.mean(der_diffs_403)),
        "img_mean_minus_reassigned_sd_across_perms": float(np.std(der_diffs_403, ddof=1)),
        "img_mean_minus_reassigned_min": float(np.min(der_diffs_403)),
        "img_mean_minus_reassigned_max": float(np.max(der_diffs_403)),
    }
    (DOCS_8R / "derangement_distribution.json").write_text(json.dumps(der_dist, indent=2) + "\n", encoding="utf-8")

    # 2,000 paired product-stratified source-image bootstrap replicates (PCG64(42))
    rng = np.random.Generator(np.random.PCG64(42))
    comparators = [
        "Q6_T2_IMAGE_MEAN_REASSIGNED",
        "Q2_EQUAL_STATIC",
        "Q3_LEARNED_GLOBAL",
        "Q4_LEARNED_PRODUCT",
        "Q6_T2_PRODUCT_MEAN",
    ]
    boot_out: dict[str, Any] = {}
    for ref in comparators:
        diffs_403, diffs_tiny, diffs_lso, diffs_cable = [], [], [], []
        for _ in range(N_BOOT):
            cd, td, ld = [], [], []
            for c in CATS:
                sub = by_cat[c]
                by_g: dict[str, list[int]] = {}
                for j, r in enumerate(sub):
                    by_g.setdefault(r["source_group"], []).append(j)
                gs = [np.array(v, dtype=np.int32) for v in by_g.values()]
                sel = np.concatenate([gs[g] for g in rng.integers(0, len(gs), size=len(gs))])
                d_vals = [sub[j]["aps"]["Q6_T2_IMAGE_MEAN"] - sub[j]["aps"][ref] for j in sel]
                cd.append(float(np.mean(d_vals)))
                if c != "screw":
                    ld.append(float(np.mean(d_vals)))
                if c == "cable":
                    diffs_cable.append(float(np.mean(d_vals)))
                t_vals = [sub[j]["aps"]["Q6_T2_IMAGE_MEAN"] - sub[j]["aps"][ref] for j in sel if sub[j]["is_tiny"]]
                if t_vals:
                    td.append(float(np.mean(t_vals)))
            diffs_403.append(float(np.mean(cd)))
            diffs_lso.append(float(np.mean(ld)))
            diffs_tiny.append(float(np.mean(td)))

        def _ci(arr: list[float], obs_val: float) -> dict[str, Any]:
            lo, hi = np.percentile(arr, [2.5, 97.5])
            return {"diff": round(obs_val, 6), "ci95": [round(float(lo), 6), round(float(hi), 6)]}

        obs_403 = float(np.mean([np.mean([r["aps"]["Q6_T2_IMAGE_MEAN"] - r["aps"][ref] for r in by_cat[c]]) for c in CATS]))
        obs_tiny = float(np.mean([np.mean([r["aps"]["Q6_T2_IMAGE_MEAN"] - r["aps"][ref] for r in by_cat[c] if r["is_tiny"]]) for c in CATS]))
        obs_lso = float(np.mean([np.mean([r["aps"]["Q6_T2_IMAGE_MEAN"] - r["aps"][ref] for r in by_cat[c]]) for c in CATS if c != "screw"]))
        obs_cab = float(np.mean([r["aps"]["Q6_T2_IMAGE_MEAN"] - r["aps"][ref] for r in by_cat["cable"]]))
        boot_out[f"Q6_T2_IMAGE_MEAN_minus_{ref}"] = {
            "macro_403": _ci(diffs_403, obs_403),
            "tiny_161": _ci(diffs_tiny, obs_tiny),
            "lso_308": _ci(diffs_lso, obs_lso),
            "cable_87": _ci(diffs_cable, obs_cab),
        }
    (DOCS_8R / "paired_bootstrap.json").write_text(json.dumps(boot_out, indent=2) + "\n", encoding="utf-8")

    # Resource log
    max_rss_self = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    max_rss_child = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    res_log = {
        "duration_sec": round(time.perf_counter() - t0, 2),
        "max_workers": max_workers,
        "peak_rss_self_gib": round(max_rss_self * 1024 / (1024 ** 3), 3),
        "peak_rss_children_gib": round(max_rss_child * 1024 / (1024 ** 3), 3),
        "free_disk_gib": round(shutil.disk_usage(root).free / (1024 ** 3), 2),
        "detection_confusion_matrix": {"tp": tot_tp, "fn": tot_fn, "fp": tot_fp, "tn": tot_tn},
    }
    (DOCS_8R / "resource_log.json").write_text(json.dumps(res_log, indent=2) + "\n", encoding="utf-8")
    return {"arm_rows": arm_rows, "der_dist": der_dist, "boot_out": boot_out, "res_log": res_log}


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8R CPU-only audit")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--max-workers", type=int, default=4)
    args = parser.parse_args()
    out = run_phase8r_audit(args.root.resolve(), max_workers=args.max_workers)
    print(json.dumps(out["res_log"], indent=2))


if __name__ == "__main__":
    main()

