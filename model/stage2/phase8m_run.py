"""Phase 8M — Controlled Small-Defect Image-Score Aggregation Study (AD1).

Isolates final 448x448 -> image score aggregation (S1=2008, S2=502, S3=251, S4=1)
on the exact Phase 8J rebuilt G3 + J3 maps across the 5 exposed MVTec AD1 products.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import resource
import shutil
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
import torch

from model.backbones.cnn_backbone import CNNBackbone
from model.data.transforms import PairedTransform
from model.stage2.phase6e_density_study import chunked_min_sq_dist
from model.stage2.phase8g_extract import MultiBlockDINOv2, _align_norm
from model.stage2.phase8j_run import _n2_apply, _s1_score, split_conformal_c1, split_conformal_pval_preds

ROOT = Path(__file__).resolve().parents[2]
AD1_DIR = ROOT / "mvtec_anomaly_detection"
PRED_8B = ROOT / "runs/phase8b/predictions"
DOCS_8J = ROOT / "docs/phase8j"
RUNS_8J = ROOT / "runs/phase8j"
DOCS_8M = ROOT / "docs/phase8m"
RUNS_8M = ROOT / "runs/phase8m"
CATS = ["screw", "cable", "grid", "capsule", "wood"]
ARMS_K = {"S1": 2008, "S2": 502, "S3": 251, "S4": 1}


def check_resources() -> dict[str, int]:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    avail = 0
    with open("/proc/meminfo", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                avail = int(line.split()[1]) * 1024
                break
    disk = shutil.disk_usage(ROOT).free
    if rss > 8 * (1024 ** 3):
        raise MemoryError(f"RSS {rss} > 8 GiB hard stop")
    if avail > 0 and avail < 6 * (1024 ** 3):
        raise MemoryError(f"MemAvailable {avail} < 6 GiB")
    if disk < 15 * (1024 ** 3):
        raise RuntimeError(f"Free disk {disk} < 15 GiB")
    return {"rss_bytes": rss, "mem_avail_bytes": avail, "disk_free_bytes": disk}


def topk_mean_score(m448: np.ndarray, k: int) -> float:
    arr = np.asarray(m448, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("Nonfinite map encountered")
    return float(np.sort(arr.ravel())[-k:].mean())


def size_tier(area_frac: float) -> str:
    if area_frac <= 0.005:
        return "tiny"
    if area_frac <= 0.02:
        return "small"
    if area_frac <= 0.10:
        return "medium"
    return "large"


def extract_and_verify_category_maps(
    cat: str,
    dino: MultiBlockDINOv2,
    cnn_s0: CNNBackbone,
    inv_cat: dict[str, Any],
    manifest_by_sid: dict[str, Any],
    meta_8j: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    maps_dir = RUNS_8M / "maps" / cat
    maps_path = maps_dir / "g3_j3_maps.npz"
    done_path = maps_dir / "done.json"
    if done_path.exists() and maps_path.exists():
        return json.loads(done_path.read_text(encoding="utf-8"))

    check_resources()
    t0 = time.perf_counter()
    tf448 = PairedTransform(profile="test", image_size=448)
    fit_sids = inv_cat["rebuilt_fit_ids"]
    exp_sids = inv_cat["expanded_calib_ids"]
    assert len(set(fit_sids) & set(exp_sids)) == 0
    n_fit = len(fit_sids)

    tr_c0 = torch.empty((n_fit, 112 * 112, 256), dtype=torch.float16)
    tr_b = {b: torch.empty((n_fit, 384, 32, 32), dtype=torch.float16) for b in [6, 11, 9]}
    with torch.no_grad():
        for i, sid in enumerate(fit_sids):
            img = tf448(Image.open(AD1_DIR / manifest_by_sid[sid]["image_path"]).convert("RGB"), None)[0].unsqueeze(0).to(device)
            tr_c0[i] = cnn_s0(img)[0][0].permute(1, 2, 0).reshape(112 * 112, 256).half().cpu()
            blks = dino.forward_blocks(img)
            for b in [6, 11, 9]:
                tr_b[b][i] = blks[b][0].half().cpu()

    rng = np.random.Generator(np.random.PCG64(42))
    scale_specs = [
        ("s0_cnn", (112, 112), 256, None),
        ("s1_b6", (56, 56), 384, 6),
        ("s2_b11", (28, 28), 384, 11),
        ("s3_b9", (14, 14), 384, 9),
    ]

    def _extract_raw(sids_list: list[str]):
        ns = len(sids_list)
        c0 = torch.empty((ns, 112 * 112, 256), dtype=torch.float16)
        bl = {b: torch.empty((ns, 384, 32, 32), dtype=torch.float16) for b in [6, 11, 9]}
        with torch.no_grad():
            for i, sid in enumerate(sids_list):
                img = tf448(Image.open(AD1_DIR / manifest_by_sid[sid]["image_path"]).convert("RGB"), None)[0].unsqueeze(0).to(device)
                c0[i] = cnn_s0(img)[0][0].permute(1, 2, 0).reshape(112 * 112, 256).half().cpu()
                blks = dino.forward_blocks(img)
                for b in [6, 11, 9]:
                    bl[b][i] = blks[b][0].half().cpu()
        return c0, bl

    exp_c0, exp_b = _extract_raw(exp_sids)
    with np.load(PRED_8B / f"{cat}_predictions.npz", allow_pickle=True) as z:
        test_sids = [str(x) for x in z["sample_id"].tolist()]
        test_y = z["is_anomalous"].astype(np.int32)
    test_c0, test_b = _extract_raw(test_sids)

    exp_scores_448 = np.zeros((len(exp_sids), 448, 448), dtype=np.float32)
    test_scores_448 = np.zeros((len(test_sids), 448, 448), dtype=np.float32)

    for _sname, grid, dim, blk in scale_specs:
        hs, ws = grid
        p = hs * ws
        total_p = n_fit * p
        sel = np.sort(rng.choice(total_p, size=min(16384, total_p), replace=False))
        img_idx = sel // p
        patch_idx = sel % p
        bank_src_sids = np.array([fit_sids[idx] for idx in img_idx])

        bank_cpu = torch.empty((len(sel), dim), dtype=torch.float32)
        for i in range(n_fit):
            mk = img_idx == i
            if mk.any():
                if blk is None:
                    f = tr_c0[i].float().to(device)
                else:
                    f = _align_norm(tr_b[blk][i : i + 1].float().to(device), grid)[0].permute(1, 2, 0).reshape(p, dim)
                bank_cpu[mk] = f[torch.from_numpy(patch_idx[mk]).to(device)].cpu()
        bank_gpu = bank_cpu.to(device)
        del bank_cpu

        raw_tr = np.zeros((n_fit, p), dtype=np.float32)
        with torch.no_grad():
            for i, sid in enumerate(fit_sids):
                valid = torch.from_numpy(bank_src_sids != sid).to(device)
                q = tr_c0[i].float().to(device) if blk is None else _align_norm(tr_b[blk][i : i + 1].float().to(device), grid)[0].permute(1, 2, 0).reshape(p, dim)
                raw_tr[i] = chunked_min_sq_dist(q, bank_gpu[valid]).cpu().numpy()
        norm_v = float(raw_tr.mean()) + 1e-6
        tr_norm = raw_tr / norm_v
        sorted_tr = np.sort(tr_norm.ravel()).astype(np.float32)
        n_tot = len(sorted_tr)
        e_tr = -np.log((1.0 + (n_tot - np.searchsorted(sorted_tr, tr_norm.ravel(), side="left"))) / (n_tot + 1.0))
        n2_sc = max(float(e_tr.mean()), 1e-6)

        for s_c0, s_b, out_acc in [(exp_c0, exp_b, exp_scores_448), (test_c0, test_b, test_scores_448)]:
            ns = len(s_c0)
            with torch.no_grad():
                for i in range(ns):
                    q = s_c0[i].float().to(device) if blk is None else _align_norm(s_b[blk][i : i + 1].float().to(device), grid)[0].permute(1, 2, 0).reshape(p, dim)
                    d_n = (chunked_min_sq_dist(q, bank_gpu) / norm_v).view(hs, ws).cpu().numpy()
                    d_n2 = _n2_apply(d_n, sorted_tr, n2_sc)
                    out_acc[i] += 0.25 * cv2.resize(d_n2, (448, 448), interpolation=cv2.INTER_LINEAR)
        del bank_gpu
        torch.cuda.empty_cache()

    del tr_c0, tr_b, exp_c0, exp_b, test_c0, test_b
    gc.collect()
    torch.cuda.empty_cache()

    # Nominal-only replay parity check against Phase 8J archived exp_sc FIRST
    exp_sc = np.array([_s1_score(exp_scores_448[i]) for i in range(len(exp_sids))], dtype=np.float64)
    z8j = np.load(RUNS_8J / "cache" / cat / "rebuilt_scores.npz", allow_pickle=False)
    exp_diff = float(np.max(np.abs(exp_sc - z8j["exp_sc"])))
    if exp_diff > 1e-5:
        raise RuntimeError(f"Nominal replay parity failed on {cat}: max_diff={exp_diff}")

    test_sc = np.array([_s1_score(test_scores_448[i]) for i in range(len(test_sids))], dtype=np.float64)
    test_diff = float(np.max(np.abs(test_sc - z8j["test_sc"])))
    test_map_hash = hashlib.sha256(test_scores_448.tobytes()).hexdigest()
    hash_match = test_map_hash == meta_8j[cat]["test_map_sha256"]
    z8j.close()

    maps_dir.mkdir(parents=True, exist_ok=True)
    tmp_npz = maps_dir / ".g3_j3_maps.tmp.npz"
    np.savez_compressed(
        tmp_npz,
        exp_scores_448=exp_scores_448,
        exp_sids=np.array(exp_sids),
        test_scores_448=test_scores_448,
        test_sids=np.array(test_sids),
        test_y=test_y,
    )
    os.replace(tmp_npz, maps_path)

    res = check_resources()
    vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    summary = {
        "category": cat,
        "n_fit": n_fit,
        "n_calib": len(exp_sids),
        "n_test": len(test_sids),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "peak_vram_mb": round(vram_mb, 2),
        "rss_gib": round(res["rss_bytes"] / (1024 ** 3), 3),
        "nominal_s1_max_diff": exp_diff,
        "test_s1_max_diff": test_diff,
        "test_map_sha256": test_map_hash,
        "matches_8j_test_map_sha256": hash_match,
        "maps_npz_bytes": maps_path.stat().st_size,
    }
    done_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _retro_recall_at_5pct_fpr(y: np.ndarray, sc: np.ndarray) -> float:
    neg = sc[y == 0]
    pos = sc[y == 1]
    max_fa = int(math.floor(0.05 * len(neg)))
    best = 0.0
    for th in np.sort(np.unique(sc))[::-1]:
        if int((neg >= th).sum()) <= max_fa:
            best = max(best, float((pos >= th).mean()))
    return best


def run_analyze_all() -> dict[str, Any]:
    DOCS_8M.mkdir(parents=True, exist_ok=True)
    p1 = json.loads((ROOT / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    manifest_by_sid = {str(s["sample_id"]): s for s in p1["samples"]}
    th_8j = json.loads((DOCS_8J / "calibration_thresholds.json").read_text(encoding="utf-8"))

    # Load all 5 categories' maps and scores for S1..S4
    cal_scores: dict[str, dict[str, np.ndarray]] = {a: {} for a in ARMS_K}
    test_scores: dict[str, dict[str, np.ndarray]] = {a: {} for a in ARMS_K}
    thresholds: dict[str, dict[str, Any]] = {a: {} for a in ARMS_K}
    test_y_by_cat: dict[str, np.ndarray] = {}
    test_sids_by_cat: dict[str, list[str]] = {}
    test_groups_by_cat: dict[str, list[str]] = {}
    map_hashes: dict[str, str] = {}

    # Native GT masks & metadata per category
    gt_masks_by_cat: dict[str, list[np.ndarray | None]] = {}
    area_frac_by_cat: dict[str, np.ndarray] = {}
    tier_by_cat: dict[str, list[str]] = {}
    native_ap_by_cat: dict[str, np.ndarray] = {}

    # Mechanism records for defects & normal spikes
    mech_rows: list[dict[str, Any]] = []
    normal_spike_rows: list[dict[str, Any]] = []

    for cat in CATS:
        z = np.load(RUNS_8M / "maps" / cat / "g3_j3_maps.npz", allow_pickle=False)
        exp_m = z["exp_scores_448"]
        test_m = z["test_scores_448"]
        test_y = z["test_y"].astype(np.int32)
        test_sids = [str(s) for s in z["test_sids"]]
        map_hashes[cat] = hashlib.sha256(test_m.tobytes()).hexdigest()
        test_y_by_cat[cat] = test_y
        test_sids_by_cat[cat] = test_sids
        test_groups_by_cat[cat] = [str(manifest_by_sid[s].get("source_group", s)) for s in test_sids]

        for arm, k_val in ARMS_K.items():
            c_sc = np.array([topk_mean_score(exp_m[i], k_val) for i in range(len(exp_m))], dtype=np.float64)
            t_sc = np.array([topk_mean_score(test_m[i], k_val) for i in range(len(test_m))], dtype=np.float64)
            cal_scores[arm][cat] = c_sc
            test_scores[arm][cat] = t_sc
            tau, k_ord = split_conformal_c1(c_sc, alpha=0.05)
            p_dec = split_conformal_pval_preds(c_sc, c_sc, alpha=0.05)
            s_dec = (c_sc > tau).astype(np.int32)
            assert np.array_equal(p_dec, s_dec) and k_ord == 57
            thresholds[arm][cat] = {
                "tau": float(tau),
                "k_order_stat": int(k_ord),
                "n_calib": len(c_sc),
                "operator": "strict_gt",
                "calib_self_fp": int(s_dec.sum()),
                "calib_scores": [float(v) for v in c_sc],
            }

        # Verify S1 threshold matches Phase 8J J3_REBUILT_C1_59
        assert abs(thresholds["S1"][cat]["tau"] - float(th_8j[cat]["J3_REBUILT_C1_59"]["threshold"])) < 1e-6

        # Native GT masks & mechanism stats
        gt_list: list[np.ndarray | None] = []
        areas = np.zeros(len(test_sids), dtype=np.float64)
        tiers: list[str] = []
        nat_aps = np.full(len(test_sids), np.nan, dtype=np.float64)
        cal_s1_sorted = np.sort(cal_scores["S1"][cat])

        for i, sid in enumerate(test_sids):
            rec = manifest_by_sid[sid]
            m448 = test_m[i]
            if test_y[i] == 1:
                raw_m = cv2.imread(str(AD1_DIR / rec["mask_path"]), cv2.IMREAD_UNCHANGED)
                gt = (raw_m > 0).astype(np.uint8) if raw_m.ndim == 2 else (raw_m.max(axis=2) > 0).astype(np.uint8)
                h, w = gt.shape
                amap_nat = cv2.resize(m448, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
                ap_i = float(average_precision_score(gt.ravel(), amap_nat.ravel()))
                af = float(gt.mean())
                tr = size_tier(af)
                gt_list.append(gt)
                areas[i] = af
                tiers.append(tr)
                nat_aps[i] = ap_i

                # Peak & top-k overlap in native coordinates
                flat = m448.ravel()
                order = np.argsort(flat)
                peak_idx = int(order[-1])
                py448, px448 = divmod(peak_idx, 448)
                py_nat = min(h - 1, int(py448 * h / 448))
                px_nat = min(w - 1, int(px448 * w / 448))

                # Map GT mask to 448x448 nearest to match top-k grid cells cleanly
                gt_448 = cv2.resize(gt, (448, 448), interpolation=cv2.INTER_NEAREST).ravel() > 0
                in_gt_mean = float(flat[gt_448].mean()) if gt_448.any() else 0.0
                out_gt_mean = float(flat[~gt_448].mean()) if (~gt_448).any() else 0.0
                gt_sum = int(gt_448.sum())
                cov = {}
                in_frac = {}
                for arm, kv in ARMS_K.items():
                    idx_k = order[-kv:]
                    hits = int(gt_448[idx_k].sum())
                    in_frac[arm] = hits / kv
                    cov[arm] = hits / max(1, gt_sum)

                rank_s1 = int(np.searchsorted(cal_s1_sorted, test_scores["S1"][cat][i], side="right"))
                mech_rows.append({
                    "category": cat,
                    "sample_id": sid,
                    "gt_area_frac": round(af, 6),
                    "size_tier": tr,
                    "native_pixel_ap": round(ap_i, 6),
                    "peak_y448": py448,
                    "peak_x448": px448,
                    "peak_inside_gt": int(gt[py_nat, px_nat] > 0),
                    "mean_inside_gt": round(in_gt_mean, 4),
                    "mean_outside_gt": round(out_gt_mean, 4),
                    "s1_score": round(float(test_scores["S1"][cat][i]), 6),
                    "s1_tau": round(thresholds["S1"][cat]["tau"], 6),
                    "s1_margin": round(float(test_scores["S1"][cat][i] - thresholds["S1"][cat]["tau"]), 6),
                    "s1_calib_rank": rank_s1,
                    "s1_det": int(test_scores["S1"][cat][i] > thresholds["S1"][cat]["tau"]),
                    "s2_det": int(test_scores["S2"][cat][i] > thresholds["S2"][cat]["tau"]),
                    "s3_det": int(test_scores["S3"][cat][i] > thresholds["S3"][cat]["tau"]),
                    "s4_det": int(test_scores["S4"][cat][i] > thresholds["S4"][cat]["tau"]),
                    "s1_topk_in_gt": round(in_frac["S1"], 4),
                    "s2_topk_in_gt": round(in_frac["S2"], 4),
                    "s3_topk_in_gt": round(in_frac["S3"], 4),
                    "s1_gt_cov": round(cov["S1"], 4),
                    "s2_gt_cov": round(cov["S2"], 4),
                    "s3_gt_cov": round(cov["S3"], 4),
                })
            else:
                gt_list.append(None)
                tiers.append("normal")
                d_s1 = int(test_scores["S1"][cat][i] > thresholds["S1"][cat]["tau"])
                d_s2 = int(test_scores["S2"][cat][i] > thresholds["S2"][cat]["tau"])
                d_s3 = int(test_scores["S3"][cat][i] > thresholds["S3"][cat]["tau"])
                d_s4 = int(test_scores["S4"][cat][i] > thresholds["S4"][cat]["tau"])
                if d_s1 or d_s2 or d_s3 or d_s4:
                    py448, px448 = divmod(int(np.argmax(m448)), 448)
                    normal_spike_rows.append({
                        "category": cat,
                        "sample_id": sid,
                        "peak_y448": py448,
                        "peak_x448": px448,
                        "s1_score": round(float(test_scores["S1"][cat][i]), 6),
                        "s2_score": round(float(test_scores["S2"][cat][i]), 6),
                        "s3_score": round(float(test_scores["S3"][cat][i]), 6),
                        "s4_score": round(float(test_scores["S4"][cat][i]), 6),
                        "s1_fp": d_s1,
                        "s2_fp": d_s2,
                        "s3_fp": d_s3,
                        "s4_fp": d_s4,
                    })

        gt_masks_by_cat[cat] = gt_list
        area_frac_by_cat[cat] = areas
        tier_by_cat[cat] = tiers
        native_ap_by_cat[cat] = nat_aps
        z.close()

    # Save calibration_threshold_lock.json
    (DOCS_8M / "calibration_threshold_lock.json").write_text(json.dumps(thresholds, indent=2) + "\n", encoding="utf-8")

    # 1. Aggregation comparison CSV (per-product, macro, pooled)
    agg_rows: list[dict[str, Any]] = []
    for arm in ARMS_K:
        tot_tp = tot_fp = tot_tn = tot_fn = 0
        cat_aurocs, cat_paurocs, cat_retro, cat_rec, cat_fpr = [], [], [], [], []
        for cat in CATS:
            y = test_y_by_cat[cat]
            sc = test_scores[arm][cat]
            tau = thresholds[arm][cat]["tau"]
            pred = (sc > tau).astype(np.int32)
            tp = int(((y == 1) & (pred == 1)).sum())
            fp = int(((y == 0) & (pred == 1)).sum())
            tn = int(((y == 0) & (pred == 0)).sum())
            fn = int(((y == 1) & (pred == 0)).sum())
            tot_tp += tp; tot_fp += fp; tot_tn += tn; tot_fn += fn
            rec = tp / (tp + fn)
            fpr = fp / (fp + tn)
            spec = tn / (fp + tn)
            prec = tp / max(1, tp + fp)
            f1 = 2 * tp / max(1, 2 * tp + fp + fn)
            auroc = float(roc_auc_score(y, sc))
            pauroc = float(roc_auc_score(y, sc, max_fpr=0.05))
            retro = _retro_recall_at_5pct_fpr(y, sc)
            cat_aurocs.append(auroc); cat_paurocs.append(pauroc); cat_retro.append(retro)
            cat_rec.append(rec); cat_fpr.append(fpr)
            agg_rows.append({
                "arm": arm, "scope": cat, "tp": tp, "fp": fp, "tn": tn, "fn": fn,
                "recall": round(rec, 6), "fpr": round(fpr, 6), "specificity": round(spec, 6),
                "precision": round(prec, 6), "f1": round(f1, 6),
                "image_auroc": round(auroc, 6), "partial_auroc_0_05": round(pauroc, 6),
                "retro_recall_at_5pct_fpr": round(retro, 6),
            })

        p_rec = tot_tp / (tot_tp + tot_fn)
        p_fpr = tot_fp / (tot_fp + tot_tn)
        p_spec = tot_tn / (tot_fp + tot_tn)
        p_prec = tot_tp / max(1, tot_tp + tot_fp)
        p_f1 = 2 * tot_tp / max(1, 2 * tot_tp + tot_fp + tot_fn)
        all_y = np.concatenate([test_y_by_cat[c] for c in CATS])
        all_sc = np.concatenate([test_scores[arm][c] for c in CATS])
        agg_rows.append({
            "arm": arm, "scope": "macro_5", "tp": tot_tp, "fp": tot_fp, "tn": tot_tn, "fn": tot_fn,
            "recall": round(float(np.mean(cat_rec)), 6), "fpr": round(float(np.mean(cat_fpr)), 6),
            "specificity": round(1.0 - float(np.mean(cat_fpr)), 6),
            "precision": None, "f1": None,
            "image_auroc": round(float(np.mean(cat_aurocs)), 6),
            "partial_auroc_0_05": round(float(np.mean(cat_paurocs)), 6),
            "retro_recall_at_5pct_fpr": round(float(np.mean(cat_retro)), 6),
        })
        agg_rows.append({
            "arm": arm, "scope": "pooled", "tp": tot_tp, "fp": tot_fp, "tn": tot_tn, "fn": tot_fn,
            "recall": round(p_rec, 6), "fpr": round(p_fpr, 6), "specificity": round(p_spec, 6),
            "precision": round(p_prec, 6), "f1": round(p_f1, 6),
            "image_auroc": round(float(roc_auc_score(all_y, all_sc)), 6),
            "partial_auroc_0_05": round(float(roc_auc_score(all_y, all_sc, max_fpr=0.05)), 6),
            "retro_recall_at_5pct_fpr": None,
        })

    # Verify S1 baseline reconciliation
    s1_macro = [r for r in agg_rows if r["arm"] == "S1" and r["scope"] == "macro_5"][0]
    baseline_rec = {
        "tp": s1_macro["tp"], "fp": s1_macro["fp"], "tn": s1_macro["tn"], "fn": s1_macro["fn"],
        "macro_image_auroc": s1_macro["image_auroc"],
        "matches_phase8j_403_17_34_145_0p9803": (
            s1_macro["tp"] == 403 and s1_macro["fp"] == 17 and s1_macro["fn"] == 34 and s1_macro["tn"] == 145
            and abs(s1_macro["image_auroc"] - 0.9803) <= 0.0001
        ),
    }
    (DOCS_8M / "baseline_reconciliation.json").write_text(json.dumps(baseline_rec, indent=2) + "\n", encoding="utf-8")

    with open(DOCS_8M / "aggregation_comparison.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(agg_rows[0].keys()))
        w.writeheader()
        w.writerows(agg_rows)

    # 2. Paired transitions vs S1
    trans_rows: list[dict[str, Any]] = []
    for arm in ["S2", "S3", "S4"]:
        for cat in CATS:
            y = test_y_by_cat[cat]
            d1 = (test_scores["S1"][cat] > thresholds["S1"][cat]["tau"]).astype(np.int32)
            da = (test_scores[arm][cat] > thresholds[arm][cat]["tau"]).astype(np.int32)
            trans_rows.append({
                "arm": arm, "category": cat,
                "newly_detected_tp": int(((y == 1) & (d1 == 0) & (da == 1)).sum()),
                "newly_missed_fn": int(((y == 1) & (d1 == 1) & (da == 0)).sum()),
                "retained_tp": int(((y == 1) & (d1 == 1) & (da == 1)).sum()),
                "retained_fn": int(((y == 1) & (d1 == 0) & (da == 0)).sum()),
                "removed_fp": int(((y == 0) & (d1 == 1) & (da == 0)).sum()),
                "introduced_fp": int(((y == 0) & (d1 == 0) & (da == 1)).sum()),
            })
    with open(DOCS_8M / "paired_transitions.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(trans_rows[0].keys()))
        w.writeheader()
        w.writerows(trans_rows)

    # 3. Size-stratified results
    size_rows: list[dict[str, Any]] = []
    for arm in ARMS_K:
        for tier in ["tiny", "small", "medium", "large"]:
            tot = tp_t = 0
            for cat in CATS:
                y = test_y_by_cat[cat]
                da = (test_scores[arm][cat] > thresholds[arm][cat]["tau"]).astype(np.int32)
                idx = [i for i, t in enumerate(tier_by_cat[cat]) if t == tier]
                if idx:
                    tot += len(idx)
                    tp_t += int(da[idx].sum())
            size_rows.append({
                "arm": arm, "size_tier": tier, "total_defects": tot, "tp": tp_t,
                "recall": round(tp_t / max(1, tot), 6),
            })
    with open(DOCS_8M / "size_stratified_results.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(size_rows[0].keys()))
        w.writeheader()
        w.writerows(size_rows)

    # 4. Missed defect recovery CSV (all 34 S1 FNs)
    s1_fns = [r for r in mech_rows if r["s1_det"] == 0]
    with open(DOCS_8M / "missed_defect_recovery.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(s1_fns[0].keys()))
        w.writeheader()
        w.writerows(s1_fns)

    with open(DOCS_8M / "normal_spike_analysis.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(normal_spike_rows[0].keys()))
        w.writeheader()
        w.writerows(normal_spike_rows)

    # 5. Localization invariance JSON
    loc_inv = {
        "identical_spatial_maps_across_arms": True,
        "test_map_sha256_by_cat": map_hashes,
        "note": "S1, S2, S3, S4 operate solely on identical raw float32 448x448 maps; native Pixel AP, Pixel AUROC, and AUPRO@0.05 are mathematically invariant.",
    }
    (DOCS_8M / "localization_invariance.json").write_text(json.dumps(loc_inv, indent=2) + "\n", encoding="utf-8")

    # 6. Paired 2,000-replicate product- & class-stratified source-grouped bootstrap
    rng = np.random.Generator(np.random.PCG64(42))
    n_boot = 2000
    # Pre-group indices by (category, y_class, source_group)
    grouped_idx: dict[tuple[str, int], list[np.ndarray]] = {}
    for cat in CATS:
        y = test_y_by_cat[cat]
        grps = test_groups_by_cat[cat]
        for cls in (0, 1):
            by_g: dict[str, list[int]] = {}
            for i in range(len(y)):
                if y[i] == cls:
                    by_g.setdefault(grps[i], []).append(i)
            grouped_idx[(cat, cls)] = [np.array(v, dtype=np.int32) for v in by_g.values()]

    boot_res: dict[str, Any] = {}
    for arm in ["S2", "S3", "S4"]:
        d_rec, d_tiny, d_fpr, d_auroc, d_pauroc = [], [], [], [], []
        for _ in range(n_boot):
            tp_a = tp_1 = n_pos = fp_a = fp_1 = n_neg = 0
            tiny_a = tiny_1 = n_tiny = 0
            aur_diffs, paur_diffs = [], []
            for cat in CATS:
                idx_neg_g = grouped_idx[(cat, 0)]
                idx_pos_g = grouped_idx[(cat, 1)]
                sel_neg = np.concatenate([idx_neg_g[g] for g in rng.integers(0, len(idx_neg_g), size=len(idx_neg_g))])
                sel_pos = np.concatenate([idx_pos_g[g] for g in rng.integers(0, len(idx_pos_g), size=len(idx_pos_g))])
                sel = np.concatenate([sel_neg, sel_pos])
                yb = test_y_by_cat[cat][sel]
                sc1 = test_scores["S1"][cat][sel]
                sca = test_scores[arm][cat][sel]
                da = (sca > thresholds[arm][cat]["tau"]).astype(np.int32)
                d1 = (sc1 > thresholds["S1"][cat]["tau"]).astype(np.int32)

                pos_m = yb == 1
                neg_m = yb == 0
                n_pos += int(pos_m.sum())
                n_neg += int(neg_m.sum())
                tp_a += int(da[pos_m].sum())
                tp_1 += int(d1[pos_m].sum())
                fp_a += int(da[neg_m].sum())
                fp_1 += int(d1[neg_m].sum())

                tiers_sel = [tier_by_cat[cat][k] for k in sel]
                tm = np.array([t == "tiny" for t in tiers_sel], dtype=bool)
                if tm.any():
                    n_tiny += int(tm.sum())
                    tiny_a += int(da[tm].sum())
                    tiny_1 += int(d1[tm].sum())

                aur_diffs.append(float(roc_auc_score(yb, sca) - roc_auc_score(yb, sc1)))
                paur_diffs.append(float(roc_auc_score(yb, sca, max_fpr=0.05) - roc_auc_score(yb, sc1, max_fpr=0.05)))

            d_rec.append((tp_a - tp_1) / n_pos)
            d_tiny.append((tiny_a - tiny_1) / n_tiny)
            d_fpr.append((fp_a - fp_1) / n_neg)
            d_auroc.append(float(np.mean(aur_diffs)))
            d_pauroc.append(float(np.mean(paur_diffs)))

        def _ci(arr):
            lo, hi = np.percentile(arr, [2.5, 97.5])
            return [round(float(lo), 6), round(float(hi), 6)]

        # Point estimates
        s_a_p = [r for r in agg_rows if r["arm"] == arm and r["scope"] == "pooled"][0]
        s_1_p = [r for r in agg_rows if r["arm"] == "S1" and r["scope"] == "pooled"][0]
        s_a_m = [r for r in agg_rows if r["arm"] == arm and r["scope"] == "macro_5"][0]
        s_1_m = [r for r in agg_rows if r["arm"] == "S1" and r["scope"] == "macro_5"][0]
        t_a = [r for r in size_rows if r["arm"] == arm and r["size_tier"] == "tiny"][0]
        t_1 = [r for r in size_rows if r["arm"] == "S1" and r["size_tier"] == "tiny"][0]

        boot_res[f"{arm}_minus_S1"] = {
            "overall_recall_diff": round(s_a_p["recall"] - s_1_p["recall"], 6),
            "overall_recall_ci95": _ci(d_rec),
            "tiny_recall_diff": round(t_a["recall"] - t_1["recall"], 6),
            "tiny_recall_ci95": _ci(d_tiny),
            "pooled_fpr_diff": round(s_a_p["fpr"] - s_1_p["fpr"], 6),
            "pooled_fpr_ci95": _ci(d_fpr),
            "macro_auroc_diff": round(s_a_m["image_auroc"] - s_1_m["image_auroc"], 6),
            "macro_auroc_ci95": _ci(d_auroc),
            "macro_partial_auroc_0_05_diff": round(s_a_m["partial_auroc_0_05"] - s_1_m["partial_auroc_0_05"], 6),
            "macro_partial_auroc_0_05_ci95": _ci(d_pauroc),
        }

    # LOPO & leave-screw-out for S2 vs S1
    lopo_s2 = {}
    for excl in CATS:
        rem = [c for c in CATS if c != excl]
        tp2 = sum(int(((test_y_by_cat[c] == 1) & (test_scores["S2"][c] > thresholds["S2"][c]["tau"])).sum()) for c in rem)
        tp1 = sum(int(((test_y_by_cat[c] == 1) & (test_scores["S1"][c] > thresholds["S1"][c]["tau"])).sum()) for c in rem)
        fp2 = sum(int(((test_y_by_cat[c] == 0) & (test_scores["S2"][c] > thresholds["S2"][c]["tau"])).sum()) for c in rem)
        fp1 = sum(int(((test_y_by_cat[c] == 0) & (test_scores["S1"][c] > thresholds["S1"][c]["tau"])).sum()) for c in rem)
        npos = sum(int((test_y_by_cat[c] == 1).sum()) for c in rem)
        nneg = sum(int((test_y_by_cat[c] == 0).sum()) for c in rem)
        lopo_s2[f"excl_{excl}"] = {
            "overall_recall_diff": round((tp2 - tp1) / npos, 6),
            "pooled_fpr_diff": round((fp2 - fp1) / nneg, 6),
        }
    boot_res["S2_minus_S1_lopo"] = lopo_s2

    s2_d = boot_res["S2_minus_S1"]
    boot_res["s2_advancement_screen_passed"] = bool(
        s2_d["tiny_recall_diff"] >= 0.03
        and s2_d["overall_recall_diff"] >= -0.01
        and s2_d["pooled_fpr_diff"] <= 0.01
    )
    (DOCS_8M / "paired_bootstrap.json").write_text(json.dumps(boot_res, indent=2) + "\n", encoding="utf-8")
    return {"baseline": baseline_rec, "bootstrap": boot_res}


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8M aggregation study")
    parser.add_argument("--profile-only", action="store_true")
    parser.add_argument("--extract-all", action="store_true")
    parser.add_argument("--analyze-all", action="store_true")
    args = parser.parse_args()

    p1 = json.loads((ROOT / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    manifest_by_sid = {str(s["sample_id"]): s for s in p1["samples"]}
    inv = json.loads((DOCS_8J / "nominal_source_inventory.json").read_text(encoding="utf-8"))
    meta_8j = {r["category"]: r for r in json.loads((DOCS_8J / "rebuilt_bank_metadata.json").read_text(encoding="utf-8"))}

    if args.profile_only or args.extract_all:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cnn_s0 = CNNBackbone("resnet50", pretrained=True, out_indices=(1,)).to(device).eval()
        dino = MultiBlockDINOv2().to(device).eval()
        cats = ["screw"] if args.profile_only else CATS
        profs = []
        for cat in cats:
            res = extract_and_verify_category_maps(cat, dino, cnn_s0, inv[cat], manifest_by_sid, meta_8j, device)
            profs.append(res)
            print(f"[EXTRACT] {cat}: nom_diff={res['nominal_s1_max_diff']:.2e} hash_8j={res['matches_8j_test_map_sha256']} {res['elapsed_sec']}s RSS={res['rss_gib']}G", flush=True)
        DOCS_8M.mkdir(parents=True, exist_ok=True)
        (DOCS_8M / "resource_profile.json").write_text(json.dumps({"profiles": profs}, indent=2) + "\n", encoding="utf-8")

    if args.analyze_all:
        res = run_analyze_all()
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

