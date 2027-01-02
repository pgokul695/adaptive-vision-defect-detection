"""Phase 8V — Frozen S0_58 Transfer to the Nine Additional Eligible AD1 Products.

Enforces strict calibration-before-test chronology:
  1. --profile-bottle : normal-only profiling on bottle (fit + 59 calib normals)
  2. --calibrate-all  : sequential resumable bank/N2/calib extraction & rank-58 lock
  3. --predict-test   : opaque-ID test prediction (no labels/masks) + prediction seal
  4. --evaluate       : join opaque IDs, compute metrics, Wilson/bootstrap CIs, native loc
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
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
from model.stage2.aupro_bounded import compute_bounded_aupro
from model.stage2.phase6e_density_study import chunked_min_sq_dist
from model.stage2.phase8b2_bounded_metrics import compute_exact_bounded_pixel_ap_auroc
from model.stage2.phase8g_extract import MultiBlockDINOv2, _align_norm
from model.stage2.phase8m_run import size_tier, topk_mean_score
from model.stage2.phase8t_eval import rank_threshold_from_59
from model.stage2.phase8u_audit import wilson_ci95

ROOT = Path(__file__).resolve().parents[2]
AD1_DIR = ROOT / "mvtec_anomaly_detection"
MANIFEST_P1 = ROOT / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json"
DOCS_8T = ROOT / "docs/phase8t"
DOCS_8V = ROOT / "docs/phase8v"
RUNS_8V = ROOT / "runs/phase8v"

REMAINING_9 = ["bottle", "carpet", "hazelnut", "leather", "metal_nut", "pill", "tile", "transistor", "zipper"]
DEV_5 = ["screw", "cable", "grid", "capsule", "wood"]
SCALE_SPECS = [
    ("s0_cnn", (112, 112), 256, None),
    ("s1_b6", (56, 56), 384, 6),
    ("s2_b11", (28, 28), 384, 11),
    ("s3_b9", (14, 14), 384, 9),
]


def build_category_split(samples: list[dict[str, Any]], cat: str) -> dict[str, list[str]]:
    """Deterministic Phase 8J split preserving val_nominal and reserving 59 calib normals."""
    sub = [s for s in samples if s["category"] == cat and s["official_split"] == "train" and s["status"] == "normal"]
    src_ids = [str(s["source_image_id"]) for s in sub]
    assert len(set(src_ids)) == len(src_ids), f"{cat}: duplicate source_image_id"

    cal_orig = sorted([str(s["sample_id"]) for s in sub if s["experimental_split"] == "calib_nominal"])
    val_orig = sorted([str(s["sample_id"]) for s in sub if s["experimental_split"] == "val_nominal"])
    tr_orig = [str(s["sample_id"]) for s in sub if s["experimental_split"] == "train_nominal"]
    tr_sorted = sorted(tr_orig, key=lambda x: hashlib.sha256(x.encode("utf-8")).hexdigest())

    need = 59 - len(cal_orig)
    assert need > 0 and len(tr_sorted) - need >= 20, f"{cat}: insufficient train_nominal"
    exp_sids = cal_orig + tr_sorted[:need]
    fit_sids = tr_sorted[need:]

    assert len(exp_sids) == 59
    assert not (set(exp_sids) & set(fit_sids))
    assert not (set(exp_sids) & set(val_orig))
    assert not (set(fit_sids) & set(val_orig))
    for _, (hs, ws), _, _ in SCALE_SPECS:
        assert len(fit_sids) * hs * ws >= 16384, f"{cat}: insufficient unique patches at {hs}x{ws}"

    return {"exp_sids": exp_sids, "fit_sids": fit_sids, "val_sids": val_orig}


def _n2_apply(arr: np.ndarray, sorted_tr: np.ndarray, n2_scale: float) -> np.ndarray:
    flat = arr.ravel()
    n_tot = len(sorted_tr)
    idx_ge = np.searchsorted(sorted_tr, flat, side="left")
    ev = -np.log((1.0 + (n_tot - idx_ge)) / (n_tot + 1.0)) / n2_scale
    return ev.reshape(arr.shape).astype(np.float32)


def _score_images_with_banks(
    image_paths: list[Path],
    bank_data: dict[str, Any],
    dino: MultiBlockDINOv2,
    cnn_s0: CNNBackbone,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict 448x448 maps and S1 scalar scores from saved FP32 banks & N2 state."""
    tf448 = PairedTransform(profile="test", image_size=448)
    ns = len(image_paths)
    c0 = torch.empty((ns, 112 * 112, 256), dtype=torch.float16)
    bl = {b: torch.empty((ns, 384, 32, 32), dtype=torch.float16) for b in [6, 11, 9]}
    with torch.no_grad():
        for i, p in enumerate(image_paths):
            with Image.open(p) as im:
                img = tf448(im.convert("RGB"), None)[0].unsqueeze(0).to(device)
            c0[i] = cnn_s0(img)[0][0].permute(1, 2, 0).reshape(112 * 112, 256).half().cpu()
            blks = dino.forward_blocks(img)
            for b in [6, 11, 9]:
                bl[b][i] = blks[b][0].half().cpu()

    scores_448 = np.zeros((ns, 448, 448), dtype=np.float32)
    for sname, grid, dim, blk in SCALE_SPECS:
        hs, ws = grid
        p = hs * ws
        bank_gpu = torch.from_numpy(bank_data[f"{sname}_bank"]).to(device)
        norm_v = float(bank_data[f"{sname}_norm_v"])
        sorted_tr = bank_data[f"{sname}_sorted_tr"]
        n2_sc = float(bank_data[f"{sname}_n2_sc"])
        with torch.no_grad():
            for i in range(ns):
                q = c0[i].float().to(device) if blk is None else _align_norm(bl[blk][i : i + 1].float().to(device), grid)[0].permute(1, 2, 0).reshape(p, dim)
                d_n = (chunked_min_sq_dist(q, bank_gpu) / norm_v).view(hs, ws).cpu().numpy()
                d_n2 = _n2_apply(d_n, sorted_tr, n2_sc)
                scores_448[i] += 0.25 * cv2.resize(d_n2, (448, 448), interpolation=cv2.INTER_LINEAR)
        del bank_gpu
        torch.cuda.empty_cache()

    s1_sc = np.array([topk_mean_score(scores_448[i], 2008) for i in range(ns)], dtype=np.float64)
    return scores_448, s1_sc


def _fit_and_save_category_banks(
    cat: str,
    split: dict[str, list[str]],
    by_sid: dict[str, dict[str, Any]],
    dino: MultiBlockDINOv2,
    cnn_s0: CNNBackbone,
    device: torch.device,
) -> dict[str, Any]:
    """Fit FP32 banks & LOSO N2 on fit_sids, score exp_sids, and verify replay parity."""
    cat_dir = RUNS_8V / "banks" / cat
    cat_dir.mkdir(parents=True, exist_ok=True)
    bank_path = cat_dir / "g3_banks_n2_cal.npz"

    t0 = time.perf_counter()
    tf448 = PairedTransform(profile="test", image_size=448)
    fit_sids = split["fit_sids"]
    exp_sids = split["exp_sids"]
    n_fit = len(fit_sids)

    tr_c0 = torch.empty((n_fit, 112 * 112, 256), dtype=torch.float16)
    tr_b = {b: torch.empty((n_fit, 384, 32, 32), dtype=torch.float16) for b in [6, 11, 9]}
    with torch.no_grad():
        for i, sid in enumerate(fit_sids):
            with Image.open(AD1_DIR / by_sid[sid]["image_path"]) as im:
                img = tf448(im.convert("RGB"), None)[0].unsqueeze(0).to(device)
            tr_c0[i] = cnn_s0(img)[0][0].permute(1, 2, 0).reshape(112 * 112, 256).half().cpu()
            blks = dino.forward_blocks(img)
            for b in [6, 11, 9]:
                tr_b[b][i] = blks[b][0].half().cpu()

    rng = np.random.Generator(np.random.PCG64(42))
    save_dict: dict[str, Any] = {"fit_sids": np.array(fit_sids), "exp_sids": np.array(exp_sids)}

    for sname, grid, dim, blk in SCALE_SPECS:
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
                f = tr_c0[i].float().to(device) if blk is None else _align_norm(tr_b[blk][i : i + 1].float().to(device), grid)[0].permute(1, 2, 0).reshape(p, dim)
                bank_cpu[mk] = f[torch.from_numpy(patch_idx[mk]).to(device)].cpu()
        bank_gpu = bank_cpu.to(device)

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

        save_dict[f"{sname}_bank"] = bank_cpu.numpy().astype(np.float32)
        save_dict[f"{sname}_norm_v"] = np.array(norm_v, dtype=np.float64)
        save_dict[f"{sname}_sorted_tr"] = sorted_tr
        save_dict[f"{sname}_n2_sc"] = np.array(n2_sc, dtype=np.float64)
        del bank_gpu, bank_cpu
        torch.cuda.empty_cache()

    del tr_c0, tr_b
    torch.cuda.empty_cache()
    gc.collect()

    # Score exp_sids through the exact prediction path and save
    exp_paths = [AD1_DIR / by_sid[sid]["image_path"] for sid in exp_sids]
    exp_448, exp_sc = _score_images_with_banks(exp_paths, save_dict, dino, cnn_s0, device)
    save_dict["exp_scores_448"] = exp_448
    save_dict["exp_sc"] = exp_sc
    np.savez(bank_path, **save_dict)

    # Verify replay parity from disk
    with np.load(bank_path, allow_pickle=False) as z:
        loaded = {k: z[k] for k in z.files}
    _, exp_sc_replay = _score_images_with_banks(exp_paths, loaded, dino, cnn_s0, device)
    replay_diff = float(np.max(np.abs(exp_sc - exp_sc_replay)))
    assert replay_diff < 1e-6, f"{cat}: replay diff {replay_diff}"

    dt = time.perf_counter() - t0
    vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    rss_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2)
    return {
        "category": cat, "elapsed_s": round(dt, 2),
        "n_fit": n_fit, "n_cal": len(exp_sids),
        "replay_max_abs_diff": replay_diff,
        "peak_vram_mb": round(vram_mb, 2), "peak_rss_gib": round(rss_gib, 3),
        "bank_sha256": hashlib.sha256(bank_path.read_bytes()).hexdigest(),
    }


def cmd_profile_bottle(root: Path) -> None:
    DOCS_8V.mkdir(parents=True, exist_ok=True)
    p1 = json.loads(MANIFEST_P1.read_text(encoding="utf-8"))
    by_sid = {str(s["sample_id"]): s for s in p1["samples"]}
    split = build_category_split(p1["samples"], "bottle")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dino = MultiBlockDINOv2().to(device)
    cnn_s0 = CNNBackbone("resnet50", pretrained=True, out_indices=(1,)).to(device)
    cnn_s0.eval()

    res = _fit_and_save_category_banks("bottle", split, by_sid, dino, cnn_s0, device)
    proj_9cat_gpu_min = round(res["elapsed_s"] * 9.0 / 60.0, 2)
    res["projected_9cat_gpu_min"] = proj_9cat_gpu_min
    res["free_disk_gib"] = round(shutil.disk_usage(root).free / (1024 ** 3), 2)
    (DOCS_8V / "profiling_bottle.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    assert proj_9cat_gpu_min <= 90.0, f"Projected GPU time {proj_9cat_gpu_min}m > 90m"
    assert res["peak_rss_gib"] < 8.0 and res["free_disk_gib"] >= 15.0


def cmd_calibrate_all(root: Path) -> None:
    DOCS_8V.mkdir(parents=True, exist_ok=True)
    p1 = json.loads(MANIFEST_P1.read_text(encoding="utf-8"))
    by_sid = {str(s["sample_id"]): s for s in p1["samples"]}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dino = MultiBlockDINOv2().to(device)
    cnn_s0 = CNNBackbone("resnet50", pretrained=True, out_indices=(1,)).to(device)
    cnn_s0.eval()

    cal_logs = []
    thresholds = {}
    splits_saved = {}
    for cat in REMAINING_9:
        split = build_category_split(p1["samples"], cat)
        splits_saved[cat] = split
        bank_path = RUNS_8V / "banks" / cat / "g3_banks_n2_cal.npz"
        if bank_path.exists():
            with np.load(bank_path, allow_pickle=False) as z:
                exp_sc = z["exp_sc"]
                assert [str(x) for x in z["exp_sids"]] == split["exp_sids"]
            cal_logs.append({"category": cat, "resumed": True, "bank_sha256": hashlib.sha256(bank_path.read_bytes()).hexdigest()})
        else:
            log = _fit_and_save_category_banks(cat, split, by_sid, dino, cnn_s0, device)
            cal_logs.append(log)
            with np.load(bank_path, allow_pickle=False) as z:
                exp_sc = z["exp_sc"]
        thresholds[cat] = rank_threshold_from_59(exp_sc, 58)

    (DOCS_8V / "calibration_splits.json").write_text(json.dumps(splits_saved, indent=2) + "\n", encoding="utf-8")
    cal_path = DOCS_8V / "calibration_thresholds.json"
    cal_path.write_text(json.dumps({"rule": "C1_rank_58_of_59_strict_gt", "thresholds": thresholds, "bank_logs": cal_logs}, indent=2) + "\n", encoding="utf-8")
    cal_hash = hashlib.sha256(cal_path.read_bytes()).hexdigest()
    (DOCS_8V / "calibration_thresholds_lock.json").write_text(json.dumps({"file": "docs/phase8v/calibration_thresholds.json", "sha256": cal_hash}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"calibration_sha256": cal_hash, "n_cats": len(thresholds)}, indent=2))


def cmd_predict_test(root: Path) -> None:
    cal_lock = json.loads((DOCS_8V / "calibration_thresholds_lock.json").read_text(encoding="utf-8"))
    cal_path = ROOT / cal_lock["file"]
    assert hashlib.sha256(cal_path.read_bytes()).hexdigest() == cal_lock["sha256"]
    th = json.loads(cal_path.read_text(encoding="utf-8"))["thresholds"]

    p1 = json.loads(MANIFEST_P1.read_text(encoding="utf-8"))
    pred_dir = RUNS_8V / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dino = MultiBlockDINOv2().to(device)
    cnn_s0 = CNNBackbone("resnet50", pretrained=True, out_indices=(1,)).to(device)
    cnn_s0.eval()

    opaque_map: dict[str, list[dict[str, str]]] = {}
    seal: dict[str, Any] = {"categories": {}, "total_predicted": 0}

    for cat in REMAINING_9:
        # Opaque IDs only: predictor sees ONLY image_path, no labels or masks
        te_samples = sorted([s for s in p1["samples"] if s["category"] == cat and s["official_split"] == "test"], key=lambda s: str(s["sample_id"]))
        opaque_ids = [f"{cat}_{i:04d}" for i in range(len(te_samples))]
        img_paths = [AD1_DIR / str(s["image_path"]) for s in te_samples]
        opaque_map[cat] = [{"opaque_id": oid, "sample_id": str(s["sample_id"])} for oid, s in zip(opaque_ids, te_samples)]

        with np.load(RUNS_8V / "banks" / cat / "g3_banks_n2_cal.npz", allow_pickle=False) as z:
            bank_data = {k: z[k] for k in z.files}
        maps_448, sc = _score_images_with_banks(img_paths, bank_data, dino, cnn_s0, device)
        preds = (sc > float(th[cat]["tau"])).astype(np.int32)

        out_p = pred_dir / f"{cat}_test_preds.npz"
        np.savez(out_p, opaque_id=np.array(opaque_ids), scores=sc, preds=preds, maps_448=maps_448)
        seal["categories"][cat] = {"n_test": len(te_samples), "sha256": hashlib.sha256(out_p.read_bytes()).hexdigest()}
        seal["total_predicted"] += len(te_samples)

    assert seal["total_predicted"] == 1084
    (DOCS_8V / "opaque_id_map.json").write_text(json.dumps(opaque_map, indent=2) + "\n", encoding="utf-8")
    (DOCS_8V / "prediction_seal.json").write_text(json.dumps(seal, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"total_predicted": seal["total_predicted"]}, indent=2))


def cmd_evaluate(root: Path) -> None:
    t0 = time.perf_counter()
    seal = json.loads((DOCS_8V / "prediction_seal.json").read_text(encoding="utf-8"))
    opaque_map = json.loads((DOCS_8V / "opaque_id_map.json").read_text(encoding="utf-8"))
    p1 = json.loads(MANIFEST_P1.read_text(encoding="utf-8"))
    by_sid = {str(s["sample_id"]): s for s in p1["samples"]}

    scratch = RUNS_8V / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)

    per_prod_rem9 = []
    recs_rem9: list[dict[str, Any]] = []
    for cat in REMAINING_9:
        out_p = RUNS_8V / "predictions" / f"{cat}_test_preds.npz"
        assert hashlib.sha256(out_p.read_bytes()).hexdigest() == seal["categories"][cat]["sha256"]
        with np.load(out_p, allow_pickle=False) as z:
            oids = [str(x) for x in z["opaque_id"]]
            sc = z["scores"].astype(np.float64)
            preds = z["preds"].astype(np.int32)
            maps_448 = z["maps_448"]

        oid_to_sid = {r["opaque_id"]: r["sample_id"] for r in opaque_map[cat]}
        ys = []
        pair_list = []
        cat_img_aps = []
        for i, oid in enumerate(oids):
            sid = oid_to_sid[oid]
            s = by_sid[sid]
            y = 0 if s["status"] == "normal" else 1
            ys.append(y)
            is_tiny = False
            if y == 1:
                raw_m = cv2.imread(str(AD1_DIR / s["mask_path"]), cv2.IMREAD_UNCHANGED)
                gt = (raw_m > 0).astype(np.uint8) if raw_m.ndim == 2 else (raw_m.max(axis=2) > 0).astype(np.uint8)
                h, w = gt.shape
                is_tiny = size_tier(float(gt.mean())) == "tiny"
                nat = cv2.resize(maps_448[i], (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
                cat_img_aps.append(float(average_precision_score(gt.ravel(), nat.ravel())))
            else:
                with Image.open(AD1_DIR / s["image_path"]) as im:
                    w, h = im.size
                gt = np.zeros((h, w), dtype=np.uint8)
                nat = cv2.resize(maps_448[i], (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            pair_list.append((nat, gt))
            recs_rem9.append({"category": cat, "y": y, "is_tiny": is_tiny, "score": float(sc[i]), "pred": int(preds[i])})

        y_arr = np.array(ys, dtype=np.int32)
        tp = int(((y_arr == 1) & (preds == 1)).sum()); fn = int(((y_arr == 1) & (preds == 0)).sum())
        fp = int(((y_arr == 0) & (preds == 1)).sum()); tn = int(((y_arr == 0) & (preds == 0)).sum())
        px_ap, _ = compute_exact_bounded_pixel_ap_auroc(pair_list, scratch_root=scratch)
        aupro_05 = float(compute_bounded_aupro(pair_list, max_fpr=0.05, temp_root=scratch)["aupro"])
        per_prod_rem9.append({
            "category": cat, "tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "recall": round(tp / (tp + fn), 6), "fpr": round(fp / (fp + tn), 6),
            "auroc": round(float(roc_auc_score(y_arr, sc)), 6),
            "pauroc_0_05": round(float(roc_auc_score(y_arr, sc, max_fpr=0.05)), 6),
            "native_pixel_ap": round(float(px_ap), 6),
            "def_img_ap": round(float(np.mean(cat_img_aps)), 6),
            "aupro_05": round(aupro_05, 6),
            "meets_90_5": bool((tp / (tp + fn)) >= 0.90 and (fp / (fp + tn)) <= 0.05),
        })
        gc.collect()

    # Load preserved dev_5 S0_58 from Phase 8T
    dev5_rows = [r for r in csv.DictReader((DOCS_8T / "per_product_comparison.csv").read_text(encoding="utf-8").splitlines()) if r["arm"] == "S0_58"]
    t8_arm = [r for r in csv.DictReader((DOCS_8T / "arm_comparison.csv").read_text(encoding="utf-8").splitlines()) if r["arm"] == "S0_58"][0]

    def _agg_pop(name: str, prod_rows: list[dict[str, Any]], tp_tot: int, fn_tot: int, fp_tot: int, tn_tot: int, min_tp: int, max_fp: int, tiny_tp: int | None = None, tiny_n: int | None = None, nontiny_tp: int | None = None, nontiny_n: int | None = None) -> dict[str, Any]:
        return {
            "population": name,
            "n_categories": len(prod_rows),
            "tp": tp_tot, "fn": fn_tot, "fp": fp_tot, "tn": tn_tot,
            "pooled_recall": round(tp_tot / (tp_tot + fn_tot), 6),
            "pooled_recall_wilson95": wilson_ci95(tp_tot, tp_tot + fn_tot),
            "pooled_fpr": round(fp_tot / (fp_tot + tn_tot), 6),
            "pooled_fpr_wilson95": wilson_ci95(fp_tot, fp_tot + tn_tot),
            "macro_recall": round(float(np.mean([float(r["recall"]) for r in prod_rows])), 6),
            "macro_fpr": round(float(np.mean([float(r["fpr"]) for r in prod_rows])), 6),
            "macro_auroc": round(float(np.mean([float(r["auroc"]) for r in prod_rows])), 6),
            "macro_pauroc_0_05": round(float(np.mean([float(r["pauroc_0_05"]) for r in prod_rows])), 6),
            "products_meeting_90_5": sum(1 for r in prod_rows if (float(r["recall"]) >= 0.90 and float(r["fpr"]) <= 0.05)),
            "tiny_tp": tiny_tp, "tiny_n": tiny_n, "nontiny_tp": nontiny_tp, "nontiny_n": nontiny_n,
            "meets_target": bool(tp_tot >= min_tp and fp_tot <= max_fp),
            "target_rule": f"TP >= {min_tp} and FP <= {max_fp}",
        }

    tp9 = sum(r["tp"] for r in per_prod_rem9); fn9 = sum(r["fn"] for r in per_prod_rem9)
    fp9 = sum(r["fp"] for r in per_prod_rem9); tn9 = sum(r["tn"] for r in per_prod_rem9)
    assert (tp9 + fn9, fp9 + tn9) == (791, 293)
    tiny9_tp = sum(1 for r in recs_rem9 if r["y"] == 1 and r["is_tiny"] and r["pred"] == 1)
    tiny9_n = sum(1 for r in recs_rem9 if r["y"] == 1 and r["is_tiny"])
    nt9_tp = sum(1 for r in recs_rem9 if r["y"] == 1 and not r["is_tiny"] and r["pred"] == 1)
    nt9_n = sum(1 for r in recs_rem9 if r["y"] == 1 and not r["is_tiny"])

    pop_rem9 = _agg_pop("remaining_9", per_prod_rem9, tp9, fn9, fp9, tn9, 712, 14, tiny9_tp, tiny9_n, nt9_tp, nt9_n)
    pop_dev5 = _agg_pop("dev_5", dev5_rows, int(t8_arm["tp"]), int(t8_arm["fn"]), int(t8_arm["fp"]), int(t8_arm["tn"]), 394, 8, int(t8_arm["tiny_tp_188"]), 188, int(t8_arm["nontiny_tp_249"]), 249)
    all14_rows = dev5_rows + per_prod_rem9
    pop_14 = _agg_pop("eligible_14", all14_rows, tp9 + int(t8_arm["tp"]), fn9 + int(t8_arm["fn"]), fp9 + int(t8_arm["fp"]), tn9 + int(t8_arm["tn"]), 1106, 22, tiny9_tp + int(t8_arm["tiny_tp_188"]), tiny9_n + 188, nt9_tp + int(t8_arm["nontiny_tp_249"]), nt9_n + 249)

    # 2,000-rep product-by-class bootstrap for remaining_9
    rng = np.random.Generator(np.random.PCG64(42))
    by_cc = {(c, cls): [r for r in recs_rem9 if r["category"] == c and r["y"] == cls] for c in REMAINING_9 for cls in (0, 1)}
    b_mrec, b_prec, b_mfpr, b_pfpr, b_aur = [], [], [], [], []
    for _ in range(2000):
        rc, fc, ac = [], [], []
        tpb = np_tot = fpb = nn_tot = 0
        for c in REMAINING_9:
            pos = by_cc[(c, 1)]; neg = by_cc[(c, 0)]
            sp = [pos[j] for j in rng.integers(0, len(pos), size=len(pos))]
            sn = [neg[j] for j in rng.integers(0, len(neg), size=len(neg))]
            tb = sum(r["pred"] for r in sp); fb = sum(r["pred"] for r in sn)
            tpb += tb; np_tot += len(sp); fpb += fb; nn_tot += len(sn)
            rc.append(tb / len(sp)); fc.append(fb / len(sn))
            ac.append(float(roc_auc_score([1]*len(sp) + [0]*len(sn), [r["score"] for r in sp] + [r["score"] for r in sn])))
        b_mrec.append(float(np.mean(rc))); b_prec.append(tpb / np_tot)
        b_mfpr.append(float(np.mean(fc))); b_pfpr.append(fpb / nn_tot)
        b_aur.append(float(np.mean(ac)))

    boot_rem9 = {
        "pooled_recall_ci95": [round(float(x), 6) for x in np.percentile(b_prec, [2.5, 97.5])],
        "macro_recall_ci95": [round(float(x), 6) for x in np.percentile(b_mrec, [2.5, 97.5])],
        "pooled_fpr_ci95": [round(float(x), 6) for x in np.percentile(b_pfpr, [2.5, 97.5])],
        "macro_fpr_ci95": [round(float(x), 6) for x in np.percentile(b_mfpr, [2.5, 97.5])],
        "macro_auroc_ci95": [round(float(x), 6) for x in np.percentile(b_aur, [2.5, 97.5])],
    }

    with open(DOCS_8V / "per_product_remaining9.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_prod_rem9[0].keys())); w.writeheader(); w.writerows(per_prod_rem9)
    (DOCS_8V / "population_summary.json").write_text(json.dumps({"remaining_9": pop_rem9, "dev_5": pop_dev5, "eligible_14": pop_14, "bootstrap_remaining_9": boot_rem9}, indent=2) + "\n", encoding="utf-8")

    res_log = {
        "eval_duration_sec": round(time.perf_counter() - t0, 2),
        "peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / (1024 ** 3), 3),
        "free_disk_gib": round(shutil.disk_usage(root).free / (1024 ** 3), 2),
    }
    (DOCS_8V / "resource_log.json").write_text(json.dumps(res_log, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"remaining_9": pop_rem9, "dev_5": pop_dev5, "eligible_14": pop_14, "resource_log": res_log}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8V frozen S0_58 transfer")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--profile-bottle", action="store_true")
    parser.add_argument("--calibrate-all", action="store_true")
    parser.add_argument("--predict-test", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.profile_bottle:
        cmd_profile_bottle(root)
    elif args.calibrate_all:
        cmd_calibrate_all(root)
    elif args.predict_test:
        cmd_predict_test(root)
    elif args.evaluate:
        cmd_evaluate(root)
    else:
        raise SystemExit("Specify --profile-bottle, --calibrate-all, --predict-test, or --evaluate")


if __name__ == "__main__":
    main()

