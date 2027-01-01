"""Phase 8N — 2x2 Tiled 896x896 G3_J3 Inference & Evaluation on MVTec AD1.

Compares:
  A_448: Archived Phase 8J G3_J3 at 448x448 with S1 (k=2008)
  A_UPSAMPLED_896: Archived A maps bilinearly upsampled to 896x896 with S1_896 (k=8029)
  B_TILED_896: Frozen G3_J3 on 2x2 448x448 tiles (effective 896x896) with S1_896 (k=8029)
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
from torchvision import transforms

from model.backbones.cnn_backbone import CNNBackbone
from model.stage2.aupro_bounded import compute_bounded_aupro
from model.stage2.phase6e_density_study import chunked_min_sq_dist
from model.stage2.phase8g_extract import MultiBlockDINOv2, _align_norm
from model.stage2.phase8j_run import _n2_apply, split_conformal_c1, split_conformal_pval_preds
from model.stage2.phase8m_run import check_resources, size_tier, topk_mean_score
from tests.test_phase8n_tiled import seam_mask_896, split_image_2x2, stitch_2x2

ROOT = Path(__file__).resolve().parents[2]
AD1_DIR = ROOT / "mvtec_anomaly_detection"
PRED_8B = ROOT / "runs/phase8b/predictions"
DOCS_8J = ROOT / "docs/phase8j"
RUNS_8M = ROOT / "runs/phase8m"
DOCS_8N = ROOT / "docs/phase8n"
RUNS_8N = ROOT / "runs/phase8n"
CATS = ["screw", "cable", "grid", "capsule", "wood"]
K_448 = 2008
K_896 = 8029

_NORM_TF = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def _image_to_4_tiles(img_path: Path) -> torch.Tensor:
    """Resize RGB image to 896x896 bilinear and return (4, 3, 448, 448) normalized tensor."""
    with Image.open(img_path) as im:
        rgb = im.convert("RGB").resize((896, 896), Image.BILINEAR)
    arr = np.asarray(rgb, dtype=np.uint8)
    tiles = split_image_2x2(arr)
    return torch.stack([_NORM_TF(Image.fromarray(t)) for t in tiles], dim=0)


def _extract_tile_scales(
    tiles_t: torch.Tensor, cnn_s0: CNNBackbone, dino: MultiBlockDINOv2
) -> dict[str, torch.Tensor]:
    """Return (4, HW, D) float32 tensors on GPU for the 4 scales."""
    c0 = cnn_s0(tiles_t)[0]  # (4, 256, 112, 112)
    blks = dino.forward_blocks(tiles_t)
    return {
        "s0_cnn": c0.permute(0, 2, 3, 1).reshape(4, 112 * 112, 256),
        "s1_b6": _align_norm(blks[6], (56, 56)).permute(0, 2, 3, 1).reshape(4, 56 * 56, 384),
        "s2_b11": _align_norm(blks[11], (28, 28)).permute(0, 2, 3, 1).reshape(4, 28 * 28, 384),
        "s3_b9": _align_norm(blks[9], (14, 14)).permute(0, 2, 3, 1).reshape(4, 14 * 14, 384),
    }


def _predict_tiled_image_896(
    img_path: Path,
    banks_gpu: dict[str, torch.Tensor],
    n2_params: dict[str, tuple[float, np.ndarray, float]],
    cnn_s0: CNNBackbone,
    dino: MultiBlockDINOv2,
    device: torch.device,
) -> np.ndarray:
    scale_specs = [
        ("s0_cnn", (112, 112)),
        ("s1_b6", (56, 56)),
        ("s2_b11", (28, 28)),
        ("s3_b9", (14, 14)),
    ]
    tiles_t = _image_to_4_tiles(img_path).to(device)
    feats = _extract_tile_scales(tiles_t, cnn_s0, dino)
    tile_maps = [np.zeros((448, 448), dtype=np.float32) for _ in range(4)]
    for sname, (hs, ws) in scale_specs:
        norm_v, sorted_tr, n2_sc = n2_params[sname]
        for t_i in range(4):
            d_n = (chunked_min_sq_dist(feats[sname][t_i], banks_gpu[sname]) / norm_v).view(hs, ws).cpu().numpy()
            d_n2 = _n2_apply(d_n, sorted_tr, n2_sc)
            tile_maps[t_i] += 0.25 * cv2.resize(d_n2, (448, 448), interpolation=cv2.INTER_LINEAR)
    return stitch_2x2(tile_maps)


def fit_and_predict_category(
    cat: str,
    dino: MultiBlockDINOv2,
    cnn_s0: CNNBackbone,
    inv_cat: dict[str, Any],
    manifest_by_sid: dict[str, Any],
    device: torch.device,
    nominal_only: bool = False,
) -> dict[str, Any]:
    bank_dir = RUNS_8N / "banks" / cat
    maps_dir = RUNS_8N / "maps" / cat
    done_path = maps_dir / "done.json"
    if not nominal_only and done_path.exists():
        return json.loads(done_path.read_text(encoding="utf-8"))

    check_resources()
    t0 = time.perf_counter()
    fit_sids = inv_cat["rebuilt_fit_ids"]
    exp_sids = inv_cat["expanded_calib_ids"]
    assert len(set(fit_sids) & set(exp_sids)) == 0
    n_fit = len(fit_sids)

    scale_specs = [
        ("s0_cnn", (112, 112), 256),
        ("s1_b6", (56, 56), 384),
        ("s2_b11", (28, 28), 384),
        ("s3_b9", (14, 14), 384),
    ]

    rng = np.random.Generator(np.random.PCG64(42))
    bank_plan: dict[str, dict[str, Any]] = {}
    banks_gpu: dict[str, torch.Tensor] = {}
    by_img_needed: dict[int, list[tuple[str, int, np.ndarray, np.ndarray]]] = {i: [] for i in range(n_fit)}

    for sname, (hs, ws), dim in scale_specs:
        p = hs * ws
        n_tiles = 4 * n_fit
        total_p = n_tiles * p
        sel = np.sort(rng.choice(total_p, size=min(16384, total_p), replace=False))
        tile_global_idx = sel // p
        patch_idx = sel % p
        img_idx = tile_global_idx // 4
        tile_local_idx = tile_global_idx % 4
        bank_src_sids = np.array([fit_sids[idx] for idx in img_idx])
        bank_plan[sname] = {
            "hw": (hs, ws),
            "dim": dim,
            "src_sids": bank_src_sids,
            "img_idx": img_idx,
        }
        banks_gpu[sname] = torch.empty((len(sel), dim), dtype=torch.float32, device=device)
        for i in range(n_fit):
            for t_i in range(4):
                locs = np.flatnonzero((img_idx == i) & (tile_local_idx == t_i))
                if len(locs) > 0:
                    by_img_needed[i].append((sname, t_i, locs, patch_idx[locs]))

    # Pass 1: stream rebuilt_fit images (4 tiles/image) to populate 16,384-patch FP32 banks
    with torch.no_grad():
        for i, sid in enumerate(fit_sids):
            tiles_t = _image_to_4_tiles(AD1_DIR / manifest_by_sid[sid]["image_path"]).to(device)
            feats = _extract_tile_scales(tiles_t, cnn_s0, dino)
            for sname, t_i, locs, p_idx in by_img_needed[i]:
                banks_gpu[sname][torch.from_numpy(locs).to(device)] = feats[sname][t_i][torch.from_numpy(p_idx).to(device)]

    bank_dir.mkdir(parents=True, exist_ok=True)
    bank_save: dict[str, Any] = {}
    for sname, _, _ in scale_specs:
        bank_save[f"{sname}_bank"] = banks_gpu[sname].detach().cpu().numpy().astype(np.float32)
        bank_save[f"{sname}_src_img_idx"] = bank_plan[sname]["img_idx"].astype(np.int32)
    np.savez_compressed(bank_dir / "banks_fp32.npz", **bank_save)

    # Pass 2: Leave-one-source-out N2 fitting (exclude ALL 4 tiles of source sid)
    n2_save: dict[str, Any] = {}
    n2_params: dict[str, tuple[float, np.ndarray, float]] = {}
    raw_tr_by_scale = {sname: np.empty((4 * n_fit, hw[0] * hw[1]), dtype=np.float32) for sname, hw, _ in scale_specs}

    with torch.no_grad():
        for i, sid in enumerate(fit_sids):
            tiles_t = _image_to_4_tiles(AD1_DIR / manifest_by_sid[sid]["image_path"]).to(device)
            feats = _extract_tile_scales(tiles_t, cnn_s0, dino)
            for sname, _, _ in scale_specs:
                valid = torch.from_numpy(bank_plan[sname]["src_sids"] != sid).to(device)
                valid_bank = banks_gpu[sname][valid]
                for t_i in range(4):
                    raw_tr_by_scale[sname][4 * i + t_i] = chunked_min_sq_dist(feats[sname][t_i], valid_bank).cpu().numpy()

    for sname, _, _ in scale_specs:
        raw_tr = raw_tr_by_scale[sname]
        norm_v = float(raw_tr.mean()) + 1e-6
        tr_norm = raw_tr / norm_v
        sorted_tr = np.sort(tr_norm.ravel()).astype(np.float32)
        n_tot = len(sorted_tr)
        e_tr = -np.log((1.0 + (n_tot - np.searchsorted(sorted_tr, tr_norm.ravel(), side="left"))) / (n_tot + 1.0))
        n2_sc = max(float(e_tr.mean()), 1e-6)
        n2_params[sname] = (norm_v, sorted_tr, n2_sc)
        n2_save[f"{sname}_norm_v"] = np.array([norm_v], dtype=np.float64)
        n2_save[f"{sname}_sorted_tr"] = sorted_tr
        n2_save[f"{sname}_n2_sc"] = np.array([n2_sc], dtype=np.float64)
    np.savez_compressed(bank_dir / "n2_params.npz", **n2_save)
    del raw_tr_by_scale

    # Pass 3: Score 59 calib_nominal directly, then reload FP32 banks from disk & verify replay parity
    cal_maps = np.empty((len(exp_sids), 896, 896), dtype=np.float32)
    with torch.no_grad():
        for i, sid in enumerate(exp_sids):
            cal_maps[i] = _predict_tiled_image_896(
                AD1_DIR / manifest_by_sid[sid]["image_path"], banks_gpu, n2_params, cnn_s0, dino, device
            )
    cal_sc_direct = np.array([topk_mean_score(cal_maps[i], K_896) for i in range(len(exp_sids))], dtype=np.float64)

    # Reload FP32 banks & N2 from disk to verify exact prediction-path replay
    del banks_gpu
    torch.cuda.empty_cache()
    zb = np.load(bank_dir / "banks_fp32.npz", allow_pickle=False)
    zn = np.load(bank_dir / "n2_params.npz", allow_pickle=False)
    reloaded_banks = {s: torch.from_numpy(zb[f"{s}_bank"]).to(device) for s, _, _ in scale_specs}
    reloaded_n2 = {
        s: (float(zn[f"{s}_norm_v"][0]), zn[f"{s}_sorted_tr"], float(zn[f"{s}_n2_sc"][0]))
        for s, _, _ in scale_specs
    }
    zb.close()
    zn.close()

    cal_sc_replay = np.empty(len(exp_sids), dtype=np.float64)
    with torch.no_grad():
        for i, sid in enumerate(exp_sids):
            m = _predict_tiled_image_896(
                AD1_DIR / manifest_by_sid[sid]["image_path"], reloaded_banks, reloaded_n2, cnn_s0, dino, device
            )
            cal_sc_replay[i] = topk_mean_score(m, K_896)

    replay_diff = float(np.max(np.abs(cal_sc_direct - cal_sc_replay)))
    tau_b, k_ord = split_conformal_c1(cal_sc_direct, alpha=0.05)
    dec_dir = (cal_sc_direct > tau_b).astype(np.int32)
    dec_rep = (cal_sc_replay > tau_b).astype(np.int32)
    if replay_diff > 1e-6 or not np.array_equal(dec_dir, dec_rep) or k_ord != 57:
        raise RuntimeError(f"FP32 bank replay parity failed on {cat}: diff={replay_diff}")

    if nominal_only:
        res = check_resources()
        vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
        del reloaded_banks
        gc.collect()
        torch.cuda.empty_cache()
        return {
            "category": cat,
            "mode": "nominal_only_profile",
            "n_fit": n_fit,
            "n_calib": len(exp_sids),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "peak_vram_mb": round(vram_mb, 2),
            "rss_gib": round(res["rss_bytes"] / (1024 ** 3), 3),
            "replay_max_diff": replay_diff,
            "tau_b": float(tau_b),
        }

    # Pass 4: Score test_final images using reloaded FP32 banks & N2
    with np.load(PRED_8B / f"{cat}_predictions.npz", allow_pickle=True) as zp:
        test_sids = [str(x) for x in zp["sample_id"].tolist()]
        test_y = zp["is_anomalous"].astype(np.int32)

    t_inf0 = time.perf_counter()
    test_maps = np.empty((len(test_sids), 896, 896), dtype=np.float32)
    with torch.no_grad():
        for i, sid in enumerate(test_sids):
            test_maps[i] = _predict_tiled_image_896(
                AD1_DIR / manifest_by_sid[sid]["image_path"], reloaded_banks, reloaded_n2, cnn_s0, dino, device
            )
    test_inf_sec = time.perf_counter() - t_inf0

    maps_dir.mkdir(parents=True, exist_ok=True)
    maps_path = maps_dir / "b_tiled_896_maps.npz"
    tmp_npz = maps_dir / ".b_tiled_896_maps.tmp.npz"
    np.savez_compressed(
        tmp_npz,
        cal_maps_896=cal_maps,
        cal_sids=np.array(exp_sids),
        test_maps_896=test_maps,
        test_sids=np.array(test_sids),
        test_y=test_y,
    )
    os.replace(tmp_npz, maps_path)

    del reloaded_banks, cal_maps, test_maps
    gc.collect()
    torch.cuda.empty_cache()

    res = check_resources()
    vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    summary = {
        "category": cat,
        "n_fit": n_fit,
        "n_calib": len(exp_sids),
        "n_test": len(test_sids),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "test_inference_sec": round(test_inf_sec, 2),
        "ms_per_test_image": round(1000.0 * test_inf_sec / len(test_sids), 2),
        "peak_vram_mb": round(vram_mb, 2),
        "rss_gib": round(res["rss_bytes"] / (1024 ** 3), 3),
        "replay_max_diff": replay_diff,
        "tau_b": float(tau_b),
        "maps_npz_bytes": maps_path.stat().st_size,
        "banks_fp32_bytes": (bank_dir / "banks_fp32.npz").stat().st_size,
    }
    done_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def run_evaluate() -> dict[str, Any]:
    DOCS_8N.mkdir(parents=True, exist_ok=True)
    scratch_root = RUNS_8N / "scratch"
    scratch_root.mkdir(parents=True, exist_ok=True)

    p1 = json.loads((ROOT / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    manifest_by_sid = {str(s["sample_id"]): s for s in p1["samples"]}

    arms = ["A_448", "A_UPSAMPLED_896", "B_TILED_896"]
    scores: dict[str, dict[str, np.ndarray]] = {a: {} for a in arms}
    thresholds: dict[str, dict[str, Any]] = {a: {} for a in arms}
    test_y_by_cat: dict[str, np.ndarray] = {}
    test_sids_by_cat: dict[str, list[str]] = {}
    test_groups_by_cat: dict[str, list[str]] = {}
    tier_by_cat: dict[str, list[str]] = {}
    def_aps: dict[str, dict[str, np.ndarray]] = {a: {} for a in ["A_448", "B_TILED_896"]}
    tiny_aps: dict[str, dict[str, np.ndarray]] = {a: {} for a in ["A_448", "B_TILED_896"]}
    aupros: dict[str, dict[str, float]] = {a: {} for a in ["A_448", "B_TILED_896"]}

    sm896 = seam_mask_896(8)
    seam_normal_scores_in, seam_normal_scores_out = [], []
    seam_fp_peaks_in, seam_fp_peaks_total = 0, 0
    seam_def_tp_b = seam_def_tot = int_def_tp_b = int_def_tot = 0
    seam_def_tp_a = int_def_tp_a = 0
    seam_def_aps_a, seam_def_aps_b, int_def_aps_a, int_def_aps_b = [], [], [], []
    failure_rows: list[dict[str, Any]] = []

    for cat in CATS:
        za = np.load(RUNS_8M / "maps" / cat / "g3_j3_maps.npz", allow_pickle=False)
        zb = np.load(RUNS_8N / "maps" / cat / "b_tiled_896_maps.npz", allow_pickle=False)
        sids = [str(s) for s in za["test_sids"]]
        assert sids == [str(s) for s in zb["test_sids"]]
        y = za["test_y"].astype(np.int32)
        test_y_by_cat[cat] = y
        test_sids_by_cat[cat] = sids
        test_groups_by_cat[cat] = [str(manifest_by_sid[s].get("source_group", s)) for s in sids]

        cal_a = za["exp_scores_448"]
        test_a = za["test_scores_448"]
        cal_b = zb["cal_maps_896"]
        test_b = zb["test_maps_896"]

        # Score A_448, A_UPSAMPLED_896, B_TILED_896
        cal_sc = {
            "A_448": np.array([topk_mean_score(cal_a[i], K_448) for i in range(len(cal_a))], dtype=np.float64),
            "A_UPSAMPLED_896": np.array(
                [topk_mean_score(cv2.resize(cal_a[i], (896, 896), interpolation=cv2.INTER_LINEAR), K_896) for i in range(len(cal_a))],
                dtype=np.float64,
            ),
            "B_TILED_896": np.array([topk_mean_score(cal_b[i], K_896) for i in range(len(cal_b))], dtype=np.float64),
        }
        tst_sc = {
            "A_448": np.array([topk_mean_score(test_a[i], K_448) for i in range(len(test_a))], dtype=np.float64),
            "A_UPSAMPLED_896": np.array(
                [topk_mean_score(cv2.resize(test_a[i], (896, 896), interpolation=cv2.INTER_LINEAR), K_896) for i in range(len(test_a))],
                dtype=np.float64,
            ),
            "B_TILED_896": np.array([topk_mean_score(test_b[i], K_896) for i in range(len(test_b))], dtype=np.float64),
        }
        for arm in arms:
            scores[arm][cat] = tst_sc[arm]
            tau, k_ord = split_conformal_c1(cal_sc[arm], alpha=0.05)
            p_dec = split_conformal_pval_preds(cal_sc[arm], cal_sc[arm], alpha=0.05)
            s_dec = (cal_sc[arm] > tau).astype(np.int32)
            assert np.array_equal(p_dec, s_dec) and k_ord == 57
            thresholds[arm][cat] = {"tau": float(tau), "k": int(k_ord), "n_calib": len(cal_sc[arm]), "calib_self_fp": int(s_dec.sum())}

        # Native GT masks, AP, AUPRO, and seam-band diagnostic
        tiers: list[str] = []
        aps_a, aps_b, tiny_a, tiny_b = [], [], [], []
        aupro_pairs_a, aupro_pairs_b = [], []

        for i, sid in enumerate(sids):
            rec = manifest_by_sid[sid]
            mb = test_b[i]
            ma = test_a[i]
            if y[i] == 1:
                raw_m = cv2.imread(str(AD1_DIR / rec["mask_path"]), cv2.IMREAD_UNCHANGED)
                gt = (raw_m > 0).astype(np.uint8) if raw_m.ndim == 2 else (raw_m.max(axis=2) > 0).astype(np.uint8)
                h, w = gt.shape
                tr = size_tier(float(gt.mean()))
                tiers.append(tr)
                nat_a = cv2.resize(ma, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
                nat_b = cv2.resize(mb, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
                ap_a = float(average_precision_score(gt.ravel(), nat_a.ravel()))
                ap_b = float(average_precision_score(gt.ravel(), nat_b.ravel()))
                aps_a.append(ap_a); aps_b.append(ap_b)
                if tr == "tiny":
                    tiny_a.append(ap_a); tiny_b.append(ap_b)
                aupro_pairs_a.append((nat_a, gt))
                aupro_pairs_b.append((nat_b, gt))

                # Seam intersection check on 896x896
                gt_896 = cv2.resize(gt, (896, 896), interpolation=cv2.INTER_NEAREST) > 0
                da = int(tst_sc["A_448"][i] > thresholds["A_448"][cat]["tau"])
                db = int(tst_sc["B_TILED_896"][i] > thresholds["B_TILED_896"][cat]["tau"])
                if (gt_896 & sm896).any():
                    seam_def_tot += 1; seam_def_tp_a += da; seam_def_tp_b += db
                    seam_def_aps_a.append(ap_a); seam_def_aps_b.append(ap_b)
                else:
                    int_def_tot += 1; int_def_tp_a += da; int_def_tp_b += db
                    int_def_aps_a.append(ap_a); int_def_aps_b.append(ap_b)
                if da != db:
                    failure_rows.append({
                        "category": cat, "sample_id": sid, "label": "defect", "size_tier": tr,
                        "transition": "B_recovered" if db > da else "B_newly_missed",
                        "ap_a": round(ap_a, 4), "ap_b": round(ap_b, 4),
                        "touches_seam": int((gt_896 & sm896).any()),
                    })
            else:
                tiers.append("normal")
                with Image.open(AD1_DIR / rec["image_path"]) as im:
                    w, h = im.size
                gt0 = np.zeros((h, w), dtype=np.uint8)
                aupro_pairs_a.append((cv2.resize(ma, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32), gt0))
                aupro_pairs_b.append((cv2.resize(mb, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32), gt0))
                seam_normal_scores_in.append(float(mb[sm896].mean()))
                seam_normal_scores_out.append(float(mb[~sm896].mean()))
                da = int(tst_sc["A_448"][i] > thresholds["A_448"][cat]["tau"])
                db = int(tst_sc["B_TILED_896"][i] > thresholds["B_TILED_896"][cat]["tau"])
                if db == 1:
                    py, px = divmod(int(np.argmax(mb)), 896)
                    seam_fp_peaks_total += 1
                    if sm896[py, px]:
                        seam_fp_peaks_in += 1
                if da != db:
                    py, px = divmod(int(np.argmax(mb)), 896)
                    failure_rows.append({
                        "category": cat, "sample_id": sid, "label": "normal", "size_tier": "normal",
                        "transition": "B_removed_fp" if db < da else "B_new_fp",
                        "ap_a": None, "ap_b": None,
                        "touches_seam": int(sm896[py, px]),
                    })

        tier_by_cat[cat] = tiers
        def_aps["A_448"][cat] = np.array(aps_a)
        def_aps["B_TILED_896"][cat] = np.array(aps_b)
        tiny_aps["A_448"][cat] = np.array(tiny_a)
        tiny_aps["B_TILED_896"][cat] = np.array(tiny_b)
        aupros["A_448"][cat] = float(compute_bounded_aupro(aupro_pairs_a, max_fpr=0.05, temp_root=scratch_root)["aupro"])
        aupros["B_TILED_896"][cat] = float(compute_bounded_aupro(aupro_pairs_b, max_fpr=0.05, temp_root=scratch_root)["aupro"])
        za.close(); zb.close()

    (DOCS_8N / "calibration_threshold_lock.json").write_text(json.dumps(thresholds, indent=2) + "\n", encoding="utf-8")

    # Summary CSV
    comp_rows: list[dict[str, Any]] = []
    for arm in arms:
        tot_tp = tot_fp = tot_tn = tot_fn = tiny_tp = tiny_tot = 0
        cat_rec, cat_fpr, cat_aur, cat_paur = [], [], [], []
        for cat in CATS:
            y = test_y_by_cat[cat]
            sc = scores[arm][cat]
            pred = (sc > thresholds[arm][cat]["tau"]).astype(np.int32)
            tp = int(((y == 1) & (pred == 1)).sum()); fp = int(((y == 0) & (pred == 1)).sum())
            tn = int(((y == 0) & (pred == 0)).sum()); fn = int(((y == 1) & (pred == 0)).sum())
            tot_tp += tp; tot_fp += fp; tot_tn += tn; tot_fn += fn
            t_idx = [i for i, t in enumerate(tier_by_cat[cat]) if t == "tiny"]
            t_tp_c = int(pred[t_idx].sum()) if t_idx else 0
            tiny_tp += t_tp_c; tiny_tot += len(t_idx)
            rec = tp / (tp + fn); fpr = fp / (fp + tn)
            aur = float(roc_auc_score(y, sc)); paur = float(roc_auc_score(y, sc, max_fpr=0.05))
            cat_rec.append(rec); cat_fpr.append(fpr); cat_aur.append(aur); cat_paur.append(paur)
            comp_rows.append({
                "arm": arm, "scope": cat, "tp": tp, "fp": fp, "tn": tn, "fn": fn,
                "recall": round(rec, 6), "fpr": round(fpr, 6),
                "tiny_tp": t_tp_c, "tiny_tot": len(t_idx), "tiny_recall": round(t_tp_c / max(1, len(t_idx)), 6),
                "image_auroc": round(aur, 6), "partial_auroc_0_05": round(paur, 6),
                "def_img_ap": round(float(def_aps[arm][cat].mean()), 6) if arm in def_aps else None,
                "aupro_05": round(aupros[arm][cat], 6) if arm in aupros else None,
            })
        comp_rows.append({
            "arm": arm, "scope": "macro_5", "tp": tot_tp, "fp": tot_fp, "tn": tot_tn, "fn": tot_fn,
            "recall": round(float(np.mean(cat_rec)), 6), "fpr": round(float(np.mean(cat_fpr)), 6),
            "tiny_tp": tiny_tp, "tiny_tot": tiny_tot, "tiny_recall": round(tiny_tp / tiny_tot, 6),
            "image_auroc": round(float(np.mean(cat_aur)), 6), "partial_auroc_0_05": round(float(np.mean(cat_paur)), 6),
            "def_img_ap": round(float(np.mean([def_aps[arm][c].mean() for c in CATS])), 6) if arm in def_aps else None,
            "aupro_05": round(float(np.mean([aupros[arm][c] for c in CATS])), 6) if arm in aupros else None,
        })
        comp_rows.append({
            "arm": arm, "scope": "pooled", "tp": tot_tp, "fp": tot_fp, "tn": tot_tn, "fn": tot_fn,
            "recall": round(tot_tp / (tot_tp + tot_fn), 6), "fpr": round(tot_fp / (tot_fp + tot_tn), 6),
            "tiny_tp": tiny_tp, "tiny_tot": tiny_tot, "tiny_recall": round(tiny_tp / tiny_tot, 6),
            "image_auroc": round(float(roc_auc_score(np.concatenate([test_y_by_cat[c] for c in CATS]), np.concatenate([scores[arm][c] for c in CATS]))), 6),
            "partial_auroc_0_05": None, "def_img_ap": None, "aupro_05": None,
        })

    with open(DOCS_8N / "arm_comparison.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(comp_rows[0].keys()))
        w.writeheader(); w.writerows(comp_rows)

    with open(DOCS_8N / "failure_transitions.csv", "w", encoding="utf-8", newline="") as f:
        if failure_rows:
            w = csv.DictWriter(f, fieldnames=list(failure_rows[0].keys()))
            w.writeheader(); w.writerows(failure_rows)

    # 2,000-replicate paired product- & class-stratified source-grouped bootstrap (B vs A)
    rng = np.random.Generator(np.random.PCG64(42))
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

    d_rec, d_tiny, d_fpr, d_aur, d_ap = [], [], [], [], []
    for _ in range(2000):
        tp_b = tp_a = n_pos = fp_b = fp_a = n_neg = tiny_b = tiny_a = n_tiny = 0
        aur_d, ap_d = [], []
        for cat in CATS:
            idx0 = grouped_idx[(cat, 0)]; idx1 = grouped_idx[(cat, 1)]
            sel0 = np.concatenate([idx0[g] for g in rng.integers(0, len(idx0), size=len(idx0))])
            sel1 = np.concatenate([idx1[g] for g in rng.integers(0, len(idx1), size=len(idx1))])
            sel = np.concatenate([sel0, sel1])
            yb = test_y_by_cat[cat][sel]
            sca = scores["A_448"][cat][sel]; scb = scores["B_TILED_896"][cat][sel]
            da = (sca > thresholds["A_448"][cat]["tau"]).astype(np.int32)
            db = (scb > thresholds["B_TILED_896"][cat]["tau"]).astype(np.int32)
            pm = yb == 1; nm = yb == 0
            n_pos += int(pm.sum()); n_neg += int(nm.sum())
            tp_a += int(da[pm].sum()); tp_b += int(db[pm].sum())
            fp_a += int(da[nm].sum()); fp_b += int(db[nm].sum())
            tm = np.array([tier_by_cat[cat][k] == "tiny" for k in sel], dtype=bool)
            if tm.any():
                n_tiny += int(tm.sum()); tiny_a += int(da[tm].sum()); tiny_b += int(db[tm].sum())
            aur_d.append(float(roc_auc_score(yb, scb) - roc_auc_score(yb, sca)))
            # Map sel1 indices into def_aps
            pos_positions = np.flatnonzero(test_y_by_cat[cat] == 1)
            pos_map = {int(orig_i): j for j, orig_i in enumerate(pos_positions)}
            def_sel = np.array([pos_map[int(k)] for k in sel1], dtype=np.int32)
            ap_d.append(float(def_aps["B_TILED_896"][cat][def_sel].mean() - def_aps["A_448"][cat][def_sel].mean()))
        d_rec.append((tp_b - tp_a) / n_pos); d_tiny.append((tiny_b - tiny_a) / n_tiny)
        d_fpr.append((fp_b - fp_a) / n_neg); d_aur.append(float(np.mean(aur_d))); d_ap.append(float(np.mean(ap_d)))

    def _ci(arr):
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return [round(float(lo), 6), round(float(hi), 6)]

    a_p = [r for r in comp_rows if r["arm"] == "A_448" and r["scope"] == "pooled"][0]
    b_p = [r for r in comp_rows if r["arm"] == "B_TILED_896" and r["scope"] == "pooled"][0]
    a_m = [r for r in comp_rows if r["arm"] == "A_448" and r["scope"] == "macro_5"][0]
    b_m = [r for r in comp_rows if r["arm"] == "B_TILED_896" and r["scope"] == "macro_5"][0]

    # Leave-screw-out
    lso_cats = [c for c in CATS if c != "screw"]
    tp_a_lso = sum([r for r in comp_rows if r["arm"] == "A_448" and r["scope"] in lso_cats][i]["tp"] for i in range(4))
    tp_b_lso = sum([r for r in comp_rows if r["arm"] == "B_TILED_896" and r["scope"] in lso_cats][i]["tp"] for i in range(4))
    fp_a_lso = sum([r for r in comp_rows if r["arm"] == "A_448" and r["scope"] in lso_cats][i]["fp"] for i in range(4))
    fp_b_lso = sum([r for r in comp_rows if r["arm"] == "B_TILED_896" and r["scope"] in lso_cats][i]["fp"] for i in range(4))

    adv_passed = bool(
        (b_p["tiny_recall"] - a_p["tiny_recall"]) >= 0.03
        and (b_p["recall"] - a_p["recall"]) >= 0.0
        and b_p["fp"] <= a_p["fp"]
        and (b_m["def_img_ap"] - a_m["def_img_ap"]) >= -0.005
    )

    summary = {
        "b_minus_a": {
            "tiny_recall_diff": round(b_p["tiny_recall"] - a_p["tiny_recall"], 6),
            "tiny_recall_ci95": _ci(d_tiny),
            "overall_recall_diff": round(b_p["recall"] - a_p["recall"], 6),
            "overall_recall_ci95": _ci(d_rec),
            "pooled_fp_diff": int(b_p["fp"] - a_p["fp"]),
            "pooled_fpr_diff": round(b_p["fpr"] - a_p["fpr"], 6),
            "pooled_fpr_ci95": _ci(d_fpr),
            "macro_auroc_diff": round(b_m["image_auroc"] - a_m["image_auroc"], 6),
            "macro_auroc_ci95": _ci(d_aur),
            "macro_def_img_ap_diff": round(b_m["def_img_ap"] - a_m["def_img_ap"], 6),
            "macro_def_img_ap_ci95": _ci(d_ap),
        },
        "leave_screw_out": {"tp_a": tp_a_lso, "tp_b": tp_b_lso, "fp_a": fp_a_lso, "fp_b": fp_b_lso},
        "seam_diagnostic": {
            "normal_mean_in_seam": float(np.mean(seam_normal_scores_in)),
            "normal_mean_out_seam": float(np.mean(seam_normal_scores_out)),
            "b_fp_peaks_in_seam": seam_fp_peaks_in,
            "b_fp_peaks_total": seam_fp_peaks_total,
            "seam_defects_total": seam_def_tot,
            "seam_defects_tp_a": seam_def_tp_a,
            "seam_defects_tp_b": seam_def_tp_b,
            "seam_defects_mean_ap_a": float(np.mean(seam_def_aps_a)),
            "seam_defects_mean_ap_b": float(np.mean(seam_def_aps_b)),
            "interior_defects_total": int_def_tot,
            "interior_defects_tp_a": int_def_tp_a,
            "interior_defects_tp_b": int_def_tp_b,
            "interior_defects_mean_ap_a": float(np.mean(int_def_aps_a)),
            "interior_defects_mean_ap_b": float(np.mean(int_def_aps_b)),
        },
        "advancement_screen_passed": adv_passed,
        "operational_90_5_met_b": bool(b_p["tp"] >= 394 and b_p["fp"] <= 8),
    }
    (DOCS_8N / "evaluation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8N 2x2 Tiled G3_J3 Study")
    parser.add_argument("--profile-only", action="store_true")
    parser.add_argument("--run-all", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()

    p1 = json.loads((ROOT / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    manifest_by_sid = {str(s["sample_id"]): s for s in p1["samples"]}
    inv = json.loads((DOCS_8J / "nominal_source_inventory.json").read_text(encoding="utf-8"))

    if args.profile_only or args.run_all:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cnn_s0 = CNNBackbone("resnet50", pretrained=True, out_indices=(1,)).to(device).eval()
        dino = MultiBlockDINOv2().to(device).eval()
        cats = ["screw"] if args.profile_only else CATS
        profs = []
        for cat in cats:
            res = fit_and_predict_category(cat, dino, cnn_s0, inv[cat], manifest_by_sid, device, nominal_only=args.profile_only)
            profs.append(res)
            print(f"[PHASE8N] {cat}: {res}", flush=True)
        DOCS_8N.mkdir(parents=True, exist_ok=True)
        (DOCS_8N / "resource_profile.json").write_text(json.dumps({"profiles": profs}, indent=2) + "\n", encoding="utf-8")

    if args.evaluate:
        res = run_evaluate()
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

