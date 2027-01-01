"""Phase 8O — 9-Tile Overlapping 896x896 G3_J3 Inference & Seam Mitigation Study (AD1).

Compares archived A_448 (Phase 8M/8N) and B_TILED_896 (Phase 8N) against
C_OVERLAP_896 (9 tiles, 448x448, stride 224, origins [0, 224, 448], separable
raised-cosine overlap window, inverse-multiplicity debiased FP32 banks, LOSO N2).
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
from torchvision import transforms

from model.backbones.cnn_backbone import CNNBackbone
from model.stage2.aupro_bounded import compute_bounded_aupro
from model.stage2.phase6e_density_study import chunked_min_sq_dist
from model.stage2.phase8b2_bounded_metrics import compute_exact_bounded_pixel_ap_auroc
from model.stage2.phase8g_extract import MultiBlockDINOv2, _align_norm
from model.stage2.phase8j_run import _n2_apply, split_conformal_c1, split_conformal_pval_preds
from model.stage2.phase8m_run import check_resources, size_tier, topk_mean_score
from tests.test_phase8n_tiled import seam_mask_896
from tests.test_phase8o_overlap import stitch_9_overlap

ROOT = Path(__file__).resolve().parents[2]
AD1_DIR = ROOT / "mvtec_anomaly_detection"
PRED_8B = ROOT / "runs/phase8b/predictions"
DOCS_8J = ROOT / "docs/phase8j"
RUNS_8M = ROOT / "runs/phase8m"
RUNS_8N = ROOT / "runs/phase8n"
DOCS_8O = ROOT / "docs/phase8o"
RUNS_8O = ROOT / "runs/phase8o"
CATS = ["screw", "cable", "grid", "capsule", "wood"]
ORIGINS = [0, 224, 448]
K_448 = 2008
K_896 = 8029

_NORM_TF = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def _image_to_9_tiles(img_path: Path) -> torch.Tensor:
    with Image.open(img_path) as im:
        rgb = im.convert("RGB").resize((896, 896), Image.BILINEAR)
    arr = np.asarray(rgb, dtype=np.uint8)
    tiles = [
        _NORM_TF(Image.fromarray(arr[oy : oy + 448, ox : ox + 448]))
        for oy in ORIGINS
        for ox in ORIGINS
    ]
    return torch.stack(tiles, dim=0)  # (9, 3, 448, 448)


def _extract_9_tile_scales(
    tiles_t: torch.Tensor, cnn_s0: CNNBackbone, dino: MultiBlockDINOv2
) -> dict[str, torch.Tensor]:
    """Process 9 tiles in two micro-batches (5 + 4) to keep VRAM <= 1 GiB."""
    c0_parts, b6_parts, b11_parts, b9_parts = [], [], [], []
    for sl in [slice(0, 5), slice(5, 9)]:
        batch = tiles_t[sl]
        c0 = cnn_s0(batch)[0]
        blks = dino.forward_blocks(batch)
        c0_parts.append(c0.permute(0, 2, 3, 1).reshape(len(batch), 112 * 112, 256))
        b6_parts.append(_align_norm(blks[6], (56, 56)).permute(0, 2, 3, 1).reshape(len(batch), 56 * 56, 384))
        b11_parts.append(_align_norm(blks[11], (28, 28)).permute(0, 2, 3, 1).reshape(len(batch), 28 * 28, 384))
        b9_parts.append(_align_norm(blks[9], (14, 14)).permute(0, 2, 3, 1).reshape(len(batch), 14 * 14, 384))
    return {
        "s0_cnn": torch.cat(c0_parts, dim=0),
        "s1_b6": torch.cat(b6_parts, dim=0),
        "s2_b11": torch.cat(b11_parts, dim=0),
        "s3_b9": torch.cat(b9_parts, dim=0),
    }


def _inverse_multiplicity_probs(n_fit: int, hs: int, ws: int) -> np.ndarray:
    """Compute exact 1/coverage_2d sampling weights for 9 overlapping tiles."""
    step_y = 448.0 / hs
    step_x = 448.0 / ws
    tile_weights = np.empty((9, hs * ws), dtype=np.float64)
    t_idx = 0
    for oy in ORIGINS:
        ys = oy + (np.arange(hs) + 0.5) * step_y
        cy = np.where((ys >= 224.0) & (ys < 672.0), 2.0, 1.0)
        for ox in ORIGINS:
            xs = ox + (np.arange(ws) + 0.5) * step_x
            cx = np.where((xs >= 224.0) & (xs < 672.0), 2.0, 1.0)
            cov_2d = cy[:, None] * cx[None, :]
            tile_weights[t_idx] = (1.0 / cov_2d).ravel()
            t_idx += 1
    full = np.tile(tile_weights.ravel(), n_fit)
    return full / full.sum()


def _predict_overlap_image_896(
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
    tiles_t = _image_to_9_tiles(img_path).to(device)
    feats = _extract_9_tile_scales(tiles_t, cnn_s0, dino)
    tile_maps = [np.zeros((448, 448), dtype=np.float32) for _ in range(9)]
    for sname, (hs, ws) in scale_specs:
        norm_v, sorted_tr, n2_sc = n2_params[sname]
        for t_i in range(9):
            d_n = (chunked_min_sq_dist(feats[sname][t_i], banks_gpu[sname]) / norm_v).view(hs, ws).cpu().numpy()
            d_n2 = _n2_apply(d_n, sorted_tr, n2_sc)
            tile_maps[t_i] += 0.25 * cv2.resize(d_n2, (448, 448), interpolation=cv2.INTER_LINEAR)
    return stitch_9_overlap(tile_maps)


def fit_and_predict_category(
    cat: str,
    dino: MultiBlockDINOv2,
    cnn_s0: CNNBackbone,
    inv_cat: dict[str, Any],
    manifest_by_sid: dict[str, Any],
    device: torch.device,
    nominal_only: bool = False,
) -> dict[str, Any]:
    bank_dir = RUNS_8O / "banks" / cat
    maps_dir = RUNS_8O / "maps" / cat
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
        total_p = 9 * n_fit * p
        probs = _inverse_multiplicity_probs(n_fit, hs, ws)
        sel = np.sort(rng.choice(total_p, size=min(16384, total_p), replace=False, p=probs))
        tile_global_idx = sel // p
        patch_idx = sel % p
        img_idx = tile_global_idx // 9
        tile_local_idx = tile_global_idx % 9
        bank_src_sids = np.array([fit_sids[idx] for idx in img_idx])
        bank_plan[sname] = {"src_sids": bank_src_sids, "img_idx": img_idx}
        banks_gpu[sname] = torch.empty((len(sel), dim), dtype=torch.float32, device=device)
        for i in range(n_fit):
            for t_i in range(9):
                locs = np.flatnonzero((img_idx == i) & (tile_local_idx == t_i))
                if len(locs) > 0:
                    by_img_needed[i].append((sname, t_i, locs, patch_idx[locs]))

    with torch.no_grad():
        for i, sid in enumerate(fit_sids):
            tiles_t = _image_to_9_tiles(AD1_DIR / manifest_by_sid[sid]["image_path"]).to(device)
            feats = _extract_9_tile_scales(tiles_t, cnn_s0, dino)
            for sname, t_i, locs, p_idx in by_img_needed[i]:
                banks_gpu[sname][torch.from_numpy(locs).to(device)] = feats[sname][t_i][torch.from_numpy(p_idx).to(device)]

    bank_dir.mkdir(parents=True, exist_ok=True)
    bank_save: dict[str, Any] = {}
    for sname, _, _ in scale_specs:
        bank_save[f"{sname}_bank"] = banks_gpu[sname].detach().cpu().numpy().astype(np.float32)
        bank_save[f"{sname}_src_img_idx"] = bank_plan[sname]["img_idx"].astype(np.int32)
    np.savez_compressed(bank_dir / "banks_fp32.npz", **bank_save)

    # Leave-one-source-out N2 fitting (exclude ALL 9 tiles of source sid)
    n2_save: dict[str, Any] = {}
    n2_params: dict[str, tuple[float, np.ndarray, float]] = {}
    raw_tr_by_scale = {sname: np.empty((9 * n_fit, hw[0] * hw[1]), dtype=np.float32) for sname, hw, _ in scale_specs}

    with torch.no_grad():
        for i, sid in enumerate(fit_sids):
            tiles_t = _image_to_9_tiles(AD1_DIR / manifest_by_sid[sid]["image_path"]).to(device)
            feats = _extract_9_tile_scales(tiles_t, cnn_s0, dino)
            for sname, _, _ in scale_specs:
                valid = torch.from_numpy(bank_plan[sname]["src_sids"] != sid).to(device)
                valid_bank = banks_gpu[sname][valid]
                for t_i in range(9):
                    raw_tr_by_scale[sname][9 * i + t_i] = chunked_min_sq_dist(feats[sname][t_i], valid_bank).cpu().numpy()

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

    # Calibration & FP32 bank reload replay parity
    cal_maps = np.empty((len(exp_sids), 896, 896), dtype=np.float32)
    with torch.no_grad():
        for i, sid in enumerate(exp_sids):
            cal_maps[i] = _predict_overlap_image_896(
                AD1_DIR / manifest_by_sid[sid]["image_path"], banks_gpu, n2_params, cnn_s0, dino, device
            )
    cal_sc_direct = np.array([topk_mean_score(cal_maps[i], K_896) for i in range(len(exp_sids))], dtype=np.float64)

    del banks_gpu
    torch.cuda.empty_cache()
    zb = np.load(bank_dir / "banks_fp32.npz", allow_pickle=False)
    zn = np.load(bank_dir / "n2_params.npz", allow_pickle=False)
    reloaded_banks = {s: torch.from_numpy(zb[f"{s}_bank"]).to(device) for s, _, _ in scale_specs}
    reloaded_n2 = {
        s: (float(zn[f"{s}_norm_v"][0]), zn[f"{s}_sorted_tr"], float(zn[f"{s}_n2_sc"][0]))
        for s, _, _ in scale_specs
    }
    zb.close(); zn.close()

    cal_sc_replay = np.empty(len(exp_sids), dtype=np.float64)
    with torch.no_grad():
        for i, sid in enumerate(exp_sids):
            m = _predict_overlap_image_896(
                AD1_DIR / manifest_by_sid[sid]["image_path"], reloaded_banks, reloaded_n2, cnn_s0, dino, device
            )
            cal_sc_replay[i] = topk_mean_score(m, K_896)

    replay_diff = float(np.max(np.abs(cal_sc_direct - cal_sc_replay)))
    tau_c, k_ord = split_conformal_c1(cal_sc_direct, alpha=0.05)
    if replay_diff > 1e-6 or not np.array_equal((cal_sc_direct > tau_c), (cal_sc_replay > tau_c)) or k_ord != 57:
        raise RuntimeError(f"FP32 replay parity failed on {cat}: diff={replay_diff}")

    if nominal_only:
        res = check_resources()
        vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
        del reloaded_banks
        gc.collect()
        torch.cuda.empty_cache()
        return {
            "category": cat, "mode": "nominal_only_profile",
            "n_fit": n_fit, "n_calib": len(exp_sids),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "peak_vram_mb": round(vram_mb, 2),
            "rss_gib": round(res["rss_bytes"] / (1024 ** 3), 3),
            "replay_max_diff": replay_diff, "tau_c": float(tau_c),
        }

    with np.load(PRED_8B / f"{cat}_predictions.npz", allow_pickle=True) as zp:
        test_sids = [str(x) for x in zp["sample_id"].tolist()]
        test_y = zp["is_anomalous"].astype(np.int32)

    t_inf0 = time.perf_counter()
    test_maps = np.empty((len(test_sids), 896, 896), dtype=np.float32)
    with torch.no_grad():
        for i, sid in enumerate(test_sids):
            test_maps[i] = _predict_overlap_image_896(
                AD1_DIR / manifest_by_sid[sid]["image_path"], reloaded_banks, reloaded_n2, cnn_s0, dino, device
            )
    test_inf_sec = time.perf_counter() - t_inf0

    maps_dir.mkdir(parents=True, exist_ok=True)
    maps_path = maps_dir / "c_overlap_896_maps.npz"
    tmp_npz = maps_dir / ".c_overlap_896_maps.tmp.npz"
    np.savez_compressed(
        tmp_npz, cal_maps_896=cal_maps, cal_sids=np.array(exp_sids),
        test_maps_896=test_maps, test_sids=np.array(test_sids), test_y=test_y,
    )
    os.replace(tmp_npz, maps_path)

    del reloaded_banks, cal_maps, test_maps
    gc.collect(); torch.cuda.empty_cache()

    res = check_resources()
    vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    summary = {
        "category": cat, "n_fit": n_fit, "n_calib": len(exp_sids), "n_test": len(test_sids),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "test_inference_sec": round(test_inf_sec, 2),
        "ms_per_test_image": round(1000.0 * test_inf_sec / len(test_sids), 2),
        "peak_vram_mb": round(vram_mb, 2),
        "rss_gib": round(res["rss_bytes"] / (1024 ** 3), 3),
        "replay_max_diff": replay_diff, "tau_c": float(tau_c),
        "maps_npz_bytes": maps_path.stat().st_size,
        "banks_fp32_bytes": (bank_dir / "banks_fp32.npz").stat().st_size,
    }
    done_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _all_overlap_seam_mask_896(hw: int = 8) -> np.ndarray:
    m = np.zeros((896, 896), dtype=bool)
    for b in [224, 448, 672]:
        m[b - hw : b + hw, :] = True
        m[:, b - hw : b + hw] = True
    return m


def _save_visual_panel(out_path: Path, title: str, img_path: Path, ma: np.ndarray, mb: np.ndarray, mc: np.ndarray, gt: np.ndarray | None) -> None:
    with Image.open(img_path) as im:
        rgb = np.asarray(im.convert("RGB").resize((896, 896), Image.BILINEAR))
    vmax = max(float(ma.max()), float(mb.max()), float(mc.max()), 1.0)
    fig, axes = plt.subplots(1, 5 if gt is not None else 4, figsize=(16 if gt is not None else 13, 3.4))
    axes[0].imshow(rgb); axes[0].set_title("Input (896)"); axes[0].axis("off")
    axes[1].imshow(cv2.resize(ma, (896, 896)), cmap="magma", vmin=0, vmax=vmax); axes[1].set_title("A_448"); axes[1].axis("off")
    axes[2].imshow(mb, cmap="magma", vmin=0, vmax=vmax); axes[2].set_title("B_TILED_896"); axes[2].axis("off")
    axes[3].imshow(mc, cmap="magma", vmin=0, vmax=vmax); axes[3].set_title("C_OVERLAP_896"); axes[3].axis("off")
    if gt is not None:
        axes[4].imshow(cv2.resize(gt, (896, 896), interpolation=cv2.INTER_NEAREST), cmap="gray"); axes[4].set_title("GT Mask"); axes[4].axis("off")
    fig.suptitle(title, fontsize=10)
    plt.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def run_evaluate() -> dict[str, Any]:
    DOCS_8O.mkdir(parents=True, exist_ok=True)
    fig_dir = DOCS_8O / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    scratch_root = RUNS_8O / "scratch"
    scratch_root.mkdir(parents=True, exist_ok=True)

    p1 = json.loads((ROOT / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    manifest_by_sid = {str(s["sample_id"]): s for s in p1["samples"]}

    arms = ["A_448", "B_TILED_896", "C_OVERLAP_896"]
    scores: dict[str, dict[str, np.ndarray]] = {a: {} for a in arms}
    thresholds: dict[str, dict[str, Any]] = {a: {} for a in arms}
    test_y_by_cat: dict[str, np.ndarray] = {}
    test_groups_by_cat: dict[str, list[str]] = {}
    tier_by_cat: dict[str, list[str]] = {}
    def_aps: dict[str, dict[str, np.ndarray]] = {a: {} for a in arms}
    tiny_aps: dict[str, dict[str, np.ndarray]] = {a: {} for a in arms}
    pix_aps: dict[str, dict[str, float]] = {a: {} for a in arms}
    aupros: dict[str, dict[str, float]] = {a: {} for a in arms}

    sm448 = seam_mask_896(8)
    sm_all = _all_overlap_seam_mask_896(8)
    seam_stats = {
        a: {"norm_in_448": [], "norm_out_448": [], "norm_in_all": [], "norm_out_all": [],
            "fp_in_448": 0, "fp_in_all": 0, "fp_tot": 0,
            "seam_tp": 0, "seam_tot": 0, "seam_aps": [],
            "int_tp": 0, "int_tot": 0, "int_aps": []}
        for a in ["B_TILED_896", "C_OVERLAP_896"]
    }
    b_seam_fps_recovered_by_c = 0
    b_seam_fps_total = 0
    transitions: list[dict[str, Any]] = []
    saved_examples: dict[str, bool] = {"norm_fp_rec": False, "def_rec": False, "def_miss": False, "unchanged": False}

    for cat in CATS:
        za = np.load(RUNS_8M / "maps" / cat / "g3_j3_maps.npz", allow_pickle=False)
        zb = np.load(RUNS_8N / "maps" / cat / "b_tiled_896_maps.npz", allow_pickle=False)
        zc = np.load(RUNS_8O / "maps" / cat / "c_overlap_896_maps.npz", allow_pickle=False)
        sids = [str(s) for s in za["test_sids"]]
        assert sids == [str(s) for s in zb["test_sids"]] == [str(s) for s in zc["test_sids"]]
        y = za["test_y"].astype(np.int32)
        test_y_by_cat[cat] = y
        test_groups_by_cat[cat] = [str(manifest_by_sid[s].get("source_group", s)) for s in sids]

        cal_maps = {"A_448": za["exp_scores_448"], "B_TILED_896": zb["cal_maps_896"], "C_OVERLAP_896": zc["cal_maps_896"]}
        tst_maps = {"A_448": za["test_scores_448"], "B_TILED_896": zb["test_maps_896"], "C_OVERLAP_896": zc["test_maps_896"]}
        k_map = {"A_448": K_448, "B_TILED_896": K_896, "C_OVERLAP_896": K_896}

        for arm in arms:
            c_sc = np.array([topk_mean_score(cal_maps[arm][i], k_map[arm]) for i in range(len(cal_maps[arm]))], dtype=np.float64)
            t_sc = np.array([topk_mean_score(tst_maps[arm][i], k_map[arm]) for i in range(len(tst_maps[arm]))], dtype=np.float64)
            scores[arm][cat] = t_sc
            tau, k_ord = split_conformal_c1(c_sc, alpha=0.05)
            p_dec = split_conformal_pval_preds(c_sc, c_sc, alpha=0.05)
            s_dec = (c_sc > tau).astype(np.int32)
            assert np.array_equal(p_dec, s_dec) and k_ord == 57
            thresholds[arm][cat] = {"tau": float(tau), "k": int(k_ord), "n_calib": len(c_sc), "calib_self_fp": int(s_dec.sum())}

        tiers: list[str] = []
        aps = {a: [] for a in arms}
        t_aps = {a: [] for a in arms}
        pair_lists = {a: [] for a in arms}

        for i, sid in enumerate(sids):
            rec = manifest_by_sid[sid]
            ma, mb, mc = tst_maps["A_448"][i], tst_maps["B_TILED_896"][i], tst_maps["C_OVERLAP_896"][i]
            da = int(scores["A_448"][cat][i] > thresholds["A_448"][cat]["tau"])
            db = int(scores["B_TILED_896"][cat][i] > thresholds["B_TILED_896"][cat]["tau"])
            dc = int(scores["C_OVERLAP_896"][cat][i] > thresholds["C_OVERLAP_896"][cat]["tau"])

            if y[i] == 1:
                raw_m = cv2.imread(str(AD1_DIR / rec["mask_path"]), cv2.IMREAD_UNCHANGED)
                gt = (raw_m > 0).astype(np.uint8) if raw_m.ndim == 2 else (raw_m.max(axis=2) > 0).astype(np.uint8)
                h, w = gt.shape
                tr = size_tier(float(gt.mean()))
                tiers.append(tr)
                gt_896 = cv2.resize(gt, (896, 896), interpolation=cv2.INTER_NEAREST) > 0
                in_seam = bool((gt_896 & sm448).any())
                for arm, mp in [("A_448", ma), ("B_TILED_896", mb), ("C_OVERLAP_896", mc)]:
                    nat = cv2.resize(mp, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
                    ap_i = float(average_precision_score(gt.ravel(), nat.ravel()))
                    aps[arm].append(ap_i)
                    if tr == "tiny":
                        t_aps[arm].append(ap_i)
                    pair_lists[arm].append((nat, gt))
                    if arm in seam_stats:
                        d_arm = db if arm == "B_TILED_896" else dc
                        if in_seam:
                            seam_stats[arm]["seam_tot"] += 1
                            seam_stats[arm]["seam_tp"] += d_arm
                            seam_stats[arm]["seam_aps"].append(ap_i)
                        else:
                            seam_stats[arm]["int_tot"] += 1
                            seam_stats[arm]["int_tp"] += d_arm
                            seam_stats[arm]["int_aps"].append(ap_i)
                if dc != da or dc != db:
                    transitions.append({
                        "category": cat, "sample_id": sid, "label": "defect", "size_tier": tr,
                        "a_det": da, "b_det": db, "c_det": dc, "touches_seam_448": int(in_seam),
                    })
                if not saved_examples["def_rec"] and dc == 1 and da == 0:
                    _save_visual_panel(fig_dir / "ex_defect_recovered.png", f"Recovered Defect: {sid}", AD1_DIR / rec["image_path"], ma, mb, mc, gt)
                    saved_examples["def_rec"] = True
                if not saved_examples["def_miss"] and dc == 0 and da == 1:
                    _save_visual_panel(fig_dir / "ex_defect_new_miss.png", f"New Miss: {sid}", AD1_DIR / rec["image_path"], ma, mb, mc, gt)
                    saved_examples["def_miss"] = True
                if not saved_examples["unchanged"] and dc == 1 and da == 1 and tr == "tiny":
                    _save_visual_panel(fig_dir / "ex_tiny_unchanged.png", f"Unchanged Tiny TP: {sid}", AD1_DIR / rec["image_path"], ma, mb, mc, gt)
                    saved_examples["unchanged"] = True
            else:
                tiers.append("normal")
                with Image.open(AD1_DIR / rec["image_path"]) as im:
                    w, h = im.size
                gt0 = np.zeros((h, w), dtype=np.uint8)
                for arm, mp in [("A_448", ma), ("B_TILED_896", mb), ("C_OVERLAP_896", mc)]:
                    nat = cv2.resize(mp, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
                    pair_lists[arm].append((nat, gt0))
                    if arm in seam_stats:
                        seam_stats[arm]["norm_in_448"].append(float(mp[sm448].mean()))
                        seam_stats[arm]["norm_out_448"].append(float(mp[~sm448].mean()))
                        seam_stats[arm]["norm_in_all"].append(float(mp[sm_all].mean()))
                        seam_stats[arm]["norm_out_all"].append(float(mp[~sm_all].mean()))
                        d_arm = db if arm == "B_TILED_896" else dc
                        if d_arm == 1:
                            py, px = divmod(int(np.argmax(mp)), 896)
                            seam_stats[arm]["fp_tot"] += 1
                            if sm448[py, px]:
                                seam_stats[arm]["fp_in_448"] += 1
                            if sm_all[py, px]:
                                seam_stats[arm]["fp_in_all"] += 1
                py_b, px_b = divmod(int(np.argmax(mb)), 896)
                if db == 1 and sm448[py_b, px_b]:
                    b_seam_fps_total += 1
                    if dc == 0:
                        b_seam_fps_recovered_by_c += 1
                    if not saved_examples["norm_fp_rec"] and dc == 0:
                        _save_visual_panel(fig_dir / "ex_normal_seam_fp_recovered.png", f"Recovered B Seam FP: {sid}", AD1_DIR / rec["image_path"], ma, mb, mc, None)
                        saved_examples["norm_fp_rec"] = True
                if dc != da or dc != db:
                    transitions.append({
                        "category": cat, "sample_id": sid, "label": "normal", "size_tier": "normal",
                        "a_det": da, "b_det": db, "c_det": dc, "touches_seam_448": int(sm448[py_b, px_b]),
                    })

        tier_by_cat[cat] = tiers
        for arm in arms:
            def_aps[arm][cat] = np.array(aps[arm])
            tiny_aps[arm][cat] = np.array(t_aps[arm])
            px_ap, _ = compute_exact_bounded_pixel_ap_auroc(pair_lists[arm], scratch_root=scratch_root)
            pix_aps[arm][cat] = float(px_ap)
            aupros[arm][cat] = float(compute_bounded_aupro(pair_lists[arm], max_fpr=0.05, temp_root=scratch_root)["aupro"])
        za.close(); zb.close(); zc.close()

    (DOCS_8O / "calibration_threshold_lock.json").write_text(json.dumps(thresholds, indent=2) + "\n", encoding="utf-8")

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
                "native_pixel_ap": round(pix_aps[arm][cat], 6),
                "def_img_ap": round(float(def_aps[arm][cat].mean()), 6),
                "tiny_def_img_ap": round(float(tiny_aps[arm][cat].mean()), 6),
                "aupro_05": round(aupros[arm][cat], 6),
            })
        comp_rows.append({
            "arm": arm, "scope": "macro_5", "tp": tot_tp, "fp": tot_fp, "tn": tot_tn, "fn": tot_fn,
            "recall": round(float(np.mean(cat_rec)), 6), "fpr": round(float(np.mean(cat_fpr)), 6),
            "tiny_tp": tiny_tp, "tiny_tot": tiny_tot, "tiny_recall": round(tiny_tp / tiny_tot, 6),
            "image_auroc": round(float(np.mean(cat_aur)), 6), "partial_auroc_0_05": round(float(np.mean(cat_paur)), 6),
            "native_pixel_ap": round(float(np.mean([pix_aps[arm][c] for c in CATS])), 6),
            "def_img_ap": round(float(np.mean([def_aps[arm][c].mean() for c in CATS])), 6),
            "tiny_def_img_ap": round(float(np.mean([tiny_aps[arm][c].mean() for c in CATS])), 6),
            "aupro_05": round(float(np.mean([aupros[arm][c] for c in CATS])), 6),
        })
        comp_rows.append({
            "arm": arm, "scope": "pooled", "tp": tot_tp, "fp": tot_fp, "tn": tot_tn, "fn": tot_fn,
            "recall": round(tot_tp / (tot_tp + tot_fn), 6), "fpr": round(tot_fp / (tot_fp + tot_tn), 6),
            "tiny_tp": tiny_tp, "tiny_tot": tiny_tot, "tiny_recall": round(tiny_tp / tiny_tot, 6),
            "image_auroc": round(float(roc_auc_score(np.concatenate([test_y_by_cat[c] for c in CATS]), np.concatenate([scores[arm][c] for c in CATS]))), 6),
            "partial_auroc_0_05": None, "native_pixel_ap": None, "def_img_ap": None, "tiny_def_img_ap": None, "aupro_05": None,
        })

    with open(DOCS_8O / "arm_comparison.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(comp_rows[0].keys())); w.writeheader(); w.writerows(comp_rows)

    with open(DOCS_8O / "paired_transitions.csv", "w", encoding="utf-8", newline="") as f:
        if transitions:
            w = csv.DictWriter(f, fieldnames=list(transitions[0].keys())); w.writeheader(); w.writerows(transitions)

    # 2,000-replicate paired product- & class-stratified source-grouped bootstrap (C vs A, C vs B)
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

    boot_out: dict[str, Any] = {}
    for ref_arm in ["A_448", "B_TILED_896"]:
        d_rec, d_tiny, d_fpr, d_aur, d_ap = [], [], [], [], []
        for _ in range(2000):
            tp_c = tp_r = n_pos = fp_c = fp_r = n_neg = tiny_c = tiny_r = n_tiny = 0
            aur_d, ap_d = [], []
            for cat in CATS:
                idx0 = grouped_idx[(cat, 0)]; idx1 = grouped_idx[(cat, 1)]
                sel0 = np.concatenate([idx0[g] for g in rng.integers(0, len(idx0), size=len(idx0))])
                sel1 = np.concatenate([idx1[g] for g in rng.integers(0, len(idx1), size=len(idx1))])
                sel = np.concatenate([sel0, sel1])
                yb = test_y_by_cat[cat][sel]
                scr = scores[ref_arm][cat][sel]; scc = scores["C_OVERLAP_896"][cat][sel]
                dr = (scr > thresholds[ref_arm][cat]["tau"]).astype(np.int32)
                dc = (scc > thresholds["C_OVERLAP_896"][cat]["tau"]).astype(np.int32)
                pm = yb == 1; nm = yb == 0
                n_pos += int(pm.sum()); n_neg += int(nm.sum())
                tp_r += int(dr[pm].sum()); tp_c += int(dc[pm].sum())
                fp_r += int(dr[nm].sum()); fp_c += int(dc[nm].sum())
                tm = np.array([tier_by_cat[cat][k] == "tiny" for k in sel], dtype=bool)
                if tm.any():
                    n_tiny += int(tm.sum()); tiny_r += int(dr[tm].sum()); tiny_c += int(dc[tm].sum())
                aur_d.append(float(roc_auc_score(yb, scc) - roc_auc_score(yb, scr)))
                pos_positions = np.flatnonzero(test_y_by_cat[cat] == 1)
                pos_map = {int(orig_i): j for j, orig_i in enumerate(pos_positions)}
                def_sel = np.array([pos_map[int(k)] for k in sel1], dtype=np.int32)
                ap_d.append(float(def_aps["C_OVERLAP_896"][cat][def_sel].mean() - def_aps[ref_arm][cat][def_sel].mean()))
            d_rec.append((tp_c - tp_r) / n_pos); d_tiny.append((tiny_c - tiny_r) / n_tiny)
            d_fpr.append((fp_c - fp_r) / n_neg); d_aur.append(float(np.mean(aur_d))); d_ap.append(float(np.mean(ap_d)))

        def _ci(arr):
            lo, hi = np.percentile(arr, [2.5, 97.5])
            return [round(float(lo), 6), round(float(hi), 6)]

        r_p = [r for r in comp_rows if r["arm"] == ref_arm and r["scope"] == "pooled"][0]
        c_p = [r for r in comp_rows if r["arm"] == "C_OVERLAP_896" and r["scope"] == "pooled"][0]
        r_m = [r for r in comp_rows if r["arm"] == ref_arm and r["scope"] == "macro_5"][0]
        c_m = [r for r in comp_rows if r["arm"] == "C_OVERLAP_896" and r["scope"] == "macro_5"][0]
        boot_out[f"C_minus_{ref_arm}"] = {
            "tiny_recall_diff": round(c_p["tiny_recall"] - r_p["tiny_recall"], 6), "tiny_recall_ci95": _ci(d_tiny),
            "overall_recall_diff": round(c_p["recall"] - r_p["recall"], 6), "overall_recall_ci95": _ci(d_rec),
            "pooled_fp_diff": int(c_p["fp"] - r_p["fp"]), "pooled_fpr_diff": round(c_p["fpr"] - r_p["fpr"], 6), "pooled_fpr_ci95": _ci(d_fpr),
            "macro_auroc_diff": round(c_m["image_auroc"] - r_m["image_auroc"], 6), "macro_auroc_ci95": _ci(d_aur),
            "macro_def_img_ap_diff": round(c_m["def_img_ap"] - r_m["def_img_ap"], 6), "macro_def_img_ap_ci95": _ci(d_ap),
        }

    # Seam summary
    seam_summary = {
        a: {
            "norm_mean_in_448": float(np.mean(v["norm_in_448"])),
            "norm_mean_out_448": float(np.mean(v["norm_out_448"])),
            "norm_mean_in_all": float(np.mean(v["norm_in_all"])),
            "norm_mean_out_all": float(np.mean(v["norm_out_all"])),
            "fp_in_448": v["fp_in_448"], "fp_in_all": v["fp_in_all"], "fp_tot": v["fp_tot"],
            "seam_defects_tp": v["seam_tp"], "seam_defects_tot": v["seam_tot"],
            "seam_defects_mean_ap": float(np.mean(v["seam_aps"])),
            "interior_defects_tp": v["int_tp"], "interior_defects_tot": v["int_tot"],
            "interior_defects_mean_ap": float(np.mean(v["int_aps"])),
        }
        for a, v in seam_stats.items()
    }
    seam_summary["b_seam_448_fps_total"] = b_seam_fps_total
    seam_summary["b_seam_448_fps_recovered_by_c"] = b_seam_fps_recovered_by_c

    c_p = [r for r in comp_rows if r["arm"] == "C_OVERLAP_896" and r["scope"] == "pooled"][0]
    a_p = [r for r in comp_rows if r["arm"] == "A_448" and r["scope"] == "pooled"][0]
    c_m = [r for r in comp_rows if r["arm"] == "C_OVERLAP_896" and r["scope"] == "macro_5"][0]
    a_m = [r for r in comp_rows if r["arm"] == "A_448" and r["scope"] == "macro_5"][0]

    summary = {
        "paired_bootstrap": boot_out,
        "seam_comparison": seam_summary,
        "mechanism_success": bool(
            (seam_summary["C_OVERLAP_896"]["norm_mean_in_448"] - seam_summary["C_OVERLAP_896"]["norm_mean_out_448"])
            < (seam_summary["B_TILED_896"]["norm_mean_in_448"] - seam_summary["B_TILED_896"]["norm_mean_out_448"])
            and seam_summary["C_OVERLAP_896"]["seam_defects_mean_ap"] > seam_summary["B_TILED_896"]["seam_defects_mean_ap"]
        ),
        "research_advancement_vs_a": bool(
            (c_p["tiny_recall"] - a_p["tiny_recall"]) >= 0.03
            and (c_p["recall"] - a_p["recall"]) >= 0.0
            and c_p["fp"] <= a_p["fp"]
            and (c_m["def_img_ap"] - a_m["def_img_ap"]) >= -0.005
        ),
        "operational_90_5_met_c": bool(c_p["tp"] >= 394 and c_p["fp"] <= 8),
    }
    (DOCS_8O / "paired_bootstrap.json").write_text(json.dumps(boot_out, indent=2) + "\n", encoding="utf-8")
    (DOCS_8O / "seam_diagnostics.json").write_text(json.dumps(seam_summary, indent=2) + "\n", encoding="utf-8")
    (DOCS_8O / "evaluation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8O 9-Tile Overlapping 896x896 G3_J3 Study")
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
            print(f"[PHASE8O] {cat}: {res}", flush=True)
        DOCS_8O.mkdir(parents=True, exist_ok=True)
        (DOCS_8O / "resource_profile.json").write_text(json.dumps({"profiles": profs}, indent=2) + "\n", encoding="utf-8")

    if args.evaluate:
        res = run_evaluate()
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

