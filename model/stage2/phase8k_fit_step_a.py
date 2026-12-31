"""Phase 8K Step A Fitting & Calibration (Option B: G3+J3 + 3 Matched Controls).

Strictly isolated from VisA_20220922.tar and 1cls.csv: reads ONLY
runs/phase8k/train_normals_manifest.json and extracted train-normal images.
Zero test-image decoding, zero test predictions, zero test scoring.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import resource
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.backbones.cnn_backbone import CNNBackbone
from model.data.transforms import PairedTransform
from model.stage2.phase6e_density_study import chunked_min_sq_dist
from model.stage2.phase8g_extract import MultiBlockDINOv2, _align_norm
from model.stage2.phase8h_train_and_eval import Scale0SpatialGate, _make_synthetic_image_and_mask

CATEGORIES = [
    "pcb1", "pcb2", "pcb3", "pcb4",
    "capsules", "candle", "macaroni1", "macaroni2",
    "cashew", "chewinggum", "fryum", "pipe_fryum",
]
ARMS = ["G3_J3", "LEARNED_PRODUCT", "ADAPTIVE_SPATIAL", "ADAPTIVE_SHUFFLED"]
BANK_BUDGET = 16384
S1_TOP_K = 2008
MAX_RSS_HARD_STOP_BYTES = 8 * (1024 ** 3)
MIN_MEM_AVAILABLE_BYTES = 6 * (1024 ** 3)


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def check_memory_budget() -> dict[str, int]:
    rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    mem_avail_bytes = 0
    with open("/proc/meminfo", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                mem_avail_bytes = int(line.split()[1]) * 1024
                break
    if rss_bytes > MAX_RSS_HARD_STOP_BYTES:
        raise MemoryError(f"RSS {rss_bytes} exceeds 8 GiB hard stop ({MAX_RSS_HARD_STOP_BYTES})")
    if mem_avail_bytes > 0 and mem_avail_bytes < MIN_MEM_AVAILABLE_BYTES:
        raise MemoryError(
            f"MemAvailable {mem_avail_bytes} below 6 GiB minimum ({MIN_MEM_AVAILABLE_BYTES})"
        )
    return {"rss_bytes": rss_bytes, "mem_avail_bytes": mem_avail_bytes}


def split_conformal_c1(cal_scores: np.ndarray, alpha: float = 0.05) -> tuple[float, int]:
    n = len(cal_scores)
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k > n:
        return float("inf"), k
    return float(np.sort(cal_scores)[k - 1]), k


def split_conformal_pval_preds(cal_scores: np.ndarray, q_scores: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    n = len(cal_scores)
    return np.array(
        [int(((1.0 + int((cal_scores >= q).sum())) / (n + 1.0)) <= alpha) for q in q_scores],
        dtype=np.int32,
    )


def n2_apply(arr: np.ndarray, sorted_tr: np.ndarray, n2_scale: float) -> np.ndarray:
    flat = arr.ravel()
    n_tot = len(sorted_tr)
    idx_ge = np.searchsorted(sorted_tr, flat, side="left")
    ev = -np.log((1.0 + (n_tot - idx_ge)) / (n_tot + 1.0)) / n2_scale
    return ev.reshape(arr.shape).astype(np.float32)


def s1_score(m448: np.ndarray) -> float:
    return float(np.sort(m448.ravel())[-S1_TOP_K:].mean())


def shuffle_alpha_deterministic(alpha_112: np.ndarray, sample_id: str) -> np.ndarray:
    seed = int(hashlib.sha256(sample_id.encode("utf-8")).hexdigest()[:8], 16) ^ 8842
    rng = np.random.Generator(np.random.PCG64(seed))
    perm = rng.permutation(alpha_112.size)
    return alpha_112.ravel()[perm].reshape(alpha_112.shape)


def assemble_448(s0: np.ndarray, s1: np.ndarray, s2: np.ndarray, s3: np.ndarray) -> np.ndarray:
    return 0.25 * (
        cv2.resize(s0.astype(np.float32), (448, 448), interpolation=cv2.INTER_LINEAR)
        + cv2.resize(s1.astype(np.float32), (448, 448), interpolation=cv2.INTER_LINEAR)
        + cv2.resize(s2.astype(np.float32), (448, 448), interpolation=cv2.INTER_LINEAR)
        + cv2.resize(s3.astype(np.float32), (448, 448), interpolation=cv2.INTER_LINEAR)
    )


def reliability_loss(
    alpha: torch.Tensor, c0: torch.Tensor, d0: torch.Tensor, mask: torch.Tensor, is_syn: torch.Tensor
) -> torch.Tensor:
    m0 = alpha * c0 + (1.0 - alpha) * d0
    diff = (c0 - d0).detach()
    target = torch.sigmoid(2.0 * diff)
    mask_f = mask.float() * is_syn.view(-1, 1, 1)
    rel_loss = ((alpha - target) ** 2 * mask_f).sum() / (mask_f.sum() + 1e-6)
    clean_mask = 1.0 - mask_f
    bg_loss = (m0 * clean_mask).mean()
    def_loss = (F.relu(3.0 - m0) * mask_f).sum() / (mask_f.sum() + 1e-6)
    return rel_loss + 0.2 * bg_loss + 0.3 * def_loss


def _sample_bank_indices(n_fit: int, grid_hw: tuple[int, int], rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    total_patches = n_fit * grid_hw[0] * grid_hw[1]
    sel = rng.choice(total_patches, size=BANK_BUDGET, replace=False)
    hw = grid_hw[0] * grid_hw[1]
    return sel // hw, sel % hw


def _extract_image_scales(
    img_tensor: torch.Tensor,
    cnn_s0: CNNBackbone,
    dino: MultiBlockDINOv2,
) -> dict[str, torch.Tensor]:
    """Return flattened (HW, D) float32 tensors on GPU for all 5 scales."""
    c0_map = cnn_s0(img_tensor)[0][0]  # (256, 112, 112)
    blks = dino.forward_blocks(img_tensor)
    return {
        "s0_cnn": c0_map.permute(1, 2, 0).reshape(112 * 112, 256),
        "s0_b3": _align_norm(blks[3], (112, 112))[0].permute(1, 2, 0).reshape(112 * 112, 384),
        "s1_b6": _align_norm(blks[6], (56, 56))[0].permute(1, 2, 0).reshape(56 * 56, 384),
        "s2_b11": _align_norm(blks[11], (28, 28))[0].permute(1, 2, 0).reshape(28 * 28, 384),
        "s3_b9": _align_norm(blks[9], (14, 14))[0].permute(1, 2, 0).reshape(14 * 14, 384),
    }


def _min_sq_dist_excluding(
    q_feats: torch.Tensor,
    bank_feats: torch.Tensor,
    bank_src: np.ndarray,
    exclude_img_idx: int | None,
    chunk_size: int = 4096,
) -> np.ndarray:
    """Compute min squared Euclidean distance against bank, optionally excluding one source image."""
    # q_feats: (HW, D) on GPU, bank_feats: (16384, D) on GPU
    n_q = q_feats.shape[0]
    best = torch.full((n_q,), float("inf"), device=q_feats.device, dtype=torch.float32)
    q_sq = (q_feats * q_feats).sum(dim=1, keepdim=True)
    for st in range(0, bank_feats.shape[0], chunk_size):
        en = min(st + chunk_size, bank_feats.shape[0])
        b_chunk = bank_feats[st:en]
        dists = q_sq + (b_chunk * b_chunk).sum(dim=1).unsqueeze(0) - 2.0 * (q_feats @ b_chunk.T)
        dists.clamp_(min=0.0)
        if exclude_img_idx is not None:
            mask = torch.from_numpy(bank_src[st:en] == exclude_img_idx).to(q_feats.device)
            if mask.any():
                dists[:, mask] = float("inf")
        best = torch.minimum(best, dists.min(dim=1).values)
    return best.detach().cpu().numpy().astype(np.float32)


def process_category_features_and_banks(
    cat: str,
    fit_recs: list[dict[str, Any]],
    calib_recs: list[dict[str, Any]],
    cache_dir: Path,
    cnn_s0: CNNBackbone,
    dino: MultiBlockDINOv2,
    device: torch.device,
) -> dict[str, Any]:
    cat_dir = cache_dir / cat
    done_marker = cat_dir / "cat_cache_done.json"
    if done_marker.exists():
        return json.loads(done_marker.read_text(encoding="utf-8"))

    cat_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    tf448 = PairedTransform(profile="test", image_size=448)

    fit_recs = sorted(fit_recs, key=lambda r: r["sample_id"])
    calib_recs = sorted(calib_recs, key=lambda r: r["sample_id"])
    n_fit = len(fit_recs)

    scale_specs = [
        ("s0_cnn", (112, 112), 256),
        ("s0_b3", (112, 112), 384),
        ("s1_b6", (56, 56), 384),
        ("s2_b11", (28, 28), 384),
        ("s3_b9", (14, 14), 384),
    ]
    rng = np.random.Generator(np.random.PCG64(42))
    bank_plan: dict[str, dict[str, Any]] = {}
    banks_gpu: dict[str, torch.Tensor] = {}
    by_img_needed: dict[int, list[tuple[str, np.ndarray, np.ndarray]]] = {i: [] for i in range(n_fit)}

    for sname, hw, dim in scale_specs:
        src_img, pos_idx = _sample_bank_indices(n_fit, hw, rng)
        bank_plan[sname] = {"hw": hw, "dim": dim, "src_img": src_img, "pos_idx": pos_idx}
        banks_gpu[sname] = torch.empty((BANK_BUDGET, dim), dtype=torch.float32, device=device)
        for i in range(n_fit):
            locs = np.flatnonzero(src_img == i)
            if len(locs) > 0:
                by_img_needed[i].append((sname, locs, pos_idx[locs]))

    # Pass 1: stream rebuilt_fit images to populate exact 16,384-patch banks
    with torch.no_grad():
        for i, rec in enumerate(fit_recs):
            img_pil = Image.open(rec["image_path"]).convert("RGB")
            img_t = tf448(img_pil, None)[0].unsqueeze(0).to(device)
            feats = _extract_image_scales(img_t, cnn_s0, dino)
            for sname, locs, p_idx in by_img_needed[i]:
                locs_t = torch.from_numpy(locs).to(device)
                p_t = torch.from_numpy(p_idx).to(device)
                banks_gpu[sname][locs_t] = feats[sname][p_t]

    # Save banks (float16) for future Step B
    bank_save: dict[str, Any] = {}
    for sname, _, _ in scale_specs:
        bank_save[f"{sname}_bank"] = banks_gpu[sname].detach().cpu().half().numpy()
        bank_save[f"{sname}_src"] = bank_plan[sname]["src_img"].astype(np.int32)
    np.savez_compressed(cat_dir / "banks.npz", **bank_save)

    # Pass 2: compute leave-one-out clean & synthetic distance maps on rebuilt_fit
    clean_maps = {sname: np.empty((n_fit, *hw), dtype=np.float32) for sname, hw, _ in scale_specs}
    syn_maps = {sname: np.empty((n_fit, *hw), dtype=np.float32) for sname, hw, _ in scale_specs}
    syn_masks_112 = np.empty((n_fit, 112, 112), dtype=np.uint8)
    rng_syn = np.random.Generator(np.random.PCG64(42 + sum(ord(c) for c in cat)))

    with torch.no_grad():
        for i, rec in enumerate(fit_recs):
            img_pil = Image.open(rec["image_path"]).convert("RGB")
            img_t = tf448(img_pil, None)[0].unsqueeze(0).to(device)
            feats = _extract_image_scales(img_t, cnn_s0, dino)
            for sname, hw, _ in scale_specs:
                d = _min_sq_dist_excluding(feats[sname], banks_gpu[sname], bank_plan[sname]["src_img"], i)
                clean_maps[sname][i] = d.reshape(hw)

            kind = "thin_scar" if (i % 2 == 0) else "medium_patch"
            syn_pil, syn_mask = _make_synthetic_image_and_mask(img_pil, rng_syn, kind)
            syn_masks_112[i] = cv2.resize(syn_mask, (112, 112), interpolation=cv2.INTER_NEAREST)
            syn_t = tf448(syn_pil, None)[0].unsqueeze(0).to(device)
            s_feats = _extract_image_scales(syn_t, cnn_s0, dino)
            for sname, hw, _ in scale_specs:
                d = _min_sq_dist_excluding(s_feats[sname], banks_gpu[sname], bank_plan[sname]["src_img"], i)
                syn_maps[sname][i] = d.reshape(hw)

    # Fit N2 normalizers strictly on clean rebuilt_fit distances
    n2_params: dict[str, Any] = {}
    n2_clean: dict[str, np.ndarray] = {}
    n2_syn: dict[str, np.ndarray] = {}
    for sname, hw, _ in scale_specs:
        sorted_tr = np.sort(clean_maps[sname].ravel())
        n_tot = len(sorted_tr)
        # Training mean of -log((1 + rank)/(n_tot + 1)) before scaling
        idx_ge = np.searchsorted(sorted_tr, clean_maps[sname].ravel(), side="left")
        raw_ev = -np.log((1.0 + (n_tot - idx_ge)) / (n_tot + 1.0))
        n2_scale = float(raw_ev.mean())
        n2_params[f"{sname}_sorted"] = sorted_tr.astype(np.float32)
        n2_params[f"{sname}_scale"] = np.array([n2_scale], dtype=np.float32)
        n2_clean[sname] = (raw_ev.reshape(n_fit, *hw) / n2_scale).astype(np.float16)
        n2_syn[sname] = n2_apply(syn_maps[sname], sorted_tr, n2_scale).astype(np.float16)

    np.savez_compressed(cat_dir / "n2_params.npz", **n2_params)
    np.savez_compressed(
        cat_dir / "train_streams.npz",
        clean_s0_cnn=n2_clean["s0_cnn"],
        clean_s0_b3=n2_clean["s0_b3"],
        clean_s1_b6=n2_clean["s1_b6"],
        clean_s2_b11=n2_clean["s2_b11"],
        clean_s3_b9=n2_clean["s3_b9"],
        syn_s0_cnn=n2_syn["s0_cnn"],
        syn_s0_b3=n2_syn["s0_b3"],
        syn_s1_b6=n2_syn["s1_b6"],
        syn_s2_b11=n2_syn["s2_b11"],
        syn_s3_b9=n2_syn["s3_b9"],
        syn_masks_112=syn_masks_112,
    )

    # Pass 3: extract N2-normalized maps for the 59 calib_nominal images
    n_cal = len(calib_recs)
    cal_n2 = {sname: np.empty((n_cal, *hw), dtype=np.float32) for sname, hw, _ in scale_specs}
    with torch.no_grad():
        for i, rec in enumerate(calib_recs):
            img_pil = Image.open(rec["image_path"]).convert("RGB")
            img_t = tf448(img_pil, None)[0].unsqueeze(0).to(device)
            feats = _extract_image_scales(img_t, cnn_s0, dino)
            for sname, hw, _ in scale_specs:
                d = _min_sq_dist_excluding(feats[sname], banks_gpu[sname], bank_plan[sname]["src_img"], None)
                cal_n2[sname][i] = n2_apply(
                    d.reshape(hw), n2_params[f"{sname}_sorted"], float(n2_params[f"{sname}_scale"][0])
                )

    np.savez_compressed(
        cat_dir / "calib_maps.npz",
        sample_ids=np.array([r["sample_id"] for r in calib_recs]),
        **cal_n2,
    )

    elapsed = time.perf_counter() - t0
    mem = check_memory_budget()
    vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
    summary = {
        "category": cat,
        "n_fit": n_fit,
        "n_calib": n_cal,
        "elapsed_sec": round(elapsed, 2),
        "rss_bytes": mem["rss_bytes"],
        "mem_avail_bytes": mem["mem_avail_bytes"],
        "max_vram_mb": round(vram_mb, 2),
        "banks_sha256": sha256_file(cat_dir / "banks.npz"),
        "n2_sha256": sha256_file(cat_dir / "n2_params.npz"),
        "calib_maps_sha256": sha256_file(cat_dir / "calib_maps.npz"),
    }
    done_marker.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    del banks_gpu
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


def train_option_b_heads(cache_dir: Path, cats: list[str], device: torch.device) -> tuple[dict[str, float], Scale0SpatialGate]:
    torch.manual_seed(42)
    np.random.seed(42)
    # Build lightweight index of (cat_idx, prefix, local_idx) to stream batches without blowing RAM
    cat_streams: list[tuple[int, np.lib.npyio.NpzFile]] = []
    index_rows: list[tuple[int, str, int, float]] = []
    for c_idx, cat in enumerate(cats):
        z = np.load(cache_dir / cat / "train_streams.npz")
        cat_streams.append((c_idx, z))
        n = len(z["clean_s0_cnn"])
        for i in range(n):
            index_rows.append((c_idx, "clean", i, 0.0))
            index_rows.append((c_idx, "syn", i, 1.0))

    prod_logits = nn.Parameter(torch.zeros(len(cats), device=device))
    gate = Scale0SpatialGate().to(device)
    opt_p = torch.optim.AdamW([prod_logits], lr=5e-2)
    opt_a = torch.optim.AdamW(gate.parameters(), lr=1e-3, weight_decay=1e-4)

    rng_tr = np.random.Generator(np.random.PCG64(42))
    n_items = len(index_rows)

    for _epoch in range(15):
        perm = rng_tr.permutation(n_items)
        for st in range(0, n_items, 16):
            batch_idx = perm[st : st + 16]
            c0_l, d0_l, s1_l, s2_l, s3_l, mk_l, ct_l, sy_l = [], [], [], [], [], [], [], []
            for bi in batch_idx:
                c_idx, prefix, li, is_syn = index_rows[bi]
                z = cat_streams[c_idx][1]
                c0_l.append(z[f"{prefix}_s0_cnn"][li].astype(np.float32))
                d0_l.append(z[f"{prefix}_s0_b3"][li].astype(np.float32))
                s1_l.append(z[f"{prefix}_s1_b6"][li].astype(np.float32))
                s2_l.append(z[f"{prefix}_s2_b11"][li].astype(np.float32))
                s3_l.append(z[f"{prefix}_s3_b9"][li].astype(np.float32))
                mk_l.append(z["syn_masks_112"][li] if is_syn > 0.5 else np.zeros((112, 112), dtype=np.uint8))
                ct_l.append(c_idx)
                sy_l.append(is_syn)

            c0 = torch.from_numpy(np.stack(c0_l)).to(device)
            d0 = torch.from_numpy(np.stack(d0_l)).to(device)
            s1 = torch.from_numpy(np.stack(s1_l)).to(device)
            s2 = torch.from_numpy(np.stack(s2_l)).to(device)
            s3 = torch.from_numpy(np.stack(s3_l)).to(device)
            mk = torch.from_numpy(np.stack(mk_l)).to(device)
            ct = torch.tensor(ct_l, dtype=torch.long, device=device)
            sy = torch.tensor(sy_l, dtype=torch.float32, device=device)

            opt_p.zero_grad()
            ap = torch.sigmoid(prod_logits[ct]).view(-1, 1, 1).expand_as(c0)
            reliability_loss(ap, c0, d0, mk, sy).backward()
            opt_p.step()

            opt_a.zero_grad()
            aa = gate(c0, d0, s1, s2, s3)
            reliability_loss(aa, c0, d0, mk, sy).backward()
            opt_a.step()

    for _, z in cat_streams:
        z.close()

    prod_alphas = {cats[i]: float(torch.sigmoid(prod_logits[i]).item()) for i in range(len(cats))}
    return prod_alphas, gate


def calibrate_all_arms(
    cache_dir: Path,
    cats: list[str],
    prod_alphas: dict[str, float],
    gate: Scale0SpatialGate,
    device: torch.device,
) -> dict[str, Any]:
    gate.eval()
    thresholds: dict[str, dict[str, Any]] = {arm: {} for arm in ARMS}
    for cat in cats:
        z = np.load(cache_dir / cat / "calib_maps.npz", allow_pickle=False)
        sample_ids = [str(s) for s in z["sample_ids"]]
        c0 = z["s0_cnn"]
        d0 = z["s0_b3"]
        s1 = z["s1_b6"]
        s2 = z["s2_b11"]
        s3 = z["s3_b9"]
        n_cal = len(sample_ids)

        scores_by_arm: dict[str, list[float]] = {arm: [] for arm in ARMS}
        alpha_p = prod_alphas[cat]

        with torch.no_grad():
            for i in range(n_cal):
                # G3_J3
                m_g3 = assemble_448(c0[i], s1[i], s2[i], s3[i])
                scores_by_arm["G3_J3"].append(s1_score(m_g3))

                # LEARNED_PRODUCT
                s0_lp = alpha_p * c0[i] + (1.0 - alpha_p) * d0[i]
                scores_by_arm["LEARNED_PRODUCT"].append(s1_score(assemble_448(s0_lp, s1[i], s2[i], s3[i])))

                # ADAPTIVE_SPATIAL & ADAPTIVE_SHUFFLED
                t_c0 = torch.from_numpy(c0[i]).unsqueeze(0).to(device)
                t_d0 = torch.from_numpy(d0[i]).unsqueeze(0).to(device)
                t_s1 = torch.from_numpy(s1[i]).unsqueeze(0).to(device)
                t_s2 = torch.from_numpy(s2[i]).unsqueeze(0).to(device)
                t_s3 = torch.from_numpy(s3[i]).unsqueeze(0).to(device)
                a_sp = gate(t_c0, t_d0, t_s1, t_s2, t_s3)[0].detach().cpu().numpy()

                s0_sp = a_sp * c0[i] + (1.0 - a_sp) * d0[i]
                scores_by_arm["ADAPTIVE_SPATIAL"].append(s1_score(assemble_448(s0_sp, s1[i], s2[i], s3[i])))

                a_sh = shuffle_alpha_deterministic(a_sp, sample_ids[i])
                s0_sh = a_sh * c0[i] + (1.0 - a_sh) * d0[i]
                scores_by_arm["ADAPTIVE_SHUFFLED"].append(s1_score(assemble_448(s0_sh, s1[i], s2[i], s3[i])))

        for arm in ARMS:
            sc_arr = np.array(scores_by_arm[arm], dtype=np.float64)
            tau, k = split_conformal_c1(sc_arr, alpha=0.05)
            p_preds = split_conformal_pval_preds(sc_arr, sc_arr, alpha=0.05)
            strict_preds = (sc_arr > tau).astype(np.int32)
            assert np.array_equal(p_preds, strict_preds), f"C1 tie/operator mismatch for {cat}/{arm}"
            thresholds[arm][cat] = {
                "tau": float(tau),
                "k": int(k),
                "n_calib": int(n_cal),
                "operator": "strict_gt",
                "calib_self_fp": int(strict_preds.sum()),
                "calib_scores": [float(v) for v in sc_arr],
                "calib_sample_ids": sample_ids,
            }
    return thresholds


def run_step_a_fit(
    manifest_path: Path,
    root: Path,
    profile_only: bool = False,
    profile_cat: str = "cashew",
) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = manifest["records"]
    by_cat: dict[str, dict[str, list[dict[str, Any]]]] = {c: {"rebuilt_fit": [], "calib_nominal": []} for c in CATEGORIES}
    for r in records:
        by_cat[r["category"]][r["split_role"]].append(r)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cnn_s0 = CNNBackbone("resnet50", pretrained=True, out_indices=(1,)).to(device).eval()
    dino = MultiBlockDINOv2().to(device).eval()

    cache_dir = root / "runs" / "phase8k" / "step_a_cache"
    docs_dir = root / "docs" / "phase8k"
    docs_dir.mkdir(parents=True, exist_ok=True)

    target_cats = [profile_cat] if profile_only else CATEGORIES
    summaries: list[dict[str, Any]] = []
    for cat in target_cats:
        check_memory_budget()
        summaries.append(
            process_category_features_and_banks(
                cat=cat,
                fit_recs=by_cat[cat]["rebuilt_fit"],
                calib_recs=by_cat[cat]["calib_nominal"],
                cache_dir=cache_dir,
                cnn_s0=cnn_s0,
                dino=dino,
                device=device,
            )
        )

    if profile_only:
        s = summaries[0]
        total_fit = sum(len(by_cat[c]["rebuilt_fit"]) for c in CATEGORIES)
        scale_factor = total_fit / max(1, s["n_fit"])
        proj_step_a_sec = s["elapsed_sec"] * scale_factor + 180.0
        # Future Step B has 1200 test anomaly + ~1000 test normal (~2200 test images)
        # Single-pass 5-scale extraction+scoring ~ 0.18s/img
        proj_step_b_sec = 2200 * (s["elapsed_sec"] / max(1, 2 * s["n_fit"] + s["n_calib"]))
        profile = {
            "profile_category": profile_cat,
            "measured": s,
            "total_rebuilt_fit_all_12": total_fit,
            "projected_step_a_minutes": round(proj_step_a_sec / 60.0, 2),
            "projected_step_b_minutes": round(proj_step_b_sec / 60.0, 2),
            "rss_gib": round(s["rss_bytes"] / (1024 ** 3), 3),
            "mem_avail_gib": round(s["mem_avail_bytes"] / (1024 ** 3), 3),
            "within_budget": s["rss_bytes"] <= MAX_RSS_HARD_STOP_BYTES,
        }
        (docs_dir / "resource_profile.json").write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
        return profile

    t_head = time.perf_counter()
    prod_alphas, gate = train_option_b_heads(cache_dir, CATEGORIES, device)
    head_elapsed = time.perf_counter() - t_head

    head_ckpt_path = cache_dir / "option_b_heads.pt"
    torch.save({"prod_alphas": prod_alphas, "gate_state_dict": gate.state_dict()}, head_ckpt_path)

    thresholds = calibrate_all_arms(cache_dir, CATEGORIES, prod_alphas, gate, device)
    lock_payload = {
        "phase": "Phase 8K Step A (Option B)",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "manifest_sha256": sha256_file(manifest_path),
        "head_ckpt_path": str(head_ckpt_path),
        "head_ckpt_sha256": sha256_file(head_ckpt_path),
        "head_train_elapsed_sec": round(head_elapsed, 2),
        "prod_alphas": prod_alphas,
        "category_summaries": summaries,
        "thresholds": thresholds,
        "test_images_decoded": 0,
        "test_predictions_generated": 0,
    }
    lock_path = docs_dir / "step_a_thresholds_lock.json"
    lock_path.write_text(json.dumps(lock_payload, indent=2) + "\n", encoding="utf-8")
    return lock_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8K Step A Fitting & Calibration")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--manifest", type=Path, default=Path("runs/phase8k/train_normals_manifest.json"))
    parser.add_argument("--profile-only", action="store_true")
    parser.add_argument("--profile-cat", type=str, default="cashew")
    parser.add_argument("--run-all", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    manifest_path = args.manifest if args.manifest.is_absolute() else (root / args.manifest)
    res = run_step_a_fit(
        manifest_path=manifest_path,
        root=root,
        profile_only=args.profile_only and not args.run_all,
        profile_cat=args.profile_cat,
    )
    print(json.dumps({k: v for k, v in res.items() if k != "thresholds"}, indent=2))


if __name__ == "__main__":
    main()

