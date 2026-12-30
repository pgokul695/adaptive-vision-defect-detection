"""Phase 8G: Multi-block DINOv2 (blocks 3,6,9,11) & ResNet-50 scale-0 extraction, N2 fit, and bank audit."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import resource
import time
from typing import Any, Dict, List

import numpy as np
from PIL import Image
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.data.transforms import PairedTransform
from model.stage2.phase6e_density_study import chunked_min_sq_dist
from tests.test_phase6e_nested_banks import expand_2x2_nested_indices

ROOT = Path(__file__).resolve().parents[2]
AD1_DIR = ROOT / "mvtec_anomaly_detection"
DOCS_8G = ROOT / "docs/phase8g"
RUNS_8G = ROOT / "runs/phase8g"
BANKS_8B = ROOT / "runs/phase8b/banks_cache"
CACHE_8E = ROOT / "runs/phase8e/cache"
CATS = ["screw", "cable", "grid", "capsule", "wood"]

# Target grids: s0=112x112, s1=56x56, s2=28x28, s3=14x14
TARGET_GRIDS = [(112, 112), (56, 56), (28, 28), (14, 14)]
# Blocks needed: 3 (s0), 6 (s1), 9 (s3), 11 (s0/s1/s3 for G1; s2 reused from Phase 8E)
BLOCKS_TO_EXTRACT = [3, 6, 9, 11]


class MultiBlockDINOv2(nn.Module):
    """Frozen vit_small_patch14_dinov2.lvd142m extracting normalized patch tokens at specified blocks."""

    def __init__(self) -> None:
        super().__init__()
        self.model = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, img_size=448)
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)
        assert len(self.model.blocks) == 12

    @torch.no_grad()
    def forward_blocks(self, x: torch.Tensor) -> Dict[int, torch.Tensor]:
        x = self.model.patch_embed(x)
        x = self.model._pos_embed(x)
        x = self.model.patch_drop(x)
        x = self.model.norm_pre(x)
        out: Dict[int, torch.Tensor] = {}
        for idx, blk in enumerate(self.model.blocks):
            x = blk(x)
            if idx in BLOCKS_TO_EXTRACT:
                xn = self.model.norm(x)[:, 1:, :]  # Exclude CLS, apply final LayerNorm
                b = xn.shape[0]
                out[idx] = xn.transpose(1, 2).reshape(b, 384, 32, 32)
        return out


def _align_norm(feat_32: torch.Tensor, grid: tuple[int, int]) -> torch.Tensor:
    f = F.interpolate(feat_32, size=grid, mode="bilinear", align_corners=False)
    return F.normalize(f, p=2, dim=1)


def _get_sel_b(cat: str, scale: int, n_imgs: int) -> tuple[np.ndarray, np.ndarray]:
    b224 = torch.load(ROOT / f"runs/phase6b/banks/{cat}_paired_bank.pt", map_location="cpu", weights_only=False)
    h224, w224 = b224["scales"][scale]["grid"]
    h448, w448 = TARGET_GRIDS[scale]
    idx224 = np.asarray(b224["scales"][scale]["selected_indices"], dtype=np.int64)
    img_idx = idx224 // (h224 * w224)
    rem = idx224 % (h224 * w224)
    y224, x224 = rem // w224, rem % w224
    idx_a = img_idx * (h448 * w448) + (2 * y224) * w448 + (2 * x224)
    sel_b = expand_2x2_nested_indices(idx_a, h448, w448)
    src_all = np.repeat(np.arange(n_imgs, dtype=np.int32), h448 * w448)
    return sel_b, src_all[sel_b]


def _fit_n2_dino_streaming(
    recs_tr: List[Dict[str, Any]],
    tr_b32: torch.Tensor,  # (N_tr, 384, 32, 32) fp16
    grid: tuple[int, int],
    sel_b: np.ndarray,
    bank_src_sids: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, float, float, float, float, torch.Tensor]:
    n_tr = len(recs_tr)
    hs, ws = grid
    p = hs * ws
    # Build 16384 bank directly by sampling only the selected images/patches
    bank_cpu = torch.empty((len(sel_b), 384), dtype=torch.float32)
    img_idx_all = sel_b // p
    patch_idx_all = sel_b % p
    for i in range(n_tr):
        mask_i = img_idx_all == i
        if mask_i.any():
            f = _align_norm(tr_b32[i : i + 1].float().to(device), grid)[0].permute(1, 2, 0).reshape(p, 384)
            bank_cpu[mask_i] = f[torch.from_numpy(patch_idx_all[mask_i]).to(device)].cpu()
    bank_gpu = bank_cpu.to(device)
    del bank_cpu

    with torch.no_grad():
        sim = bank_gpu[:2000] @ bank_gpu.T
        sim.fill_diagonal_(0.0)
        max_sim = sim.max(dim=1).values
        near_dup_frac = float((max_sim >= 0.999).float().mean().item())
        mean_max_sim = float(max_sim.mean().item())

    raw_tr = np.zeros((n_tr, p), dtype=np.float32)
    with torch.no_grad():
        for i, r in enumerate(recs_tr):
            sid_i = str(r["sample_id"])
            valid = torch.from_numpy(bank_src_sids != sid_i).to(device)
            q = _align_norm(tr_b32[i : i + 1].float().to(device), grid)[0].permute(1, 2, 0).reshape(p, 384)
            raw_tr[i] = chunked_min_sq_dist(q, bank_gpu[valid]).cpu().numpy()
    norm_val = float(raw_tr.mean()) + 1e-6
    tr_norm = raw_tr / norm_val
    sorted_tr = np.sort(tr_norm.ravel()).astype(np.float32)
    n_tot = len(sorted_tr)
    idx_ge = np.searchsorted(sorted_tr, tr_norm.ravel(), side="left")
    e_tr = -np.log((1.0 + (n_tot - idx_ge)) / (n_tot + 1.0))
    n2_scale = max(float(e_tr.mean()), 1e-6)
    return sorted_tr, n2_scale, norm_val, near_dup_frac, mean_max_sim, bank_gpu


def _fit_n2_on_bank(
    recs_tr: List[Dict[str, Any]],
    q_feats_cpu: torch.Tensor,  # (N_tr, H*W, C) fp16
    bank_gpu: torch.Tensor,     # (16384, C) fp32
    bank_src_sids: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, float, float]:
    n_tr = len(recs_tr)
    p = q_feats_cpu.shape[1]
    raw_tr = np.zeros((n_tr, p), dtype=np.float32)
    with torch.no_grad():
        for i, r in enumerate(recs_tr):
            sid_i = str(r["sample_id"])
            valid = torch.from_numpy(bank_src_sids != sid_i).to(device)
            q = q_feats_cpu[i].float().to(device)
            raw_tr[i] = chunked_min_sq_dist(q, bank_gpu[valid]).cpu().numpy()
    norm_val = float(raw_tr.mean()) + 1e-6
    tr_norm = raw_tr / norm_val
    sorted_tr = np.sort(tr_norm.ravel()).astype(np.float32)
    n_tot = len(sorted_tr)
    idx_ge = np.searchsorted(sorted_tr, tr_norm.ravel(), side="left")
    e_tr = -np.log((1.0 + (n_tot - idx_ge)) / (n_tot + 1.0))
    n2_scale = max(float(e_tr.mean()), 1e-6)
    return sorted_tr, n2_scale, norm_val


def _n2_apply(arr: np.ndarray, sorted_tr: np.ndarray, n2_scale: float) -> np.ndarray:
    flat = arr.ravel()
    n_tot = len(sorted_tr)
    idx_ge = np.searchsorted(sorted_tr, flat, side="left")
    ev = -np.log((1.0 + (n_tot - idx_ge)) / (n_tot + 1.0)) / n2_scale
    return ev.reshape(arr.shape).astype(np.float32)


def process_category(
    cat: str,
    dino: MultiBlockDINOv2,
    cnn_s0_extractor: nn.Module,
    train_samples: List[Dict[str, Any]],
    calib_samples: List[Dict[str, Any]],
    test_samples: List[Dict[str, Any]],
    device: torch.device,
    profile_only: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    tf448 = PairedTransform(profile="test", image_size=448)
    recs_tr = sorted(train_samples, key=lambda x: str(x["sample_id"]))
    recs_cal = sorted(calib_samples, key=lambda x: str(x["sample_id"]))
    recs_test = sorted(test_samples, key=lambda x: str(x["sample_id"]))
    n_tr = len(recs_tr)

    # Pairs of (name, scale_idx, block_idx) to compute (block 11 @ scale 2 is reused from 8E!)
    configs = [
        ("b11_s0", 0, 11),
        ("b11_s1", 1, 11),
        ("b11_s3", 3, 11),
        ("b3_s0", 0, 3),
        ("b6_s1", 1, 6),
        ("b9_s3", 3, 9),
    ]

    # 1. Extract train_nominal 32x32 features for blocks 3,6,9,11 + CNN scale 0
    tr_b32 = {b: torch.empty((n_tr, 384, 32, 32), dtype=torch.float16) for b in BLOCKS_TO_EXTRACT}
    tr_cnn0 = torch.empty((n_tr, 112 * 112, 256), dtype=torch.float16)
    with torch.no_grad():
        for i, r in enumerate(recs_tr):
            img = tf448(Image.open(AD1_DIR / r["image_path"]).convert("RGB"), None)[0].unsqueeze(0).to(device)
            blks = dino.forward_blocks(img)
            for b in BLOCKS_TO_EXTRACT:
                tr_b32[b][i] = blks[b][0].half().cpu()
            c0 = cnn_s0_extractor(img)[0][0].permute(1, 2, 0).reshape(112 * 112, 256).half().cpu()
            tr_cnn0[i] = c0

    # Verify block 11 parity against Phase 8E norm_dino on screw
    # Build banks, audit near-duplicates, fit N2, and extract calib & test N2 maps (stored as float32 at target grid)
    out_cal: Dict[str, np.ndarray] = {}
    out_test: Dict[str, np.ndarray] = {}
    bank_audit: Dict[str, Any] = {}

    # Pre-extract calib & test 32x32 DINO blocks + CNN s0
    def _extract_split_raw(recs: List[Dict[str, Any]]):
        n_s = len(recs)
        b32 = {b: torch.empty((n_s, 384, 32, 32), dtype=torch.float16) for b in BLOCKS_TO_EXTRACT}
        c0 = torch.empty((n_s, 112 * 112, 256), dtype=torch.float16)
        with torch.no_grad():
            for i, r in enumerate(recs):
                img = tf448(Image.open(AD1_DIR / r["image_path"]).convert("RGB"), None)[0].unsqueeze(0).to(device)
                blks = dino.forward_blocks(img)
                for b in BLOCKS_TO_EXTRACT:
                    b32[b][i] = blks[b][0].half().cpu()
                c0[i] = cnn_s0_extractor(img)[0][0].permute(1, 2, 0).reshape(112 * 112, 256).half().cpu()
        return b32, c0

    if not profile_only:
        cal_b32, cal_cnn0 = _extract_split_raw(recs_cal)
        test_b32, test_cnn0 = _extract_split_raw(recs_test)

    for name, s_idx, b_idx in configs:
        hs, ws = TARGET_GRIDS[s_idx]
        sel_b, src_idx = _get_sel_b(cat, s_idx, n_tr)
        bank_src_sids = np.array([str(recs_tr[idx]["sample_id"]) for idx in src_idx])
        sorted_tr, n2_sc, norm_v, near_dup_frac, mean_max_sim, bank_gpu = _fit_n2_dino_streaming(
            recs_tr, tr_b32[b_idx], (hs, ws), sel_b, bank_src_sids, device
        )
        bank_audit[name] = {
            "grid": [hs, ws], "bank_patches": int(len(sel_b)),
            "near_dup_ge_0_999_frac": round(near_dup_frac, 4),
            "mean_nearest_cos_sim": round(mean_max_sim, 4),
            "norm_val": norm_v, "n2_scale": n2_sc,
        }
        if not profile_only:
            for split_lbl, b32_s, out_dict in [("cal", cal_b32, out_cal), ("test", test_b32, out_test)]:
                ns = len(b32_s[b_idx])
                raw_s = np.zeros((ns, hs, ws), dtype=np.float32)
                with torch.no_grad():
                    for i in range(ns):
                        q = _align_norm(b32_s[b_idx][i : i + 1].float().to(device), (hs, ws))[0].permute(1, 2, 0).reshape(hs * ws, 384)
                        raw_s[i] = (chunked_min_sq_dist(q, bank_gpu) / norm_v).view(hs, ws).cpu().numpy()
                out_dict[name] = _n2_apply(raw_s, sorted_tr, n2_sc)
        del bank_gpu
        torch.cuda.empty_cache()

    # Also fit N2 on ResNet-50 scale 0 (112x112) using cached Phase 8B bank
    b8 = torch.load(BANKS_8B / f"{cat}_bank.pt", map_location="cpu", weights_only=False)
    sc0 = b8["scales"][0]
    cb0 = sc0["cnn_bank"].to(device)
    sb0 = sc0["source_img_idx"].numpy()
    bank_src_sids_c0 = np.array([str(recs_tr[idx]["sample_id"]) for idx in sb0])
    sorted_tr_c0, n2_sc_c0, norm_c0 = _fit_n2_on_bank(recs_tr, tr_cnn0, cb0, bank_src_sids_c0, device)
    bank_audit["cnn_s0"] = {"grid": [112, 112], "bank_patches": int(len(sb0)), "norm_val": norm_c0, "n2_scale": n2_sc_c0}
    if not profile_only:
        for split_lbl, c0_s, out_dict in [("cal", cal_cnn0, out_cal), ("test", test_cnn0, out_test)]:
            ns = len(c0_s)
            raw_s = np.zeros((ns, 112, 112), dtype=np.float32)
            with torch.no_grad():
                for i in range(ns):
                    q = c0_s[i].float().to(device)
                    raw_s[i] = (chunked_min_sq_dist(q, cb0) / norm_c0).view(112, 112).cpu().numpy()
            out_dict["cnn_s0"] = _n2_apply(raw_s, sorted_tr_c0, n2_sc_c0)
    del cb0, b8, tr_b32, tr_cnn0
    torch.cuda.empty_cache()

    dt = time.perf_counter() - t0
    vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    if profile_only:
        return {
            "category": cat, "n_train": n_tr, "elapsed_s": round(dt, 2),
            "peak_vram_mb": round(vram_mb, 2), "peak_rss_mb": round(rss_mb, 2),
            "bank_audit": bank_audit,
        }

    cat_dir = RUNS_8G / "cache" / cat
    cat_dir.mkdir(parents=True, exist_ok=True)
    np.savez(cat_dir / "cal_n2_maps.npz", **out_cal)
    np.savez(cat_dir / "test_n2_maps.npz", **out_test)
    return {
        "category": cat, "elapsed_s": round(dt, 2),
        "peak_vram_mb": round(vram_mb, 2), "peak_rss_mb": round(rss_mb, 2),
        "bank_audit": bank_audit,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile-only", action="store_true")
    ap.add_argument("--run-all", action="store_true")
    args = ap.parse_args()

    DOCS_8G.mkdir(parents=True, exist_ok=True)
    RUNS_8G.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dino = MultiBlockDINOv2().to(device)
    from model.backbones.cnn_backbone import CNNBackbone
    cnn_s0 = CNNBackbone("resnet50", pretrained=True, out_indices=(1,)).to(device)
    cnn_s0.eval()

    p1 = json.loads((ROOT / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text())
    splits: Dict[str, Dict[str, List[Dict[str, Any]]]] = {c: defaultdict(list) for c in CATS}
    for s in p1["samples"]:
        if s["category"] in CATS:
            splits[s["category"]][s["experimental_split"]].append(s)

    if args.profile_only:
        res = process_category("screw", dino, cnn_s0, splits["screw"]["train_nominal"], splits["screw"]["calib_nominal"], splits["screw"]["test_final"], device, profile_only=True)
        res["projected_5cat_gpu_min"] = round(res["elapsed_s"] * (1858 / 256) / 60.0, 2)
        (DOCS_8G / "resource_profile.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print("PROFILE COMPLETE:", json.dumps(res, indent=2))
    else:
        inv = []
        for c in CATS:
            r = process_category(c, dino, cnn_s0, splits[c]["train_nominal"], splits[c]["calib_nominal"], splits[c]["test_final"], device, profile_only=False)
            inv.append(r)
            print(f"DONE {c}: elapsed={r['elapsed_s']}s vram={r['peak_vram_mb']}MB rss={r['peak_rss_mb']}MB", flush=True)
        (DOCS_8G / "bank_coverage_audit.json").write_text(json.dumps(inv, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

