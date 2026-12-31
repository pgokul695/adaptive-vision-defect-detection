"""Phase 8H: Spatially adaptive scale-0 CNN-DINOv2 fusion training, dev screen, and 9-arm evaluation."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import resource
import time
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.backbones.cnn_backbone import CNNBackbone
from model.data.transforms import PairedTransform
from model.stage2.aupro_bounded import compute_bounded_aupro
from model.stage2.phase6e_density_study import chunked_min_sq_dist
from model.stage2.phase8b2_bounded_metrics import compute_exact_bounded_pixel_ap_auroc
from model.stage2.phase8g_extract import MultiBlockDINOv2, _align_norm, _get_sel_b

ROOT = Path(__file__).resolve().parents[2]
AD1_DIR = ROOT / "mvtec_anomaly_detection"
BANKS_8B = ROOT / "runs/phase8b/banks_cache"
CACHE_8E = ROOT / "runs/phase8e/cache"
CACHE_8G = ROOT / "runs/phase8g/cache"
PRED_8B = ROOT / "runs/phase8b/predictions"
RUNS_8H = ROOT / "runs/phase8h"
DOCS_8H = ROOT / "docs/phase8h"

CATS = ["screw", "cable", "grid", "capsule", "wood"]
TARGET_GRIDS = [(112, 112), (56, 56), (28, 28), (14, 14)]


def _make_synthetic_image_and_mask(
    img_pil: Image.Image, rng: np.random.Generator, kind: str
) -> Tuple[Image.Image, np.ndarray]:
    """Deterministic CutPaste-style thin scar or medium patch on 448x448."""
    arr = np.array(img_pil.resize((448, 448), Image.BILINEAR), dtype=np.uint8)
    mask = np.zeros((448, 448), dtype=np.uint8)
    if kind == "thin_scar":
        w = int(rng.integers(2, 5))
        l = int(rng.integers(18, 46))
        y0 = int(rng.integers(48, 400 - l))
        x0 = int(rng.integers(48, 400 - w))
        sy = int(rng.integers(48, 400 - l))
        sx = int(rng.integers(48, 400 - w))
        patch = arr[sy : sy + l, sx : sx + w].copy()
        patch = np.clip(patch.astype(np.int16) + rng.integers(-60, 60), 0, 255).astype(np.uint8)
        arr[y0 : y0 + l, x0 : x0 + w] = patch
        mask[y0 : y0 + l, x0 : x0 + w] = 1
    else:
        h = w = int(rng.integers(18, 42))
        y0 = int(rng.integers(48, 400 - h))
        x0 = int(rng.integers(48, 400 - w))
        sy = int(rng.integers(48, 400 - h))
        sx = int(rng.integers(48, 400 - w))
        patch = arr[sy : sy + h, sx : sx + w].copy()
        patch = np.rot90(patch, k=int(rng.integers(1, 4)))
        arr[y0 : y0 + h, x0 : x0 + w] = patch
        mask[y0 : y0 + h, x0 : x0 + w] = 1
    return Image.fromarray(arr), mask


def _n2_apply(arr: np.ndarray, sorted_tr: np.ndarray, n2_scale: float) -> np.ndarray:
    flat = arr.ravel()
    n_tot = len(sorted_tr)
    idx_ge = np.searchsorted(sorted_tr, flat, side="left")
    ev = -np.log((1.0 + (n_tot - idx_ge)) / (n_tot + 1.0)) / n2_scale
    return ev.reshape(arr.shape).astype(np.float32)


def extract_train_streams(
    cat: str,
    dino: MultiBlockDINOv2,
    cnn_s0: CNNBackbone,
    train_samples: List[Dict[str, Any]],
    device: torch.device,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    tf448 = PairedTransform(profile="test", image_size=448)
    recs = sorted(train_samples, key=lambda x: str(x["sample_id"]))
    n_tr = len(recs)
    rng = np.random.Generator(np.random.PCG64(42))

    # Build source-disjoint 80/20 split
    perm = rng.permutation(n_tr)
    n_fit = int(0.8 * n_tr)
    is_dev = np.zeros(n_tr, dtype=np.uint8)
    is_dev[perm[n_fit:]] = 1

    # Extract clean & synthetic (1 thin_scar or 1 medium_patch per image) 32x32 DINO blocks & CNN s0
    clean_b32 = {b: torch.empty((n_tr, 384, 32, 32), dtype=torch.float16) for b in [3, 6, 9, 11]}
    syn_b32 = {b: torch.empty((n_tr, 384, 32, 32), dtype=torch.float16) for b in [3, 6, 9, 11]}
    clean_c0 = torch.empty((n_tr, 112 * 112, 256), dtype=torch.float16)
    syn_c0 = torch.empty((n_tr, 112 * 112, 256), dtype=torch.float16)
    syn_masks_112 = np.zeros((n_tr, 112, 112), dtype=np.uint8)
    syn_kinds = []

    with torch.no_grad():
        for i, r in enumerate(recs):
            pil = Image.open(AD1_DIR / r["image_path"]).convert("RGB")
            img_c = tf448(pil, None)[0].unsqueeze(0).to(device)
            blks_c = dino.forward_blocks(img_c)
            for b in [3, 6, 9, 11]:
                clean_b32[b][i] = blks_c[b][0].half().cpu()
            clean_c0[i] = cnn_s0(img_c)[0][0].permute(1, 2, 0).reshape(112 * 112, 256).half().cpu()

            kind = "thin_scar" if (i % 2 == 0) else "medium_patch"
            syn_kinds.append(kind)
            pil_s, m448 = _make_synthetic_image_and_mask(pil, rng, kind)
            syn_masks_112[i] = (cv2.resize(m448.astype(np.float32), (112, 112), interpolation=cv2.INTER_AREA) > 0.0).astype(np.uint8)
            img_s = tf448(pil_s, None)[0].unsqueeze(0).to(device)
            blks_s = dino.forward_blocks(img_s)
            for b in [3, 6, 9, 11]:
                syn_b32[b][i] = blks_s[b][0].half().cpu()
            syn_c0[i] = cnn_s0(img_s)[0][0].permute(1, 2, 0).reshape(112 * 112, 256).half().cpu()

    # Compute N2 maps using self-match-excluded banks
    out_clean: Dict[str, np.ndarray] = {}
    out_syn: Dict[str, np.ndarray] = {}

    for name, s_idx, b_idx in [("b3_s0", 0, 3), ("b6_s1", 1, 6), ("b11_s2", 2, 11), ("b9_s3", 3, 9)]:
        hs, ws = TARGET_GRIDS[s_idx]
        p = hs * ws
        sel_b, src_idx = _get_sel_b(cat, s_idx, n_tr)
        bank_src_sids = np.array([str(recs[idx]["sample_id"]) for idx in src_idx])
        bank_cpu = torch.empty((len(sel_b), 384), dtype=torch.float32)
        img_idx_all, patch_idx_all = sel_b // p, sel_b % p
        for i in range(n_tr):
            mk = img_idx_all == i
            if mk.any():
                f = _align_norm(clean_b32[b_idx][i : i + 1].float().to(device), (hs, ws))[0].permute(1, 2, 0).reshape(p, 384)
                bank_cpu[mk] = f[torch.from_numpy(patch_idx_all[mk]).to(device)].cpu()
        bank_gpu = bank_cpu.to(device)
        del bank_cpu

        raw_c = np.zeros((n_tr, hs, ws), dtype=np.float32)
        raw_s = np.zeros((n_tr, hs, ws), dtype=np.float32)
        with torch.no_grad():
            for i, r in enumerate(recs):
                valid = torch.from_numpy(bank_src_sids != str(r["sample_id"])).to(device)
                qc = _align_norm(clean_b32[b_idx][i : i + 1].float().to(device), (hs, ws))[0].permute(1, 2, 0).reshape(p, 384)
                qs = _align_norm(syn_b32[b_idx][i : i + 1].float().to(device), (hs, ws))[0].permute(1, 2, 0).reshape(p, 384)
                raw_c[i] = chunked_min_sq_dist(qc, bank_gpu[valid]).view(hs, ws).cpu().numpy()
                raw_s[i] = chunked_min_sq_dist(qs, bank_gpu[valid]).view(hs, ws).cpu().numpy()
        norm_v = float(raw_c.mean()) + 1e-6
        rc_n, rs_n = raw_c / norm_v, raw_s / norm_v
        sorted_tr = np.sort(rc_n.ravel()).astype(np.float32)
        n_tot = len(sorted_tr)
        e_tr = -np.log((1.0 + (n_tot - np.searchsorted(sorted_tr, rc_n.ravel(), side="left"))) / (n_tot + 1.0))
        n2_sc = max(float(e_tr.mean()), 1e-6)
        out_clean[name] = _n2_apply(rc_n, sorted_tr, n2_sc)
        out_syn[name] = _n2_apply(rs_n, sorted_tr, n2_sc)
        del bank_gpu
        torch.cuda.empty_cache()

    # CNN scale 0 (112x112)
    b8 = torch.load(BANKS_8B / f"{cat}_bank.pt", map_location="cpu", weights_only=False)
    cb0 = b8["scales"][0]["cnn_bank"].to(device)
    sb0 = b8["scales"][0]["source_img_idx"].numpy()
    bank_src_sids_c0 = np.array([str(recs[idx]["sample_id"]) for idx in sb0])
    raw_c0 = np.zeros((n_tr, 112, 112), dtype=np.float32)
    raw_s0 = np.zeros((n_tr, 112, 112), dtype=np.float32)
    with torch.no_grad():
        for i, r in enumerate(recs):
            valid = torch.from_numpy(bank_src_sids_c0 != str(r["sample_id"])).to(device)
            raw_c0[i] = chunked_min_sq_dist(clean_c0[i].float().to(device), cb0[valid]).view(112, 112).cpu().numpy()
            raw_s0[i] = chunked_min_sq_dist(syn_c0[i].float().to(device), cb0[valid]).view(112, 112).cpu().numpy()
    norm_c0 = float(raw_c0.mean()) + 1e-6
    rc0_n, rs0_n = raw_c0 / norm_c0, raw_s0 / norm_c0
    sorted_c0 = np.sort(rc0_n.ravel()).astype(np.float32)
    e_c0 = -np.log((1.0 + (len(sorted_c0) - np.searchsorted(sorted_c0, rc0_n.ravel(), side="left"))) / (len(sorted_c0) + 1.0))
    n2_c0 = max(float(e_c0.mean()), 1e-6)
    out_clean["cnn_s0"] = _n2_apply(rc0_n, sorted_c0, n2_c0)
    out_syn["cnn_s0"] = _n2_apply(rs0_n, sorted_c0, n2_c0)
    del cb0, b8, clean_b32, syn_b32, clean_c0, syn_c0
    torch.cuda.empty_cache()

    cat_dir = RUNS_8H / "cache" / cat
    cat_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        cat_dir / "train_streams.npz",
        is_dev=is_dev,
        syn_masks_112=syn_masks_112,
        clean_cnn_s0=out_clean["cnn_s0"], clean_b3_s0=out_clean["b3_s0"],
        clean_b6_s1=out_clean["b6_s1"], clean_b11_s2=out_clean["b11_s2"], clean_b9_s3=out_clean["b9_s3"],
        syn_cnn_s0=out_syn["cnn_s0"], syn_b3_s0=out_syn["b3_s0"],
        syn_b6_s1=out_syn["b6_s1"], syn_b11_s2=out_syn["b11_s2"], syn_b9_s3=out_syn["b9_s3"],
    )
    dt = time.perf_counter() - t0
    vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    mask_areas_112 = syn_masks_112.sum(axis=(1, 2))
    return {
        "category": cat, "n_train": n_tr, "elapsed_s": round(dt, 2),
        "peak_vram_mb": round(vram_mb, 2), "peak_rss_mb": round(rss_mb, 2),
        "scar_mean_112_px": float(mask_areas_112[0::2].mean()),
        "med_mean_112_px": float(mask_areas_112[1::2].mean()),
    }


class Scale0SpatialGate(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(6, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=1),
        )

    def forward(self, c0: torch.Tensor, d0: torch.Tensor, s1: torch.Tensor, s2: torch.Tensor, s3: torch.Tensor) -> torch.Tensor:
        x = torch.cat([
            torch.log1p(c0).unsqueeze(1),
            torch.log1p(d0).unsqueeze(1),
            (c0 - d0).unsqueeze(1),
            F.interpolate(torch.log1p(s1).unsqueeze(1), size=(112, 112), mode="bilinear", align_corners=False),
            F.interpolate(torch.log1p(s2).unsqueeze(1), size=(112, 112), mode="bilinear", align_corners=False),
            F.interpolate(torch.log1p(s3).unsqueeze(1), size=(112, 112), mode="bilinear", align_corners=False),
        ], dim=1)
        return torch.sigmoid(self.net(x)).squeeze(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile-only", action="store_true")
    ap.add_argument("--extract-train", action="store_true")
    args = ap.parse_args()

    DOCS_8H.mkdir(parents=True, exist_ok=True)
    RUNS_8H.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dino = MultiBlockDINOv2().to(device)
    cnn_s0 = CNNBackbone("resnet50", pretrained=True, out_indices=(1,)).to(device)
    cnn_s0.eval()

    p1 = json.loads((ROOT / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text())
    splits: Dict[str, Dict[str, List[Dict[str, Any]]]] = {c: defaultdict(list) for c in CATS}
    for s in p1["samples"]:
        if s["category"] in CATS:
            splits[s["category"]][s["experimental_split"]].append(s)

    if args.profile_only:
        res = extract_train_streams("screw", dino, cnn_s0, splits["screw"]["train_nominal"], device)
        res["projected_5cat_gpu_min"] = round(res["elapsed_s"] * (1132 / 256) / 60.0, 2)
        (DOCS_8H / "resource_profile.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print("PROFILE COMPLETE:", json.dumps(res, indent=2))
    elif args.extract_train:
        audits = []
        for c in CATS:
            r = extract_train_streams(c, dino, cnn_s0, splits[c]["train_nominal"], device)
            audits.append(r)
            print(f"EXTRACTED {c}: elapsed={r['elapsed_s']}s vram={r['peak_vram_mb']}MB rss={r['peak_rss_mb']}MB", flush=True)
        (DOCS_8H / "synthetic_mask_audit.json").write_text(json.dumps(audits, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
