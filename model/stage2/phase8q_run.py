"""Phase 8Q — Controlled Adaptive Multi-Resolution CNN-DINOv2 Fusion (AD1).

Fuses A_448 (global context) and C_OVERLAP_896 (9-tile fine resolution) at 896x896
using compact (<100k param) image-adaptive (Q5) and spatial (Q6) gates trained ONLY on
source-disjoint rebuilt_fit clean + synthetic streams, keeping A's frozen decisions
(403 TP, 17 FP) completely invariant across all primary arms.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import resource
import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, balanced_accuracy_score
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.backbones.cnn_backbone import CNNBackbone
from model.data.transforms import PairedTransform
from model.stage2.aupro_bounded import compute_bounded_aupro
from model.stage2.phase6e_density_study import chunked_min_sq_dist
from model.stage2.phase8b2_bounded_metrics import compute_exact_bounded_pixel_ap_auroc
from model.stage2.phase8g_extract import MultiBlockDINOv2, _align_norm
from model.stage2.phase8j_run import _n2_apply
from model.stage2.phase8m_run import check_resources, size_tier, topk_mean_score
from model.stage2.phase8o_run import _extract_9_tile_scales, _image_to_9_tiles
from tests.test_phase8n_tiled import seam_mask_896
from tests.test_phase8o_overlap import stitch_9_overlap

ROOT = Path(__file__).resolve().parents[2]
AD1_DIR = ROOT / "mvtec_anomaly_detection"
DOCS_8J = ROOT / "docs/phase8j"
RUNS_8M = ROOT / "runs/phase8m"
RUNS_8O = ROOT / "runs/phase8o"
DOCS_8O = ROOT / "docs/phase8o"
DOCS_8Q = ROOT / "docs/phase8q"
RUNS_8Q = ROOT / "runs/phase8q"
CATS = ["screw", "cable", "grid", "capsule", "wood"]
SYN_FAMILIES = ["thin_scratch", "small_surface", "compact_local", "medium_irregular", "large_structural"]
ALL_11_ARMS = [
    "Q0_GLOBAL", "Q1_FINE", "Q2_EQUAL_STATIC", "Q3_LEARNED_GLOBAL", "Q4_LEARNED_PRODUCT",
    "Q5_ADAPTIVE_IMAGE", "Q6_ADAPTIVE_SPATIAL", "Q6_PRODUCT_MEAN", "Q6_IMAGE_MEAN",
    "Q6_SHUFFLED", "Q6_SPATIAL_PERMUTATION",
]


def build_8ch_gate_input(ma_224: torch.Tensor, mc_224: torch.Tensor) -> torch.Tensor:
    """Build 8-channel label-free evidence tensor from (B, 224, 224) A and C maps."""
    a4 = ma_224.unsqueeze(1)
    c4 = mc_224.unsqueeze(1)
    avg_a = F.avg_pool2d(a4, 5, stride=1, padding=2)
    avg_c = F.avg_pool2d(c4, 5, stride=1, padding=2)
    var_a = F.avg_pool2d(a4 * a4, 3, stride=1, padding=1) - F.avg_pool2d(a4, 3, stride=1, padding=1) ** 2
    var_c = F.avg_pool2d(c4 * c4, 3, stride=1, padding=1) - F.avg_pool2d(c4, 3, stride=1, padding=1) ** 2
    std_a = torch.sqrt(torch.clamp(var_a, min=0.0) + 1e-6)
    std_c = torch.sqrt(torch.clamp(var_c, min=0.0) + 1e-6)
    return torch.cat([
        torch.log1p(torch.clamp(a4, min=0.0)),
        torch.log1p(torch.clamp(c4, min=0.0)),
        c4 - a4,
        torch.abs(c4 - a4),
        a4 - avg_a,
        c4 - avg_c,
        std_a,
        std_c,
    ], dim=1)


class ResolutionSpatialGate(nn.Module):
    """Compact (~6.1k param) spatial resolution gate outputting alpha in (0, 1)."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(8, 24, kernel_size=3, padding=1),
            nn.GroupNorm(4, 24),
            nn.GELU(),
            nn.Conv2d(24, 16, kernel_size=3, padding=1),
            nn.GroupNorm(4, 16),
            nn.GELU(),
        )
        self.head = nn.Conv2d(16, 1, kernel_size=1)

    def forward(self, x8: torch.Tensor) -> torch.Tensor:
        logits = self.head(self.stem(x8)).squeeze(1)
        return torch.sigmoid(torch.clamp(logits, -6.0, 6.0))


class ResolutionImageGate(nn.Module):
    """Matched-capacity image-level resolution gate outputting scalar alpha per image."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(8, 24, kernel_size=3, padding=1),
            nn.GroupNorm(4, 24),
            nn.GELU(),
            nn.Conv2d(24, 16, kernel_size=3, padding=1),
            nn.GroupNorm(4, 16),
            nn.GELU(),
        )
        self.head = nn.Linear(16, 1)

    def forward(self, x8: torch.Tensor) -> torch.Tensor:
        pooled = F.adaptive_avg_pool2d(self.stem(x8), 1).flatten(1)
        logits = self.head(pooled).view(-1, 1, 1)
        return torch.sigmoid(torch.clamp(logits, -6.0, 6.0))


def fuse_maps(ma_896: torch.Tensor, mc_896: torch.Tensor, alpha_224: torch.Tensor) -> torch.Tensor:
    if alpha_224.shape[-2:] != ma_896.shape[-2:]:
        a_up = F.interpolate(alpha_224.unsqueeze(1), size=ma_896.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)
    else:
        a_up = alpha_224
    return (1.0 - a_up) * ma_896 + a_up * mc_896


def spatial_permute_deterministic(alpha_224: np.ndarray, sample_id: str) -> np.ndarray:
    seed = int(hashlib.sha256(sample_id.encode("utf-8")).hexdigest()[:8], 16) ^ 8842
    rng = np.random.Generator(np.random.PCG64(seed))
    perm = rng.permutation(alpha_224.size)
    return alpha_224.ravel()[perm].reshape(alpha_224.shape)


def _make_synthetic_896(img_pil: Image.Image, rng: np.random.Generator, family: str) -> tuple[Image.Image, np.ndarray]:
    arr = np.array(img_pil.resize((896, 896), Image.BILINEAR), dtype=np.uint8)
    mask = np.zeros((896, 896), dtype=np.uint8)
    if family == "thin_scratch":
        w = int(rng.integers(2, 5))
        l = int(rng.integers(24, 72))
        y0, x0 = int(rng.integers(64, 832 - l)), int(rng.integers(64, 832 - w))
        sy, sx = int(rng.integers(64, 832 - l)), int(rng.integers(64, 832 - w))
        p = np.clip(arr[sy:sy+l, sx:sx+w].astype(np.int16) + rng.integers(-65, 65), 0, 255).astype(np.uint8)
        arr[y0:y0+l, x0:x0+w] = p; mask[y0:y0+l, x0:x0+w] = 1
    elif family == "small_surface":
        h = w = int(rng.integers(8, 17))
        y0, x0 = int(rng.integers(64, 832 - h)), int(rng.integers(64, 832 - w))
        delta = int(rng.choice([-1, 1]) * rng.integers(20, 45))
        arr[y0:y0+h, x0:x0+w] = np.clip(arr[y0:y0+h, x0:x0+w].astype(np.int16) + delta, 0, 255).astype(np.uint8)
        mask[y0:y0+h, x0:x0+w] = 1
    elif family == "compact_local":
        h = w = int(rng.integers(14, 26))
        y0, x0 = int(rng.integers(64, 832 - h)), int(rng.integers(64, 832 - w))
        sy, sx = int(rng.integers(64, 832 - h)), int(rng.integers(64, 832 - w))
        arr[y0:y0+h, x0:x0+w] = np.rot90(arr[sy:sy+h, sx:sx+w], k=int(rng.integers(1, 4)))
        mask[y0:y0+h, x0:x0+w] = 1
    elif family == "medium_irregular":
        h, w = int(rng.integers(28, 64)), int(rng.integers(28, 64))
        y0, x0 = int(rng.integers(64, 832 - h)), int(rng.integers(64, 832 - w))
        sy, sx = int(rng.integers(64, 832 - h)), int(rng.integers(64, 832 - w))
        arr[y0:y0+h, x0:x0+w] = np.flip(arr[sy:sy+h, sx:sx+w], axis=int(rng.integers(0, 2)))
        mask[y0:y0+h, x0:x0+w] = 1
    else:  # large_structural
        h = w = int(rng.integers(64, 128))
        y0, x0 = int(rng.integers(64, 832 - h)), int(rng.integers(64, 832 - w))
        sy, sx = int(rng.integers(64, 832 - h)), int(rng.integers(64, 832 - w))
        arr[y0:y0+h, x0:x0+w] = np.flip(arr[sy:sy+h, sx:sx+w], axis=int(rng.integers(0, 2)))
        mask[y0:y0+h, x0:x0+w] = 1
    return Image.fromarray(arr), mask


def extract_category_streams(
    cat: str,
    dino: MultiBlockDINOv2,
    cnn_s0: CNNBackbone,
    inv_cat: dict[str, Any],
    manifest_by_sid: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    stream_dir = RUNS_8Q / "streams" / cat
    done_p = stream_dir / "done.json"
    if done_p.exists() and (stream_dir / "train_streams.npz").exists():
        return json.loads(done_p.read_text(encoding="utf-8"))

    check_resources()
    t0 = time.perf_counter()
    fit_sids = inv_cat["rebuilt_fit_ids"]
    n_fit = len(fit_sids)
    tf448 = PairedTransform(profile="test", image_size=448)

    # 1. Reconstruct A's exact 16,384 banks & N2 on rebuilt_fit (matching phase8m_run)
    scale_specs = [("s0_cnn", (112, 112), 256, None), ("s1_b6", (56, 56), 384, 6), ("s2_b11", (28, 28), 384, 11), ("s3_b9", (14, 14), 384, 9)]
    tr_c0 = torch.empty((n_fit, 112 * 112, 256), dtype=torch.float16)
    tr_b = {b: torch.empty((n_fit, 384, 32, 32), dtype=torch.float16) for b in [6, 11, 9]}
    with torch.no_grad():
        for i, sid in enumerate(fit_sids):
            img = tf448(Image.open(AD1_DIR / manifest_by_sid[sid]["image_path"]).convert("RGB"), None)[0].unsqueeze(0).to(device)
            tr_c0[i] = cnn_s0(img)[0][0].permute(1, 2, 0).reshape(112 * 112, 256).half().cpu()
            blks = dino.forward_blocks(img)
            for b in [6, 11, 9]:
                tr_b[b][i] = blks[b][0].half().cpu()

    rng_a = np.random.Generator(np.random.PCG64(42))
    a_banks, a_src_sids, a_n2 = {}, {}, {}
    for sname, grid, dim, blk in scale_specs:
        hs, ws = grid; p = hs * ws
        sel = np.sort(rng_a.choice(n_fit * p, size=min(16384, n_fit * p), replace=False))
        img_idx, patch_idx = sel // p, sel % p
        a_src_sids[sname] = np.array([fit_sids[idx] for idx in img_idx])
        bank_cpu = torch.empty((len(sel), dim), dtype=torch.float32)
        for i in range(n_fit):
            mk = img_idx == i
            if mk.any():
                f = tr_c0[i].float().to(device) if blk is None else _align_norm(tr_b[blk][i:i+1].float().to(device), grid)[0].permute(1, 2, 0).reshape(p, dim)
                bank_cpu[mk] = f[torch.from_numpy(patch_idx[mk]).to(device)].cpu()
        bg = bank_cpu.to(device)
        raw_tr = np.zeros((n_fit, p), dtype=np.float32)
        with torch.no_grad():
            for i, sid in enumerate(fit_sids):
                valid = torch.from_numpy(a_src_sids[sname] != sid).to(device)
                q = tr_c0[i].float().to(device) if blk is None else _align_norm(tr_b[blk][i:i+1].float().to(device), grid)[0].permute(1, 2, 0).reshape(p, dim)
                raw_tr[i] = chunked_min_sq_dist(q, bg[valid]).cpu().numpy()
        norm_v = float(raw_tr.mean()) + 1e-6
        tr_n = raw_tr / norm_v
        s_tr = np.sort(tr_n.ravel()).astype(np.float32)
        n_tot = len(s_tr)
        e_tr = -np.log((1.0 + (n_tot - np.searchsorted(s_tr, tr_n.ravel(), side="left"))) / (n_tot + 1.0))
        a_banks[sname] = bg
        a_n2[sname] = (norm_v, s_tr, max(float(e_tr.mean()), 1e-6))
    del tr_c0, tr_b

    # 2. Load C's archived FP32 banks & N2 normalizers (from Phase 8O)
    zb = np.load(RUNS_8O / "banks" / cat / "banks_fp32.npz", allow_pickle=False)
    zn = np.load(RUNS_8O / "banks" / cat / "n2_params.npz", allow_pickle=False)
    c_banks = {s: torch.from_numpy(zb[f"{s}_bank"]).to(device) for s, _, _, _ in scale_specs}
    c_src_idx = {s: zb[f"{s}_src_img_idx"] for s, _, _, _ in scale_specs}
    c_n2 = {s: (float(zn[f"{s}_norm_v"][0]), zn[f"{s}_sorted_tr"], float(zn[f"{s}_n2_sc"][0])) for s, _, _, _ in scale_specs}
    zb.close(); zn.close()

    # 3. Source-disjoint 80/20 split BEFORE synthetic generation
    sorted_by_hash = sorted(fit_sids, key=lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest())
    dev_set = set(sorted_by_hash[: max(1, int(0.2 * n_fit))])
    is_dev = np.array([sid in dev_set for sid in fit_sids], dtype=bool)

    clean_a = np.empty((n_fit, 224, 224), dtype=np.float16)
    clean_c = np.empty((n_fit, 224, 224), dtype=np.float16)
    syn_a = np.empty((n_fit, 224, 224), dtype=np.float16)
    syn_c = np.empty((n_fit, 224, 224), dtype=np.float16)
    syn_masks = np.empty((n_fit, 224, 224), dtype=np.uint8)
    syn_fams = []

    rng_syn = np.random.Generator(np.random.PCG64(42 + sum(ord(ch) for ch in cat)))
    with torch.no_grad():
        for i, sid in enumerate(fit_sids):
            img_pil = Image.open(AD1_DIR / manifest_by_sid[sid]["image_path"]).convert("RGB")
            fam = SYN_FAMILIES[i % len(SYN_FAMILIES)]
            syn_fams.append(fam)
            syn_pil, syn_mask_896 = _make_synthetic_896(img_pil, rng_syn, fam)
            syn_masks[i] = cv2.resize(syn_mask_896, (224, 224), interpolation=cv2.INTER_NEAREST)

            for pil_in, out_a_arr, out_c_arr in [(img_pil, clean_a, clean_c), (syn_pil, syn_a, syn_c)]:
                # A map (LOSO)
                ta = tf448(pil_in, None)[0].unsqueeze(0).to(device)
                c0_a = cnn_s0(ta)[0][0].permute(1, 2, 0).reshape(112 * 112, 256)
                bl_a = dino.forward_blocks(ta)
                fa = {
                    "s0_cnn": c0_a,
                    "s1_b6": _align_norm(bl_a[6], (56, 56))[0].permute(1, 2, 0).reshape(56 * 56, 384),
                    "s2_b11": _align_norm(bl_a[11], (28, 28))[0].permute(1, 2, 0).reshape(28 * 28, 384),
                    "s3_b9": _align_norm(bl_a[9], (14, 14))[0].permute(1, 2, 0).reshape(14 * 14, 384),
                }
                ma_448 = np.zeros((448, 448), dtype=np.float32)
                for sname, (hs, ws), _, _ in scale_specs:
                    valid = torch.from_numpy(a_src_sids[sname] != sid).to(device)
                    nv, str_a, n2s = a_n2[sname]
                    dn = (chunked_min_sq_dist(fa[sname], a_banks[sname][valid]) / nv).view(hs, ws).cpu().numpy()
                    ma_448 += 0.25 * cv2.resize(_n2_apply(dn, str_a, n2s), (448, 448), interpolation=cv2.INTER_LINEAR)
                out_a_arr[i] = cv2.resize(ma_448, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float16)

                # C map (LOSO: exclude all 9 tiles of source i; batch all 9 tiles per scale!)
                # Save PIL to temp? No, _image_to_9_tiles takes Path or we pass PIL directly:
                rgb_896 = pil_in.convert("RGB").resize((896, 896), Image.BILINEAR)
                arr_896 = np.asarray(rgb_896, dtype=np.uint8)
                from model.stage2.phase8o_run import _NORM_TF, ORIGINS
                tc = torch.stack([_NORM_TF(Image.fromarray(arr_896[oy:oy+448, ox:ox+448])) for oy in ORIGINS for ox in ORIGINS], dim=0).to(device)
                fc = _extract_9_tile_scales(tc, cnn_s0, dino)
                tile_maps = [np.zeros((448, 448), dtype=np.float32) for _ in range(9)]
                for sname, (hs, ws), _, _ in scale_specs:
                    valid = torch.from_numpy(c_src_idx[sname] != i).to(device)
                    nv, str_c, n2s = c_n2[sname]
                    q_all = fc[sname].reshape(9 * hs * ws, -1)
                    d_all = (chunked_min_sq_dist(q_all, c_banks[sname][valid]) / nv).view(9, hs, ws).cpu().numpy()
                    for ti in range(9):
                        tile_maps[ti] += 0.25 * cv2.resize(_n2_apply(d_all[ti], str_c, n2s), (448, 448), interpolation=cv2.INTER_LINEAR)
                mc_896 = stitch_9_overlap(tile_maps)
                out_c_arr[i] = cv2.resize(mc_896, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float16)

    stream_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        stream_dir / "train_streams.npz",
        sample_ids=np.array(fit_sids), is_dev=is_dev, syn_families=np.array(syn_fams),
        clean_a=clean_a, clean_c=clean_c, syn_a=syn_a, syn_c=syn_c, syn_masks=syn_masks,
    )
    del a_banks, c_banks
    gc.collect(); torch.cuda.empty_cache()

    res = check_resources()
    summary = {
        "category": cat, "n_fit": n_fit, "n_train": int((~is_dev).sum()), "n_dev": int(is_dev.sum()),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "rss_gib": round(res["rss_bytes"] / (1024 ** 3), 3),
        "clean_a_mean": float(clean_a.mean()), "clean_c_mean": float(clean_c.mean()),
    }
    done_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _rel_loss(alpha: torch.Tensor, ma: torch.Tensor, mc: torch.Tensor, mask: torch.Tensor, is_syn: torch.Tensor) -> torch.Tensor:
    mf = (1.0 - alpha) * ma + alpha * mc
    diff = (mc - ma).detach()
    target = torch.sigmoid(2.0 * diff)
    mask_f = mask.float() * is_syn.view(-1, 1, 1)
    rel = ((alpha - target) ** 2 * mask_f).sum() / (mask_f.sum() + 1e-6)
    bg = (mf * (1.0 - mask_f)).mean()
    df = (F.relu(3.0 - mf) * mask_f).sum() / (mask_f.sum() + 1e-6)
    reg = 0.05 * ((alpha.mean() - 0.5) ** 2)
    return rel + 0.25 * bg + 0.30 * df + reg


def train_and_dev_screen(device: torch.device) -> dict[str, Any]:
    DOCS_8Q.mkdir(parents=True, exist_ok=True)
    ckpt_dir = RUNS_8Q / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    np.random.seed(42)

    train_items, dev_items = [], []
    for c_idx, cat in enumerate(CATS):
        z = np.load(RUNS_8Q / "streams" / cat / "train_streams.npz", allow_pickle=False)
        is_dev = z["is_dev"].astype(bool)
        for prefix, is_syn in [("clean", 0.0), ("syn", 1.0)]:
            ma = z[f"{prefix}_a"].astype(np.float32)
            mc = z[f"{prefix}_c"].astype(np.float32)
            mk = z["syn_masks"] if is_syn > 0.5 else np.zeros_like(ma, dtype=np.uint8)
            fams = z["syn_families"]
            sids = z["sample_ids"]
            for i in range(len(ma)):
                item = (ma[i], mc[i], mk[i], c_idx, is_syn, str(fams[i]), str(sids[i]))
                (dev_items if is_dev[i] else train_items).append(item)
        z.close()

    def _collate(items):
        return (
            torch.from_numpy(np.stack([x[0] for x in items])),
            torch.from_numpy(np.stack([x[1] for x in items])),
            torch.from_numpy(np.stack([x[2] for x in items])),
            torch.tensor([x[3] for x in items], dtype=torch.long),
            torch.tensor([x[4] for x in items], dtype=torch.float32),
        )

    tr_ma, tr_mc, tr_mk, tr_ct, tr_sy = _collate(train_items)
    dv_ma, dv_mc, dv_mk, dv_ct, dv_sy = _collate(dev_items)

    q3_logit = nn.Parameter(torch.tensor(0.0, device=device))
    q4_logits = nn.Parameter(torch.zeros(len(CATS), device=device))
    q5_gate = ResolutionImageGate().to(device)
    q6_gate = ResolutionSpatialGate().to(device)

    opt_3 = torch.optim.AdamW([q3_logit], lr=5e-2)
    opt_4 = torch.optim.AdamW([q4_logits], lr=5e-2)
    opt_5 = torch.optim.AdamW(q5_gate.parameters(), lr=1e-3, weight_decay=1e-4)
    opt_6 = torch.optim.AdamW(q6_gate.parameters(), lr=1e-3, weight_decay=1e-4)

    rng = np.random.Generator(np.random.PCG64(42))
    n_tr = len(train_items)
    for _epoch in range(20):
        perm = rng.permutation(n_tr)
        for st in range(0, n_tr, 8):
            idx = perm[st : st + 8]
            ma, mc, mk, ct, sy = tr_ma[idx].to(device), tr_mc[idx].to(device), tr_mk[idx].to(device), tr_ct[idx].to(device), tr_sy[idx].to(device)
            opt_3.zero_grad(); _rel_loss(torch.sigmoid(q3_logit).view(1, 1, 1).expand_as(ma), ma, mc, mk, sy).backward(); opt_3.step()
            opt_4.zero_grad(); _rel_loss(torch.sigmoid(q4_logits[ct]).view(-1, 1, 1).expand_as(ma), ma, mc, mk, sy).backward(); opt_4.step()
            x8 = build_8ch_gate_input(ma, mc)
            opt_5.zero_grad(); _rel_loss(q5_gate(x8).expand_as(ma), ma, mc, mk, sy).backward(); opt_5.step()
            opt_6.zero_grad(); _rel_loss(q6_gate(x8), ma, mc, mk, sy).backward(); opt_6.step()

    # Compute training-normal product means for Q6_PRODUCT_MEAN
    q6_gate.eval(); q5_gate.eval()
    prod_means = {}
    with torch.no_grad():
        for c_idx, cat in enumerate(CATS):
            m_clean = np.flatnonzero(((tr_ct == c_idx) & (tr_sy < 0.5)).numpy())
            vals = []
            for st in range(0, len(m_clean), 16):
                sl = m_clean[st : st + 16]
                x8_c = build_8ch_gate_input(tr_ma[sl].to(device), tr_mc[sl].to(device))
                vals.append(q6_gate(x8_c).mean().item() * len(sl))
            prod_means[cat] = float(sum(vals) / len(m_clean))

        # Dev screen evaluation
        dv_alphas = []
        for st in range(0, len(dev_items), 16):
            x8_d = build_8ch_gate_input(dv_ma[st:st+16].to(device), dv_mc[st:st+16].to(device))
            dv_alphas.append(q6_gate(x8_d).cpu().numpy())
        a_q6 = np.concatenate(dv_alphas, axis=0)

    # Gate statistics on dev_val
    gate_mean = float(a_q6.mean())
    within_std = float(a_q6.std(axis=(1, 2)).mean())
    sat_frac = float(((a_q6 < 0.05) | (a_q6 > 0.95)).mean())

    # Dev AP on synthetic images (is_syn == 1)
    syn_idx = np.flatnonzero(dv_sy.numpy() > 0.5)
    a3 = float(torch.sigmoid(q3_logit).item())
    a4 = [float(torch.sigmoid(q4_logits[i]).item()) for i in range(len(CATS))]

    # Shuffled Q6 within product
    a_shuf = a_q6.copy()
    rng_sh = np.random.Generator(np.random.PCG64(8842))
    for c_idx in range(len(CATS)):
        for sy_v in (0, 1):
            idxs = np.flatnonzero((dv_ct.numpy() == c_idx) & ((dv_sy.numpy() > 0.5) == bool(sy_v)))
            if len(idxs) > 1:
                a_shuf[idxs] = a_q6[rng_sh.permutation(idxs)]

    def _dev_ap(alpha_arr: np.ndarray) -> float:
        aps = []
        for i in syn_idx:
            mf = (1.0 - alpha_arr[i]) * dv_ma[i].numpy() + alpha_arr[i] * dv_mc[i].numpy()
            aps.append(float(average_precision_score(dv_mk[i].numpy().ravel(), mf.ravel())))
        return float(np.mean(aps))

    ap_q3 = _dev_ap(np.full_like(a_q6, a3))
    ap_q4 = _dev_ap(np.array([np.full((224, 224), a4[int(dv_ct[i])]) for i in range(len(dev_items))]))
    ap_q6 = _dev_ap(a_q6)
    ap_q6_img = _dev_ap(np.broadcast_to(a_q6.mean(axis=(1, 2), keepdims=True), a_q6.shape))
    ap_q6_shuf = _dev_ap(a_shuf)

    # Balanced accuracy of gate choice (alpha > 0.5) vs (M_C > M_A) inside dev masks
    y_true_ch, y_pred_ch = [], []
    for i in syn_idx:
        mk_b = dv_mk[i].numpy() > 0
        y_true_ch.extend((dv_mc[i].numpy()[mk_b] > dv_ma[i].numpy()[mk_b]).astype(int).tolist())
        y_pred_ch.extend((a_q6[i][mk_b] > 0.5).astype(int).tolist())
    bal_acc = float(balanced_accuracy_score(y_true_ch, y_pred_ch))

    dev_passed = bool(
        0.10 <= gate_mean <= 0.90
        and within_std >= 0.03
        and sat_frac <= 0.50
        and ap_q6 > ap_q6_shuf
        and ap_q6 > ap_q6_img
    )

    ckpt_path = ckpt_dir / "phase8q_gates.pt"
    torch.save({
        "q3_alpha": a3, "q4_alphas": {CATS[i]: a4[i] for i in range(len(CATS))},
        "q6_product_means": prod_means,
        "q5_state_dict": q5_gate.state_dict(), "q6_state_dict": q6_gate.state_dict(),
    }, ckpt_path)

    dev_summary = {
        "q3_alpha": a3, "q4_alphas": {CATS[i]: a4[i] for i in range(len(CATS))}, "q6_product_means": prod_means,
        "dev_gate_mean": gate_mean, "dev_within_img_std": within_std, "dev_saturation_frac": sat_frac,
        "dev_branch_choice_bal_acc": bal_acc,
        "dev_syn_ap": {"Q3": ap_q3, "Q4": ap_q4, "Q6_IMAGE_MEAN": ap_q6_img, "Q6_SHUFFLED": ap_q6_shuf, "Q6_ADAPTIVE_SPATIAL": ap_q6},
        "dev_screen_passed": dev_passed,
    }
    (DOCS_8Q / "dev_screen.json").write_text(json.dumps(dev_summary, indent=2) + "\n", encoding="utf-8")
    return dev_summary


def eval_test_final(device: torch.device) -> dict[str, Any]:
    ckpt = torch.load(RUNS_8Q / "checkpoints" / "phase8q_gates.pt", map_location="cpu", weights_only=True)
    dev_scr = json.loads((DOCS_8Q / "dev_screen.json").read_text(encoding="utf-8"))
    if not dev_scr["dev_screen_passed"]:
        raise RuntimeError("Dev screen failed; frozen real-defect evaluation blocked!")

    p1 = json.loads((ROOT / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    by_sid = {str(s["sample_id"]): s for s in p1["samples"]}
    th = json.loads((DOCS_8O / "calibration_threshold_lock.json").read_text(encoding="utf-8"))
    scratch_root = RUNS_8Q / "scratch"; scratch_root.mkdir(parents=True, exist_ok=True)
    fig_dir = DOCS_8Q / "figures"; fig_dir.mkdir(parents=True, exist_ok=True)

    q5_gate = ResolutionImageGate().to(device); q5_gate.load_state_dict(ckpt["q5_state_dict"]); q5_gate.eval()
    q6_gate = ResolutionSpatialGate().to(device); q6_gate.load_state_dict(ckpt["q6_state_dict"]); q6_gate.eval()

    # Evaluate per-image AP for all 11 arms on 437 defects + bounded AUPRO/PixelAP
    per_cat_def_ap: dict[str, dict[str, np.ndarray]] = {a: {} for a in ALL_11_ARMS}
    per_cat_tiny_ap: dict[str, dict[str, np.ndarray]] = {a: {} for a in ALL_11_ARMS}
    per_cat_a_det_mask: dict[str, np.ndarray] = {}
    per_cat_grps: dict[str, list[str]] = {}
    aupro_by_arm_cat: dict[str, dict[str, float]] = {a: {} for a in ALL_11_ARMS}
    pixap_by_arm_cat: dict[str, dict[str, float]] = {a: {} for a in ALL_11_ARMS}

    for cat in CATS:
        za = np.load(RUNS_8M / "maps" / cat / "g3_j3_maps.npz", allow_pickle=False)
        zc = np.load(RUNS_8O / "maps" / cat / "c_overlap_896_maps.npz", allow_pickle=False)
        sids = [str(s) for s in za["test_sids"]]
        y = za["test_y"].astype(np.int32)
        sa = np.array([topk_mean_score(za["test_scores_448"][i], 2008) for i in range(len(sids))])
        da = (sa > th["A_448"][cat]["tau"]).astype(np.int32)

        def_indices = [i for i in range(len(sids)) if y[i] == 1]
        per_cat_a_det_mask[cat] = da[def_indices] == 1
        per_cat_grps[cat] = [str(by_sid[sids[i]].get("source_group", sids[i])) for i in def_indices]

        # Precompute Q5 and Q6 alpha maps (N_test, 224, 224)
        ma_224 = np.stack([cv2.resize(za["test_scores_448"][i], (224, 224), interpolation=cv2.INTER_AREA) for i in range(len(sids))])
        mc_224 = np.stack([cv2.resize(zc["test_maps_896"][i], (224, 224), interpolation=cv2.INTER_AREA) for i in range(len(sids))])
        with torch.no_grad():
            a_q5_l, a_q6_l = [], []
            for st in range(0, len(sids), 16):
                x8 = build_8ch_gate_input(
                    torch.from_numpy(ma_224[st : st + 16]).to(device),
                    torch.from_numpy(mc_224[st : st + 16]).to(device),
                )
                a_q5_l.append(q5_gate(x8).cpu().numpy()[:, 0, 0])
                a_q6_l.append(q6_gate(x8).cpu().numpy())
            a_q5 = np.concatenate(a_q5_l, axis=0)
            a_q6 = np.concatenate(a_q6_l, axis=0)

        # Within-product shuffled Q6 (paired across different source images, no labels)
        rng_sh = np.random.Generator(np.random.PCG64(42 + sum(ord(ch) for ch in cat)))
        perm_sh = rng_sh.permutation(len(sids))
        a_q6_shuf = a_q6[perm_sh]
        a_q6_perm = np.stack([spatial_permute_deterministic(a_q6[i], sids[i]) for i in range(len(sids))])

        # Load native GT masks for this category
        gts, hw_list, tiny_flags = [], [], []
        for i in range(len(sids)):
            if y[i] == 1:
                raw_m = cv2.imread(str(AD1_DIR / by_sid[sids[i]]["mask_path"]), cv2.IMREAD_UNCHANGED)
                gt = (raw_m > 0).astype(np.uint8) if raw_m.ndim == 2 else (raw_m.max(axis=2) > 0).astype(np.uint8)
                gts.append(gt); hw_list.append(gt.shape); tiny_flags.append(float(gt.mean()) <= 0.005)
            else:
                with Image.open(AD1_DIR / by_sid[sids[i]]["image_path"]) as im:
                    w, h = im.size
                gts.append(np.zeros((h, w), dtype=np.uint8)); hw_list.append((h, w)); tiny_flags.append(False)

        for arm in ALL_11_ARMS:
            aps_d = []
            t_aps_d = []
            pair_list = []
            for i in range(len(sids)):
                ma_896 = cv2.resize(za["test_scores_448"][i], (896, 896), interpolation=cv2.INTER_LINEAR)
                mc_896 = zc["test_maps_896"][i]
                if arm == "Q0_GLOBAL": mf = ma_896
                elif arm == "Q1_FINE": mf = mc_896
                elif arm == "Q2_EQUAL_STATIC": mf = 0.5 * ma_896 + 0.5 * mc_896
                elif arm == "Q3_LEARNED_GLOBAL": w = ckpt["q3_alpha"]; mf = (1 - w) * ma_896 + w * mc_896
                elif arm == "Q4_LEARNED_PRODUCT": w = ckpt["q4_alphas"][cat]; mf = (1 - w) * ma_896 + w * mc_896
                elif arm == "Q5_ADAPTIVE_IMAGE": w = float(a_q5[i]); mf = (1 - w) * ma_896 + w * mc_896
                elif arm == "Q6_ADAPTIVE_SPATIAL":
                    a_up = cv2.resize(a_q6[i], (896, 896), interpolation=cv2.INTER_LINEAR)
                    mf = (1.0 - a_up) * ma_896 + a_up * mc_896
                elif arm == "Q6_PRODUCT_MEAN": w = ckpt["q6_product_means"][cat]; mf = (1 - w) * ma_896 + w * mc_896
                elif arm == "Q6_IMAGE_MEAN": w = float(a_q6[i].mean()); mf = (1 - w) * ma_896 + w * mc_896
                elif arm == "Q6_SHUFFLED":
                    a_up = cv2.resize(a_q6_shuf[i], (896, 896), interpolation=cv2.INTER_LINEAR)
                    mf = (1.0 - a_up) * ma_896 + a_up * mc_896
                else:  # Q6_SPATIAL_PERMUTATION
                    a_up = cv2.resize(a_q6_perm[i], (896, 896), interpolation=cv2.INTER_LINEAR)
                    mf = (1.0 - a_up) * ma_896 + a_up * mc_896

                h, w_nat = hw_list[i]
                nat = cv2.resize(mf.astype(np.float32), (w_nat, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
                pair_list.append((nat, gts[i]))
                if y[i] == 1:
                    ap_i = float(average_precision_score(gts[i].ravel(), nat.ravel()))
                    aps_d.append(ap_i)
                    if tiny_flags[i]:
                        t_aps_d.append(ap_i)
            per_cat_def_ap[arm][cat] = np.array(aps_d)
            per_cat_tiny_ap[arm][cat] = np.array(t_aps_d)
            px_ap, _ = compute_exact_bounded_pixel_ap_auroc(pair_list, scratch_root=scratch_root)
            pixap_by_arm_cat[arm][cat] = float(px_ap)
            aupro_by_arm_cat[arm][cat] = float(compute_bounded_aupro(pair_list, max_fpr=0.05, temp_root=scratch_root)["aupro"])
        za.close(); zc.close()

    # Summary CSV + 2,000-rep bootstrap for Q6 vs all 10 comparators on 403 A-detected defects
    arm_rows = []
    for arm in ALL_11_ARMS:
        m_403 = float(np.mean([per_cat_def_ap[arm][c][per_cat_a_det_mask[c]].mean() for c in CATS]))
        m_437 = float(np.mean([per_cat_def_ap[arm][c].mean() for c in CATS]))
        m_tiny = float(np.mean([per_cat_tiny_ap[arm][c].mean() for c in CATS]))
        m_px = float(np.mean([pixap_by_arm_cat[arm][c] for c in CATS]))
        m_au = float(np.mean([aupro_by_arm_cat[arm][c] for c in CATS]))
        arm_rows.append({
            "arm": arm, "macro_ap_a_det_403": round(m_403, 6), "macro_ap_all_437": round(m_437, 6),
            "macro_tiny_ap_188": round(m_tiny, 6), "macro_native_pixel_ap": round(m_px, 6),
            "macro_aupro_05": round(m_au, 6), "cable_ap_403": round(float(per_cat_def_ap[arm]["cable"][per_cat_a_det_mask["cable"]].mean()), 6),
        })
    with open(DOCS_8Q / "arm_comparison.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(arm_rows[0].keys())); w.writeheader(); w.writerows(arm_rows)

    rng = np.random.Generator(np.random.PCG64(42))
    boot_comps = {}
    for ref in [a for a in ALL_11_ARMS if a != "Q6_ADAPTIVE_SPATIAL"]:
        diffs_403 = []
        for _ in range(2000):
            cd = []
            for cat in CATS:
                mk = per_cat_a_det_mask[cat]
                grps = [per_cat_grps[cat][j] for j in np.flatnonzero(mk)]
                by_g: dict[str, list[int]] = {}
                for j, g in enumerate(grps): by_g.setdefault(g, []).append(j)
                gs = [np.array(v, dtype=np.int32) for v in by_g.values()]
                sel = np.concatenate([gs[g] for g in rng.integers(0, len(gs), size=len(gs))])
                va = per_cat_def_ap[ref][cat][mk][sel]
                vb = per_cat_def_ap["Q6_ADAPTIVE_SPATIAL"][cat][mk][sel]
                cd.append(float((vb - va).mean()))
            diffs_403.append(float(np.mean(cd)))
        obs = float(np.mean([per_cat_def_ap["Q6_ADAPTIVE_SPATIAL"][c][per_cat_a_det_mask[c]].mean() - per_cat_def_ap[ref][c][per_cat_a_det_mask[c]].mean() for c in CATS]))
        lo, hi = np.percentile(diffs_403, [2.5, 97.5])
        boot_comps[f"Q6_minus_{ref}"] = {"macro_diff_403": round(obs, 6), "ci95": [round(float(lo), 6), round(float(hi), 6)]}

    (DOCS_8Q / "paired_bootstrap.json").write_text(json.dumps(boot_comps, indent=2) + "\n", encoding="utf-8")
    return {"arm_rows": arm_rows, "bootstrap": boot_comps}


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8Q Adaptive Multi-Resolution Fusion")
    parser.add_argument("--profile-only", action="store_true")
    parser.add_argument("--extract-all", action="store_true")
    parser.add_argument("--train-and-dev", action="store_true")
    parser.add_argument("--eval-test", action="store_true")
    args = parser.parse_args()

    p1 = json.loads((ROOT / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    manifest_by_sid = {str(s["sample_id"]): s for s in p1["samples"]}
    inv = json.loads((DOCS_8J / "nominal_source_inventory.json").read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.profile_only or args.extract_all:
        cnn_s0 = CNNBackbone("resnet50", pretrained=True, out_indices=(1,)).to(device).eval()
        dino = MultiBlockDINOv2().to(device).eval()
        cats = ["screw"] if args.profile_only else CATS
        profs = [extract_category_streams(c, dino, cnn_s0, inv[c], manifest_by_sid, device) for c in cats]
        DOCS_8Q.mkdir(parents=True, exist_ok=True)
        (DOCS_8Q / "resource_profile.json").write_text(json.dumps({"profiles": profs}, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"profiles": profs}, indent=2))
        del cnn_s0, dino
        gc.collect(); torch.cuda.empty_cache()

    if args.train_and_dev:
        res = train_and_dev_screen(device)
        print(json.dumps(res, indent=2))

    if args.eval_test:
        res = eval_test_final(device)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

