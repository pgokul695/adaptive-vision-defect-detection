"""Phase 8J: Matched-bank G3 extraction, N2 fit, nominal-only J2/J3 calibration, and 4-arm evaluation."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import resource
import time
from typing import Any, Dict, List

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
import torch

from model.backbones.cnn_backbone import CNNBackbone
from model.data.transforms import PairedTransform
from model.stage2.phase6e_density_study import chunked_min_sq_dist
from model.stage2.phase8g_extract import MultiBlockDINOv2, _align_norm

ROOT = Path(__file__).resolve().parents[2]
AD1_DIR = ROOT / "mvtec_anomaly_detection"
DOCS_8J = ROOT / "docs/phase8j"
RUNS_8J = ROOT / "runs/phase8j"
PRED_8B = ROOT / "runs/phase8b/predictions"
CATS = ["screw", "cable", "grid", "capsule", "wood"]


def _s1_score(m448: np.ndarray) -> float:
    return float(np.sort(m448.ravel())[-2008:].mean())


def _n2_apply(arr: np.ndarray, sorted_tr: np.ndarray, n2_scale: float) -> np.ndarray:
    flat = arr.ravel()
    n_tot = len(sorted_tr)
    idx_ge = np.searchsorted(sorted_tr, flat, side="left")
    ev = -np.log((1.0 + (n_tot - idx_ge)) / (n_tot + 1.0)) / n2_scale
    return ev.reshape(arr.shape).astype(np.float32)


def split_conformal_c1(cal_scores: np.ndarray, alpha: float = 0.05) -> tuple[float, int]:
    n = len(cal_scores)
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k > n:
        return float("inf"), k
    return float(np.sort(cal_scores)[k - 1]), k


def split_conformal_pval_preds(cal_scores: np.ndarray, q_scores: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    n = len(cal_scores)
    return np.array([int(((1.0 + int((cal_scores >= q).sum())) / (n + 1.0)) <= alpha) for q in q_scores], dtype=np.int32)


def score_category_matched_bank(
    cat: str,
    dino: MultiBlockDINOv2,
    cnn_s0: CNNBackbone,
    inv_cat: Dict[str, Any],
    manifest_by_sid: Dict[str, Any],
    device: torch.device,
    profile_only: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    tf448 = PairedTransform(profile="test", image_size=448)
    fit_sids = inv_cat["rebuilt_fit_ids"]
    small_sids = set(inv_cat["small_calib_ids"])
    exp_sids = inv_cat["expanded_calib_ids"]
    assert len(set(fit_sids) & set(exp_sids)) == 0, f"Leakage in {cat}"
    n_fit = len(fit_sids)

    # Extract rebuilt_fit features (CNN s0 + DINO blocks 6, 11, 9)
    tr_c0 = torch.empty((n_fit, 112 * 112, 256), dtype=torch.float16)
    tr_b = {b: torch.empty((n_fit, 384, 32, 32), dtype=torch.float16) for b in [6, 11, 9]}
    with torch.no_grad():
        for i, sid in enumerate(fit_sids):
            img = tf448(Image.open(AD1_DIR / manifest_by_sid[sid]["image_path"]).convert("RGB"), None)[0].unsqueeze(0).to(device)
            tr_c0[i] = cnn_s0(img)[0][0].permute(1, 2, 0).reshape(112 * 112, 256).half().cpu()
            blks = dino.forward_blocks(img)
            for b in [6, 11, 9]:
                tr_b[b][i] = blks[b][0].half().cpu()

    # Deterministic seeded 16,384-patch sampling across rebuilt_fit ONLY
    rng = np.random.Generator(np.random.PCG64(42))
    scale_specs = [
        ("s0_cnn", (112, 112), 256, None),
        ("s1_b6", (56, 56), 384, 6),
        ("s2_b11", (28, 28), 384, 11),
        ("s3_b9", (14, 14), 384, 9),
    ]

    # Pre-extract exp_calib & test_final raw features
    def _extract_raw(sids_list: List[str]):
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

    for sname, grid, dim, blk in scale_specs:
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

        # Fit N2 on rebuilt_fit ONLY with source_img_idx != i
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

        # Score exp_calib & test_final using identical rebuilt bank & N2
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
    torch.cuda.empty_cache()

    # Compute scalar S1 scores (nominal calibration BEFORE test evaluation)
    exp_sc = np.array([_s1_score(exp_scores_448[i]) for i in range(len(exp_sids))], dtype=np.float64)
    small_mask = np.array([sid in small_sids for sid in exp_sids], dtype=bool)
    small_sc = exp_sc[small_mask]
    test_sc = np.array([_s1_score(test_scores_448[i]) for i in range(len(test_sids))], dtype=np.float64)
    test_map_hash = hashlib.sha256(test_scores_448.tobytes()).hexdigest()

    dt = time.perf_counter() - t0
    vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    cat_dir = RUNS_8J / "cache" / cat
    cat_dir.mkdir(parents=True, exist_ok=True)
    np.savez(cat_dir / "rebuilt_scores.npz", small_sc=small_sc, exp_sc=exp_sc, test_sc=test_sc, test_y=test_y, test_sids=np.array(test_sids))

    return {
        "category": cat, "elapsed_s": round(dt, 2), "peak_vram_mb": round(vram_mb, 2), "peak_rss_mb": round(rss_mb, 2),
        "n_fit": n_fit, "n_small": int(len(small_sc)), "n_exp": int(len(exp_sc)),
        "test_map_sha256": test_map_hash,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile-only", action="store_true")
    ap.add_argument("--run-all", action="store_true")
    args = ap.parse_args()

    DOCS_8J.mkdir(parents=True, exist_ok=True)
    RUNS_8J.mkdir(parents=True, exist_ok=True)

    inv = json.loads((DOCS_8J / "nominal_source_inventory.json").read_text())
    p1 = json.loads((ROOT / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text())
    manifest_by_sid = {str(s["sample_id"]): s for s in p1["samples"]}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dino = MultiBlockDINOv2().to(device)
    cnn_s0 = CNNBackbone("resnet50", pretrained=True, out_indices=(1,)).to(device)
    cnn_s0.eval()

    if args.profile_only:
        res = score_category_matched_bank("screw", dino, cnn_s0, inv["screw"], manifest_by_sid, device, profile_only=True)
        res["projected_5cat_gpu_min"] = round(res["elapsed_s"] * (1629 / 448) / 60.0, 2)
        (DOCS_8J / "resource_profile.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print("PROFILE COMPLETE:", json.dumps(res, indent=2))
        return

    if args.run_all:
        metas = []
        for cat in CATS:
            m = score_category_matched_bank(cat, dino, cnn_s0, inv[cat], manifest_by_sid, device, profile_only=False)
            metas.append(m)
            print(f"DONE {cat}: elapsed={m['elapsed_s']}s vram={m['peak_vram_mb']}MB rss={m['peak_rss_mb']}MB", flush=True)
        (DOCS_8J / "rebuilt_bank_metadata.json").write_text(json.dumps(metas, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

