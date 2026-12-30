"""Phase 8D: Profile and fit train_nominal N1/N2 normalizers + extract calib_nominal maps using cached banks."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import resource
import time
from typing import Any, Dict, List

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from model.data.transforms import PairedTransform
from model.stage2.phase6d_run_resolution import AlignedBackbonesRes
from model.stage2.phase6e_density_study import chunked_min_sq_dist
from model.stage2.phase6g_models import Scale2AdaptiveHead

ROOT = Path(__file__).resolve().parents[2]
AD1_DIR = ROOT / "mvtec_anomaly_detection"
BANKS_DIR = ROOT / "runs/phase8b/banks_cache"
OUT_8D = ROOT / "runs/phase8d"
DOCS_8D = ROOT / "docs/phase8d"
CATS = ["screw", "cable", "grid", "capsule", "wood"]


def process_category(
    cat: str,
    bb448: AlignedBackbonesRes,
    d_head: Scale2AdaptiveHead,
    train_samples: List[Dict[str, Any]],
    calib_samples: List[Dict[str, Any]],
    calib_scores_ref: Dict[str, List[float]],
    device: torch.device,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    bank = torch.load(BANKS_DIR / f"{cat}_bank.pt", map_location="cpu", weights_only=False)
    tf448 = PairedTransform(profile="test", image_size=448)

    # 1. Fit N1/N2 on train_nominal scale 2 ONLY, strictly excluding source_img_idx == i
    sc2 = bank["scales"][2]
    cb2 = sc2["cnn_bank"].to(device)
    vb2 = sc2["swin_bank"].to(device)
    sb2 = sc2["source_img_idx"].to(device)
    nc2 = float(sc2["norm_cnn"])
    nv2 = float(sc2["norm_swin"])

    recs_tr = sorted(train_samples, key=lambda x: str(x["sample_id"]))
    n_tr = len(recs_tr)
    dc2_tr = np.zeros((n_tr, 28, 28), dtype=np.float32)
    dv2_tr = np.zeros((n_tr, 28, 28), dtype=np.float32)
    excluded_counts = []

    with torch.no_grad():
        for i, r in enumerate(recs_tr):
            img = tf448(Image.open(AD1_DIR / r["image_path"]).convert("RGB"), None)[0].unsqueeze(0).to(device)
            cf, vf = bb448.extract_4scales(img)
            qc = cf[2][0].permute(1, 2, 0).reshape(-1, cf[2].shape[1])
            qv = vf[2][0].permute(1, 2, 0).reshape(-1, vf[2].shape[1])
            valid = sb2 != int(i)
            excluded_counts.append(int((~valid).sum().item()))
            dc_min = chunked_min_sq_dist(qc, cb2[valid]) / nc2
            dv_min = chunked_min_sq_dist(qv, vb2[valid]) / nv2
            dc2_tr[i] = dc_min.view(28, 28).cpu().numpy()
            dv2_tr[i] = dv_min.view(28, 28).cpu().numpy()

    del cb2, vb2, sb2
    torch.cuda.empty_cache()

    # Compute N1 (Median/MAD + train-mean scale-match) and N2 (sorted train distances for empirical tail rank)
    norm_stats: Dict[str, Any] = {
        "category": cat,
        "n_train_images": n_tr,
        "n_train_patches_per_branch": int(dc2_tr.size),
        "bank_patches_scale2": int(sc2["bank_patches"]),
        "min_excluded_ref_patches": int(min(excluded_counts)),
        "max_excluded_ref_patches": int(max(excluded_counts)),
    }
    sorted_refs: Dict[str, np.ndarray] = {}
    for bname, arr in [("cnn", dc2_tr), ("swin", dv2_tr)]:
        flat = arr.ravel()
        med = float(np.median(flat))
        mad = float(np.median(np.abs(flat - med)))
        denom = max(1.4826 * mad, 1e-6)
        z = np.maximum(0.0, (flat - med) / denom)
        z_scale = max(float(z.mean()), 1e-6)

        s_arr = np.sort(flat)
        n_tot = len(s_arr)
        idx_ge = np.searchsorted(s_arr, flat, side="left")
        cnt_ge = n_tot - idx_ge
        p_tr = (1.0 + cnt_ge) / (n_tot + 1.0)
        e_tr = -np.log(p_tr)
        e_scale = max(float(e_tr.mean()), 1e-6)

        sorted_refs[bname] = s_arr.astype(np.float32)
        norm_stats[bname] = {
            "median": med,
            "mad": mad,
            "mad_denom": denom,
            "n1_train_mean_scale": z_scale,
            "n2_train_mean_scale": e_scale,
            "n2_max_evidence_unscaled": float(-np.log(1.0 / (n_tot + 1.0))),
            "n2_max_evidence_scaled": float(-np.log(1.0 / (n_tot + 1.0)) / e_scale),
        }

    # 2. Extract calib_nominal 4-scale Swin m013 + s2 dc2/dv2 & verify N0/S0 parity against archived calibration_scores.json
    recs_cal = sorted(calib_samples, key=lambda x: str(x["sample_id"]))
    n_cal = len(recs_cal)
    m013_cal = np.zeros((n_cal, 448, 448), dtype=np.float32)
    dc2_cal = np.zeros((n_cal, 28, 28), dtype=np.float32)
    dv2_cal = np.zeros((n_cal, 28, 28), dtype=np.float32)
    al_cal = np.zeros((n_cal, 28, 28), dtype=np.float32)

    scales_gpu = [
        {
            "cnn_bank": sc["cnn_bank"].to(device),
            "swin_bank": sc["swin_bank"].to(device),
            "norm_cnn": float(sc["norm_cnn"]),
            "norm_swin": float(sc["norm_swin"]),
            "grid": sc["grid"],
        }
        for sc in bank["scales"]
    ]
    with torch.no_grad():
        for i, r in enumerate(recs_cal):
            img = tf448(Image.open(AD1_DIR / r["image_path"]).convert("RGB"), None)[0].unsqueeze(0).to(device)
            cf, vf = bb448.extract_4scales(img)
            v013 = torch.zeros((448, 448), device=device, dtype=torch.float32)
            for s in range(4):
                sc = scales_gpu[s]
                hs, ws = sc["grid"]
                qv = vf[s][0].permute(1, 2, 0).reshape(-1, vf[s].shape[1])
                dv_min = chunked_min_sq_dist(qv, sc["swin_bank"]) / sc["norm_swin"]
                if s in (0, 1, 3):
                    dv_448 = F.interpolate(dv_min.view(1, 1, hs, ws), size=(448, 448), mode="bilinear", align_corners=False).squeeze()
                    v013 += 0.25 * dv_448
                else:
                    qc = cf[2][0].permute(1, 2, 0).reshape(-1, cf[2].shape[1])
                    dc_min = chunked_min_sq_dist(qc, sc["cnn_bank"]) / sc["norm_cnn"]
                    dc2_cal[i] = dc_min.view(hs, ws).cpu().numpy()
                    dv2_cal[i] = dv_min.view(hs, ws).cpu().numpy()
                    al_cal[i] = d_head.compute_alpha(qc, qv, dc_min, dv_min).view(hs, ws).cpu().numpy()
            m013_cal[i] = v013.cpu().numpy()

    del scales_gpu, bank
    torch.cuda.empty_cache()

    # Verify N0/S0 B1_SWIN_ONLY_NN calib parity against archived calibration_scores.json
    b1_rec = np.array([
        float((m013_cal[i] + 0.25 * cv2.resize(dv2_cal[i], (448, 448), interpolation=cv2.INTER_LINEAR)).max())
        for i in range(n_cal)
    ])
    b1_ref = np.array(calib_scores_ref["B1_SWIN_ONLY_NN"], dtype=np.float64)
    cal_b1_max_diff = float(np.max(np.abs(b1_rec - b1_ref)))

    cat_dir = OUT_8D / "cache" / cat
    cat_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        cat_dir / "calib_and_norm.npz",
        calib_sample_ids=np.array([str(r["sample_id"]) for r in recs_cal]),
        m013_cal=m013_cal,
        dc2_cal=dc2_cal,
        dv2_cal=dv2_cal,
        al_cal=al_cal,
        sorted_cnn_tr=sorted_refs["cnn"],
        sorted_swin_tr=sorted_refs["swin"],
    )
    (cat_dir / "norm_stats.json").write_text(json.dumps(norm_stats, indent=2), encoding="utf-8")
    dt = time.perf_counter() - t0
    vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return {
        "category": cat,
        "elapsed_s": round(dt, 2),
        "peak_vram_mb": round(vram_mb, 2),
        "peak_rss_mb": round(rss_mb, 2),
        "calib_b1_max_diff": cal_b1_max_diff,
        "norm_stats": norm_stats,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile-only", action="store_true")
    ap.add_argument("--run-all", action="store_true")
    args = ap.parse_args()

    p1 = json.loads((ROOT / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text())
    splits: Dict[str, Dict[str, List[Dict[str, Any]]]] = {c: defaultdict(list) for c in CATS}
    for s in p1["samples"]:
        if s["category"] in CATS:
            splits[s["category"]][s["experimental_split"]].append(s)
    calib_scores_all = json.loads((ROOT / "docs/phase8b/calibration_scores.json").read_text())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bb448 = AlignedBackbonesRes(img_size=448).to(device)
    bb448.eval()
    d_head = Scale2AdaptiveHead("adaptive", bb448.cnn.out_channels[2], bb448.vit.out_channels[2], hidden=32).to(device)
    d_head.load_state_dict(torch.load(ROOT / "runs/phase6j/d_reliability_balanced.pt", map_location=device))
    d_head.eval()

    cats_to_run = ["screw"] if args.profile_only else CATS
    results = []
    for c in cats_to_run:
        res = process_category(c, bb448, d_head, splits[c]["train_nominal"], splits[c]["calib_nominal"], calib_scores_all[c], device)
        results.append(res)
        print(f"DONE {c}: elapsed={res['elapsed_s']}s vram={res['peak_vram_mb']}MB rss={res['peak_rss_mb']}MB cal_b1_diff={res['calib_b1_max_diff']:.2e}", flush=True)

    DOCS_8D.mkdir(parents=True, exist_ok=True)
    if args.profile_only:
        proj_gpu_min = results[0]["elapsed_s"] * (1132 / 320) / 60.0
        prof = {
            "profile_category": "screw",
            "screw_elapsed_s": results[0]["elapsed_s"],
            "peak_vram_mb": results[0]["peak_vram_mb"],
            "peak_rss_mb": results[0]["peak_rss_mb"],
            "calib_b1_max_diff": results[0]["calib_b1_max_diff"],
            "projected_5cat_gpu_min": round(proj_gpu_min, 2),
        }
        (DOCS_8D / "resource_profile.json").write_text(json.dumps(prof, indent=2), encoding="utf-8")
    else:
        (DOCS_8D / "normalization_provenance.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
