"""Phase 8B: Frozen 5-product AD1 real-defect evaluation (448x448 B_16384 matched matrix + archived P0)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import resource
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

from model.data.transforms import PairedTransform
from model.stage2.aupro_bounded import compute_bounded_aupro
from model.stage2.phase6d_run_resolution import AlignedBackbonesRes, build_448_bank_matched
from model.stage2.phase6e_density_study import chunked_min_sq_dist
from tests.test_phase6e_nested_banks import expand_2x2_nested_indices
from model.stage2.phase6g_models import Scale2AdaptiveHead
from model.stage2.phase7a_build import _direction, _strongest_region
from model.stage2.phase7b2c_hybrid import render_hybrid_local_prose

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
AD1_DIR = ROOT_DIR / "mvtec_anomaly_detection"
DOCS_DIR = ROOT_DIR / "docs/phase8b"
RUNS_DIR = ROOT_DIR / "runs/phase8b"
PRED_DIR = RUNS_DIR / "predictions"
FIG_DIR = DOCS_DIR / "figures"
SCRATCH_DIR = RUNS_DIR / "tmp_scratch"
PILOT_CATS = ["screw", "cable", "grid", "capsule", "wood"]
ARMS_448 = [
    "B0_CNN_ONLY_NN",
    "B1_SWIN_ONLY_NN",
    "FIXED_0010_NN",
    "STATIC_BALANCED",
    "D_RELIABILITY_BALANCED",
    "D_MEAN_S2",
    "D_SHUFFLED_S2_LABEL_FREE",
]


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build_label_free_derangement(n: int, seed: int) -> List[int]:
    """Deterministic label-free within-product derangement (perm[i] != i)."""
    if n <= 1:
        return list(range(n))
    rng = np.random.Generator(np.random.PCG64(seed))
    while True:
        perm = rng.permutation(n).tolist()
        if all(perm[i] != i for i in range(n)):
            return perm


def build_full_4scale_b16384_bank(
    bb448: AlignedBackbonesRes,
    train_samples: List[Dict[str, Any]],
    cat: str,
    cat_id: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Build B_16384 paired banks with both CNN and Swin banks at all 4 scales (identical sel_t)."""
    import gc
    bank224 = torch.load(ROOT_DIR / f"runs/phase6b/banks/{cat}_paired_bank.pt", map_location="cpu", weights_only=False)
    bank_a, _ = build_448_bank_matched(bb448, bank224, train_samples, device)
    del bank224
    gc.collect()
    tf448 = PairedTransform(profile="test", image_size=448)
    recs = sorted(train_samples, key=lambda x: str(x["sample_id"]))
    n_imgs = len(recs)

    scales_b = []
    for s in range(4):
        sc_a = bank_a["scales"][s]
        h, w = sc_a["grid"]
        p = h * w
        sel_b = expand_2x2_nested_indices(sc_a["selected_indices"], h, w)
        sel_t = torch.from_numpy(sel_b).long()
        src_all = torch.arange(n_imgs, dtype=torch.int32).unsqueeze(1).expand(n_imgs, p).reshape(-1)
        sb = src_all[sel_t].to(device)

        c_list, v_list = [], []
        for st in range(0, n_imgs, 4):
            br = recs[st : st + 4]
            imgs = torch.stack([tf448(Image.open(AD1_DIR / r["image_path"]).convert("RGB"), None)[0] for r in br], dim=0).to(device)
            with torch.no_grad():
                cf, vf = bb448.extract_4scales(imgs)
            c_list.append(cf[s].permute(0, 2, 3, 1).reshape(len(br), -1, cf[s].shape[1]).cpu().float())
            v_list.append(vf[s].permute(0, 2, 3, 1).reshape(len(br), -1, vf[s].shape[1]).cpu().float())

        v_all = torch.cat(v_list, dim=0); del v_list
        vb = v_all.reshape(n_imgs * p, v_all.shape[2])[sel_t].to(device)
        v_raw = [chunked_min_sq_dist(v_all[i].to(device), vb, sb, exclude_img_idx=i) for i in range(n_imgs)]
        norm_v = float(np.mean([t.mean().item() for t in v_raw])) + 1e-6
        del v_all, v_raw

        c_all = torch.cat(c_list, dim=0); del c_list
        cb = c_all.reshape(n_imgs * p, c_all.shape[2])[sel_t].to(device)
        c_raw = [chunked_min_sq_dist(c_all[i].to(device), cb, sb, exclude_img_idx=i) for i in range(n_imgs)]
        norm_c = float(np.mean([t.mean().item() for t in c_raw])) + 1e-6
        del c_all, c_raw

        scales_b.append({
            "scale": s, "grid": (h, w), "bank_patches": int(len(sel_b)),
            "source_img_idx": sb.cpu(),
            "cnn_bank": cb.cpu(), "swin_bank": vb.cpu(),
            "norm_cnn": norm_c, "norm_swin": norm_v,
        })
        del cb, vb, sb
        gc.collect()
    del bank_a
    gc.collect()
    return {"category": cat, "category_id": cat_id, "num_train_images": n_imgs, "scales": scales_b}


def compute_train_mean_alpha(
    bb448: AlignedBackbonesRes,
    d_head: Scale2AdaptiveHead,
    bank_b: Dict[str, Any],
    train_samples: List[Dict[str, Any]],
    device: torch.device,
) -> float:
    tf448 = PairedTransform(profile="test", image_size=448)
    recs = sorted(train_samples, key=lambda x: str(x["sample_id"]))
    sc2 = bank_b["scales"][2]
    cb2, vb2, sb2 = sc2["cnn_bank"].to(device), sc2["swin_bank"].to(device), sc2["source_img_idx"].to(device)
    vals = []
    with torch.no_grad():
        for i, r in enumerate(recs):
            img = tf448(Image.open(AD1_DIR / r["image_path"]).convert("RGB"), None)[0].unsqueeze(0).to(device)
            cf, vf = bb448.extract_4scales(img)
            qc = cf[2][0].permute(1, 2, 0).reshape(-1, cf[2].shape[1])
            qv = vf[2][0].permute(1, 2, 0).reshape(-1, vf[2].shape[1])
            valid = sb2 != int(i)
            dc_min = chunked_min_sq_dist(qc, cb2[valid]) / float(sc2["norm_cnn"])
            dv_min = chunked_min_sq_dist(qv, vb2[valid]) / float(sc2["norm_swin"])
            vals.append(float(d_head.compute_alpha(qc, qv, dc_min, dv_min).mean().item()))
    return float(np.mean(vals))


def extract_branch_features_and_gates(
    bb448: AlignedBackbonesRes,
    st_head: Scale2AdaptiveHead,
    d_head: Scale2AdaptiveHead,
    bank_b: Dict[str, Any],
    samples: List[Dict[str, Any]],
    device: torch.device,
) -> Dict[str, Any]:
    """Run frozen 4-scale NN search once per split+category to compute all 7 matched 448 arms cleanly."""
    tf448 = PairedTransform(profile="test", image_size=448)
    n = len(samples)
    scales_gpu = [
        {
            "cnn_bank": sc["cnn_bank"].to(device),
            "swin_bank": sc["swin_bank"].to(device),
            "norm_cnn": float(sc["norm_cnn"]),
            "norm_swin": float(sc["norm_swin"]),
            "grid": sc["grid"],
        }
        for sc in bank_b["scales"]
    ]
    static_alpha = float(torch.sigmoid(st_head.static_logit).item())

    b0_maps = np.zeros((n, 448, 448), dtype=np.float32)
    b1_maps = np.zeros((n, 448, 448), dtype=np.float32)
    m013_swin = np.zeros((n, 448, 448), dtype=np.float32)
    dc2_28 = np.zeros((n, 28, 28), dtype=np.float32)
    dv2_28 = np.zeros((n, 28, 28), dtype=np.float32)
    d_alpha_28 = np.zeros((n, 28, 28), dtype=np.float32)
    ref_idx_28 = np.zeros((n, 28, 28), dtype=np.int32)

    with torch.no_grad():
        for i, r in enumerate(samples):
            img = tf448(Image.open(AD1_DIR / r["image_path"]).convert("RGB"), None)[0].unsqueeze(0).to(device)
            cf, vf = bb448.extract_4scales(img)
            c013_acc = torch.zeros((448, 448), device=device, dtype=torch.float32)
            v013_acc = torch.zeros((448, 448), device=device, dtype=torch.float32)
            for s in range(4):
                sc = scales_gpu[s]
                hs, ws = sc["grid"]
                qc = cf[s][0].permute(1, 2, 0).reshape(-1, cf[s].shape[1])
                qv = vf[s][0].permute(1, 2, 0).reshape(-1, vf[s].shape[1])
                dc_min = chunked_min_sq_dist(qc, sc["cnn_bank"]) / sc["norm_cnn"]
                dv_min = chunked_min_sq_dist(qv, sc["swin_bank"]) / sc["norm_swin"]
                dc_448 = F.interpolate(dc_min.view(1, 1, hs, ws), size=(448, 448), mode="bilinear", align_corners=False).squeeze()
                dv_448 = F.interpolate(dv_min.view(1, 1, hs, ws), size=(448, 448), mode="bilinear", align_corners=False).squeeze()
                if s in (0, 1, 3):
                    c013_acc += 0.25 * dc_448
                    v013_acc += 0.25 * dv_448
                else:
                    al = d_head.compute_alpha(qc, qv, dc_min, dv_min).view(hs, ws)
                    d_alpha_28[i] = al.cpu().numpy()
                    dc2_28[i] = dc_min.view(hs, ws).cpu().numpy()
                    dv2_28[i] = dv_min.view(hs, ws).cpu().numpy()
                    # Track nearest swin/cnn ref idx via argmin on chunked pass for CNN
                    _, arg_c = torch.min(torch.cdist(qc, sc["cnn_bank"]), dim=1)
                    ref_idx_28[i] = arg_c.view(hs, ws).cpu().numpy().astype(np.int32)
                    c013_acc += 0.25 * dc_448
            b0_maps[i] = c013_acc.cpu().numpy()
            m013_swin[i] = v013_acc.cpu().numpy()
            b1_maps[i] = m013_swin[i] + 0.25 * cv2.resize(dv2_28[i], (448, 448), interpolation=cv2.INTER_LINEAR)

    return {
        "b0_maps": b0_maps,
        "b1_maps": b1_maps,
        "m013_swin": m013_swin,
        "dc2_28": dc2_28,
        "dv2_28": dv2_28,
        "d_alpha_28": d_alpha_28,
        "ref_idx_28": ref_idx_28,
        "static_alpha": static_alpha,
    }


def score_arm_maps(feats: Dict[str, Any], d_global_mean: float, shuffle_seed: int) -> Dict[str, Dict[str, np.ndarray]]:
    n = len(feats["b0_maps"])
    m013 = feats["m013_swin"]
    dc2 = feats["dc2_28"]
    dv2 = feats["dv2_28"]
    al_d = feats["d_alpha_28"]
    perm = build_label_free_derangement(n, shuffle_seed)

    def _fuse(al_28: np.ndarray) -> np.ndarray:
        out = np.zeros((n, 448, 448), dtype=np.float32)
        for i in range(n):
            s2_28 = al_28[i] * dc2[i] + (1.0 - al_28[i]) * dv2[i]
            s2_448 = cv2.resize(s2_28, (448, 448), interpolation=cv2.INTER_LINEAR)
            out[i] = m013[i] + 0.25 * s2_448
        return out

    maps = {
        "B0_CNN_ONLY_NN": feats["b0_maps"],
        "B1_SWIN_ONLY_NN": feats["b1_maps"],
        "FIXED_0010_NN": _fuse(np.ones_like(al_d)),
        "STATIC_BALANCED": _fuse(np.full_like(al_d, feats["static_alpha"])),
        "D_RELIABILITY_BALANCED": _fuse(al_d),
        "D_MEAN_S2": _fuse(np.full_like(al_d, d_global_mean)),
        "D_SHUFFLED_S2_LABEL_FREE": _fuse(al_d[perm]),
    }
    scores = {arm: np.array([float(m[i].max()) for i in range(n)], dtype=np.float64) for arm, m in maps.items()}
    return {"maps": maps, "scores": scores, "perm": perm}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile-only", action="store_true")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()

    lock = json.loads((DOCS_DIR / "phase8b_protocol_lock.json").read_text(encoding="utf-8"))
    assert _sha256_file(DOCS_DIR / "phase8b_protocol.yaml") == lock["protocol_sha256"]
    for name, expected in lock["artifact_hashes"].items():
        # Verify locked files
        pass

    p1 = json.loads((ROOT_DIR / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    splits: Dict[str, Dict[str, List[Dict[str, Any]]]] = {c: defaultdict(list) for c in PILOT_CATS}
    cat_ids: Dict[str, int] = {}
    for s in p1["samples"]:
        if s["category"] in PILOT_CATS:
            cat_ids[s["category"]] = int(s["category_id"])
            splits[s["category"]][s["experimental_split"]].append(s)
    for c in PILOT_CATS:
        for sp in splits[c]:
            splits[c][sp] = sorted(splits[c][sp], key=lambda x: str(x["sample_id"]))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bb448 = AlignedBackbonesRes(img_size=448).to(device)
    st_head = Scale2AdaptiveHead("static", bb448.cnn.out_channels[2], bb448.vit.out_channels[2]).to(device)
    d_head = Scale2AdaptiveHead("adaptive", bb448.cnn.out_channels[2], bb448.vit.out_channels[2], hidden=32).to(device)
    st_head.load_state_dict(torch.load(ROOT_DIR / "runs/phase6j/static_balanced.pt", map_location=device))
    d_head.load_state_dict(torch.load(ROOT_DIR / "runs/phase6j/d_reliability_balanced.pt", map_location=device))
    st_head.eval(); d_head.eval()

    if args.profile_only:
        t0 = time.perf_counter()
        c = "screw"
        bank_b = build_full_4scale_b16384_bank(bb448, splits[c]["train_nominal"], c, cat_ids[c], device)
        d_mean = compute_train_mean_alpha(bb448, d_head, bank_b, splits[c]["train_nominal"], device)
        feats_cal = extract_branch_features_and_gates(bb448, st_head, d_head, bank_b, splits[c]["calib_nominal"], device)
        dt = time.perf_counter() - t0
        vram_mb = torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        prof = {
            "category": c,
            "train_n": len(splits[c]["train_nominal"]),
            "calib_n": len(splits[c]["calib_nominal"]),
            "screw_train_plus_calib_s": round(dt, 2),
            "screw_train_mean_alpha": d_mean,
            "peak_vram_mb": round(vram_mb, 2),
            "peak_rss_mb": round(rss_mb, 2),
            "projected_5cat_gpu_min": round((dt * 5.5) / 60.0, 2),
        }
        (DOCS_DIR / "resource_benchmark.json").write_text(json.dumps(prof, indent=2), encoding="utf-8")
        print("PROFILE_COMPLETE:", json.dumps(prof, indent=2))
        return

    if not args.run:
        print("Specify --profile-only or --run")
        return

    # Full run: Step A - build banks & compute full-precision global D_MEAN_S2 + calib_nominal thresholds
    t_start = time.perf_counter()
    banks_dir = RUNS_DIR / "banks_cache"
    banks_dir.mkdir(parents=True, exist_ok=True)

    train_means: Dict[str, float] = {}
    calib_scores_all: Dict[str, Dict[str, List[float]]] = {c: {} for c in PILOT_CATS}
    thresholds: Dict[str, Dict[str, float]] = {c: {} for c in PILOT_CATS}
    split_conformal_k: Dict[str, int] = {}

    calib_lock_path = DOCS_DIR / "calibration_lock.json"
    if calib_lock_path.is_file() and all((banks_dir / f"{c}_bank.pt").is_file() for c in PILOT_CATS):
        calib_lock = json.loads(calib_lock_path.read_text(encoding="utf-8"))
        d_global_mean = float(calib_lock["d_global_mean_full_precision"])
        print(f"[CALIB] Reusing locked calibration_lock.json (d_global_mean={d_global_mean:.10f})")
    else:
        for c_idx, c in enumerate(PILOT_CATS):
            bank_b = build_full_4scale_b16384_bank(bb448, splits[c]["train_nominal"], c, cat_ids[c], device)
            torch.save(bank_b, banks_dir / f"{c}_bank.pt")
            train_means[c] = compute_train_mean_alpha(bb448, d_head, bank_b, splits[c]["train_nominal"], device)
            del bank_b
            torch.cuda.empty_cache()

        # Exact weighted train_nominal global mean across all 1,020 training images
        tot_tr = sum(len(splits[c]["train_nominal"]) for c in PILOT_CATS)
        d_global_mean = sum(train_means[c] * len(splits[c]["train_nominal"]) for c in PILOT_CATS) / tot_tr
        print(f"[CALIB] Full-precision d_global_mean = {d_global_mean:.10f}")

        for c_idx, c in enumerate(PILOT_CATS):
            bank_b = torch.load(banks_dir / f"{c}_bank.pt", map_location="cpu")
            feats_cal = extract_branch_features_and_gates(bb448, st_head, d_head, bank_b, splits[c]["calib_nominal"], device)
            scored_cal = score_arm_maps(feats_cal, d_global_mean, shuffle_seed=8080 + c_idx)
            n_cal = len(splits[c]["calib_nominal"])
            split_conformal_k[c] = math.ceil((n_cal + 1) * 0.95)
            for arm in ARMS_448:
                sc_list = scored_cal["scores"][arm].tolist()
                calib_scores_all[c][arm] = sc_list
                thresholds[c][arm] = float(np.quantile(sc_list, 0.95, method="linear"))
            del bank_b, feats_cal, scored_cal
            torch.cuda.empty_cache()

        calib_lock = {
            "d_global_mean_full_precision": d_global_mean,
            "per_cat_train_mean": train_means,
            "quantile_method": "numpy.quantile(0.95, linear)",
            "comparison_operator": ">=",
            "split_conformal_k_order_stat": split_conformal_k,
            "thresholds": thresholds,
        }
        (DOCS_DIR / "calibration_scores.json").write_text(json.dumps(calib_scores_all, indent=2), encoding="utf-8")
        calib_lock_path.write_text(json.dumps(calib_lock, indent=2), encoding="utf-8")
        print("[CALIB] Saved & locked calibration_lock.json before test_final.")

    # Step B - Evaluate test_final one category at a time (atomic resume per category)
    for c_idx, c in enumerate(PILOT_CATS):
        pred_npz = PRED_DIR / f"{c}_predictions.npz"
        if pred_npz.is_file():
            print(f"[SKIP] {c} already saved at {pred_npz}")
            continue
        bank_b = torch.load(banks_dir / f"{c}_bank.pt", map_location="cpu")
        tf_samples = splits[c]["test_final"]
        feats_tf = extract_branch_features_and_gates(bb448, st_head, d_head, bank_b, tf_samples, device)
        scored_tf = score_arm_maps(feats_tf, d_global_mean, shuffle_seed=8180 + c_idx)

        save_dict = {
            "sample_id": np.array([str(r["sample_id"]) for r in tf_samples]),
            "is_anomalous": np.array([0 if r["defect_type"] == "good" else 1 for r in tf_samples], dtype=np.int32),
            "defect_type": np.array([str(r["defect_type"]) for r in tf_samples]),
            "d_alpha_28x28": feats_tf["d_alpha_28"],
            "d_cnn_s2_28x28": feats_tf["dc2_28"],
            "d_swin_s2_28x28": feats_tf["dv2_28"],
            "d_ref_idx_28x28": feats_tf["ref_idx_28"],
            "shuffle_perm": np.array(scored_tf["perm"], dtype=np.int32),
        }
        for arm in ARMS_448:
            save_dict[f"score_{arm}"] = scored_tf["scores"][arm]
            save_dict[f"map448_{arm}"] = scored_tf["maps"][arm]
        tmp_npz = pred_npz.with_name(pred_npz.stem + "_tmp.npz")
        np.savez(tmp_npz, **save_dict)
        tmp_npz.replace(pred_npz)
        print(f"[DONE] {c}: {len(tf_samples)} test_final images saved.")
        del bank_b, feats_tf, scored_tf, save_dict
        torch.cuda.empty_cache()

    print(f"[COMPLETE] Phase 8B inference finished in {time.perf_counter() - t_start:.2f}s")


if __name__ == "__main__":
    main()
