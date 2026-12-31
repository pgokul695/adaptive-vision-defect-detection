"""Phase 8H Stage B & C: Train static/adaptive heads (seed 42), check dev screen, calibrate, and evaluate 9 arms."""
from __future__ import annotations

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
import torch.nn as nn
import torch.nn.functional as F

from model.stage2.aupro_bounded import compute_bounded_aupro
from model.stage2.phase8b2_bounded_metrics import compute_exact_bounded_pixel_ap_auroc
from model.stage2.phase8h_train_and_eval import Scale0SpatialGate

ROOT = Path(__file__).resolve().parents[2]
AD1_DIR = ROOT / "mvtec_anomaly_detection"
CACHE_8E = ROOT / "runs/phase8e/cache"
CACHE_8G = ROOT / "runs/phase8g/cache"
CACHE_8H = ROOT / "runs/phase8h/cache"
SCRATCH_8H = ROOT / "runs/phase8h/scratch"
PRED_8B = ROOT / "runs/phase8b/predictions"
DOCS_8H = ROOT / "docs/phase8h"

CATS = ["screw", "cable", "grid", "capsule", "wood"]
ALL_9_ARMS = [
    "G2", "G3", "EQUAL_STATIC", "LEARNED_GLOBAL", "LEARNED_PRODUCT",
    "ADAPTIVE_SPATIAL", "ADAPTIVE_PROD_MEAN", "ADAPTIVE_IMG_MEAN", "ADAPTIVE_SHUFFLED",
]


def _n2_apply(d_arr: np.ndarray, sorted_ref: np.ndarray, n2_scale: float) -> np.ndarray:
    flat = d_arr.ravel()
    n_tot = len(sorted_ref)
    idx_ge = np.searchsorted(sorted_ref, flat, side="left")
    return (-np.log((1.0 + (n_tot - idx_ge)) / (n_tot + 1.0)) / n2_scale).reshape(d_arr.shape).astype(np.float32)


def _s1_score(m448: np.ndarray) -> float:
    return float(np.sort(m448.ravel())[-2008:].mean())


def _retro_recall_5pct(y: np.ndarray, sc: np.ndarray) -> float:
    neg, pos = sc[y == 0], sc[y == 1]
    max_fa = int(math.floor(0.05 * len(neg)))
    best = 0.0
    for th in np.sort(np.unique(sc))[::-1]:
        if int((neg >= th).sum()) <= max_fa:
            best = max(best, float((pos >= th).mean()))
    return best


def _assemble_from_s0(s0: np.ndarray, s1: np.ndarray, s2: np.ndarray, s3: np.ndarray) -> np.ndarray:
    n = len(s0)
    out = np.zeros((n, 448, 448), dtype=np.float32)
    for i in range(n):
        out[i] = 0.25 * (
            cv2.resize(s0[i], (448, 448), interpolation=cv2.INTER_LINEAR)
            + cv2.resize(s1[i], (448, 448), interpolation=cv2.INTER_LINEAR)
            + cv2.resize(s2[i], (448, 448), interpolation=cv2.INTER_LINEAR)
            + cv2.resize(s3[i], (448, 448), interpolation=cv2.INTER_LINEAR)
        )
    return out


def _reliability_loss(alpha: torch.Tensor, c0: torch.Tensor, d0: torch.Tensor, mask: torch.Tensor, is_syn: torch.Tensor) -> torch.Tensor:
    """Teach alpha -> 1 when c0 > d0 in defect masks, alpha -> 0 when d0 > c0, and minimize blended normal background."""
    m0 = alpha * c0 + (1.0 - alpha) * d0
    # 1. Reliability target inside synthetic defect masks
    diff = (c0 - d0).detach()
    target = torch.sigmoid(2.0 * diff)
    mask_f = mask.float() * is_syn.view(-1, 1, 1)
    rel_loss = ((alpha - target) ** 2 * mask_f).sum() / (mask_f.sum() + 1e-6)
    # 2. Ranking/separation: push defective M0 up inside mask, keep clean M0 low
    clean_mask = (1.0 - mask_f)
    bg_loss = (m0 * clean_mask).mean()
    def_loss = (F.relu(3.0 - m0) * mask_f).sum() / (mask_f.sum() + 1e-6)
    return rel_loss + 0.2 * bg_loss + 0.3 * def_loss


def main() -> None:
    t0 = time.perf_counter()
    DOCS_8H.mkdir(parents=True, exist_ok=True)
    SCRATCH_8H.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load train_fit & dev_val streams across all 5 categories
    fit_batches, dev_batches = [], []
    for c_idx, cat in enumerate(CATS):
        z = np.load(CACHE_8H / cat / "train_streams.npz")
        is_dev = z["is_dev"].astype(bool)
        for prefix, is_syn in [("clean", 0.0), ("syn", 1.0)]:
            c0 = torch.from_numpy(z[f"{prefix}_cnn_s0"])
            d0 = torch.from_numpy(z[f"{prefix}_b3_s0"])
            s1 = torch.from_numpy(z[f"{prefix}_b6_s1"])
            s2 = torch.from_numpy(z[f"{prefix}_b11_s2"])
            s3 = torch.from_numpy(z[f"{prefix}_b9_s3"])
            mk = torch.from_numpy(z["syn_masks_112"]) if is_syn > 0.5 else torch.zeros_like(c0, dtype=torch.uint8)
            cat_t = torch.full((len(c0),), c_idx, dtype=torch.long)
            syn_t = torch.full((len(c0),), is_syn, dtype=torch.float32)
            for idx_list, target_list in [(~is_dev, fit_batches), (is_dev, dev_batches)]:
                for i in np.flatnonzero(idx_list):
                    target_list.append((c0[i], d0[i], s1[i], s2[i], s3[i], mk[i], cat_t[i], syn_t[i]))

    def _collate(items):
        return [torch.stack([it[k] for it in items], dim=0) for k in range(8)]

    fit_all = _collate(fit_batches)
    dev_all = _collate(dev_batches)

    # Train LEARNED_GLOBAL (1 param), LEARNED_PRODUCT (5 params), ADAPTIVE_SPATIAL (6-ch gate)
    global_logit = nn.Parameter(torch.tensor(0.0, device=device))
    prod_logits = nn.Parameter(torch.zeros(5, device=device))
    gate = Scale0SpatialGate().to(device)

    opt_g = torch.optim.AdamW([global_logit], lr=5e-2)
    opt_p = torch.optim.AdamW([prod_logits], lr=5e-2)
    opt_a = torch.optim.AdamW(gate.parameters(), lr=1e-3, weight_decay=1e-4)

    n_fit = len(fit_batches)
    rng_tr = np.random.Generator(np.random.PCG64(42))
    for epoch in range(15):
        perm = rng_tr.permutation(n_fit)
        for st in range(0, n_fit, 16):
            idx = perm[st : st + 16]
            c0, d0, s1, s2, s3, mk, ct, sy = [t[idx].to(device) for t in fit_all]
            # Global
            opt_g.zero_grad()
            ag = torch.sigmoid(global_logit).view(1, 1, 1).expand_as(c0)
            _reliability_loss(ag, c0, d0, mk, sy).backward()
            opt_g.step()
            # Product
            opt_p.zero_grad()
            ap = torch.sigmoid(prod_logits[ct]).view(-1, 1, 1).expand_as(c0)
            _reliability_loss(ap, c0, d0, mk, sy).backward()
            opt_p.step()
            # Spatial
            opt_a.zero_grad()
            aa = gate(c0, d0, s1, s2, s3)
            _reliability_loss(aa, c0, d0, mk, sy).backward()
            opt_a.step()

    gate.eval()
    global_alpha = float(torch.sigmoid(global_logit).item())
    prod_alphas = [float(x) for x in torch.sigmoid(prod_logits).detach().cpu().tolist()]

    # Compute training-normal product mean alpha for ADAPTIVE_PROD_MEAN
    train_prod_mean_alphas = {}
    with torch.no_grad():
        for c_idx, cat in enumerate(CATS):
            z = np.load(CACHE_8H / cat / "train_streams.npz")
            c0 = torch.from_numpy(z["clean_cnn_s0"]).to(device)
            d0 = torch.from_numpy(z["clean_b3_s0"]).to(device)
            s1 = torch.from_numpy(z["clean_b6_s1"]).to(device)
            s2 = torch.from_numpy(z["clean_b11_s2"]).to(device)
            s3 = torch.from_numpy(z["clean_b9_s3"]).to(device)
            al = gate(c0, d0, s1, s2, s3)
            train_prod_mean_alphas[cat] = float(al.mean().item())

    # Evaluate on source-disjoint dev_val before touching calib/test
    with torch.no_grad():
        c0_d, d0_d, s1_d, s2_d, s3_d, mk_d, ct_d, sy_d = [t.to(device) for t in dev_all]
        al_dev = gate(c0_d, d0_d, s1_d, s2_d, s3_d).cpu().numpy()
        al_dev_shuf = al_dev.copy()
        rng_sh = np.random.Generator(np.random.PCG64(8842))
        for i in range(len(al_dev_shuf)):
            flat = al_dev_shuf[i].ravel()
            rng_sh.shuffle(flat)
            al_dev_shuf[i] = flat.reshape(112, 112)
        c0_np, d0_np = c0_d.cpu().numpy(), d0_d.cpu().numpy()
        mk_np, sy_np = mk_d.cpu().numpy(), sy_d.cpu().numpy()

        def _dev_ap(al_arr):
            aps = []
            for i in range(len(c0_np)):
                if sy_np[i] > 0.5 and mk_np[i].sum() > 0:
                    m0 = al_arr[i] * c0_np[i] + (1.0 - al_arr[i]) * d0_np[i]
                    aps.append(float(average_precision_score(mk_np[i].ravel(), m0.ravel())))
            return float(np.mean(aps))

        dev_summary = {
            "learned_global_alpha": global_alpha,
            "learned_product_alphas": dict(zip(CATS, prod_alphas)),
            "train_normal_prod_mean_alphas": train_prod_mean_alphas,
            "dev_gate_mean": float(al_dev.mean()),
            "dev_gate_std_within_img": float(al_dev.std(axis=(1, 2)).mean()),
            "dev_gate_sat_frac": float(((al_dev >= 0.95) | (al_dev <= 0.05)).mean()),
            "dev_scale0_ap_g2_alpha0": _dev_ap(np.zeros_like(al_dev)),
            "dev_scale0_ap_g3_alpha1": _dev_ap(np.ones_like(al_dev)),
            "dev_scale0_ap_prod_static": _dev_ap(np.array([np.full((112, 112), prod_alphas[int(c)]) for c in ct_d.cpu().numpy()])),
            "dev_scale0_ap_adaptive": _dev_ap(al_dev),
            "dev_scale0_ap_shuffled": _dev_ap(al_dev_shuf),
        }
    (DOCS_8H / "training_and_dev_provenance.json").write_text(json.dumps(dev_summary, indent=2), encoding="utf-8")
    torch.save({"global_logit": global_logit.detach().cpu(), "prod_logits": prod_logits.detach().cpu(), "gate": gate.state_dict()}, ROOT / "runs/phase8h/heads_seed42.pt")
    print("DEV SCREEN:", json.dumps(dev_summary, indent=2), flush=True)

    # 2. Verify alpha=0 -> G2 and alpha=1 -> G3 parity, calibrate on calib_nominal, evaluate on test_final
    p1 = json.loads((ROOT / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text())
    manifest_by_sid = {str(s["sample_id"]): s for s in p1["samples"]}
    cl_8g = json.loads((ROOT / "docs/phase8g/calibration_thresholds.json").read_text())

    def _compute_alpha_maps(cat: str, c0_arr: np.ndarray, d0_arr: np.ndarray, s1_arr: np.ndarray, s2_arr: np.ndarray, s3_arr: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            al = gate(
                torch.from_numpy(c0_arr).to(device),
                torch.from_numpy(d0_arr).to(device),
                torch.from_numpy(s1_arr).to(device),
                torch.from_numpy(s2_arr).to(device),
                torch.from_numpy(s3_arr).to(device),
            ).cpu().numpy()
        return al

    calib_thresholds: Dict[str, Dict[str, float]] = {c: {} for c in CATS}
    rng_sh_eval = np.random.Generator(np.random.PCG64(8842))

    for c_idx, cat in enumerate(CATS):
        c8e = np.load(CACHE_8E / cat / "dino_bank_and_splits.npz", allow_pickle=True)
        cal_8g = np.load(CACHE_8G / cat / "cal_n2_maps.npz", allow_pickle=True)
        s2_c = _n2_apply(c8e["dv2_cal"], c8e["sorted_dino_tr"], float(c8e["n2_scale"][0]))
        c0_c, d0_c, s1_c, s3_c = cal_8g["cnn_s0"], cal_8g["b3_s0"], cal_8g["b6_s1"], cal_8g["b9_s3"]
        al_c = _compute_alpha_maps(cat, c0_c, d0_c, s1_c, s2_c, s3_c)
        al_c_shuf = al_c.copy()
        for i in range(len(al_c_shuf)):
            f = al_c_shuf[i].ravel(); rng_sh_eval.shuffle(f); al_c_shuf[i] = f.reshape(112, 112)
        al_c_img_mean = np.broadcast_to(al_c.mean(axis=(1, 2), keepdims=True), al_c.shape).copy()

        alphas_cal = {
            "G2": np.zeros_like(al_c),
            "G3": np.ones_like(al_c),
            "EQUAL_STATIC": np.full_like(al_c, 0.5),
            "LEARNED_GLOBAL": np.full_like(al_c, global_alpha),
            "LEARNED_PRODUCT": np.full_like(al_c, prod_alphas[c_idx]),
            "ADAPTIVE_SPATIAL": al_c,
            "ADAPTIVE_PROD_MEAN": np.full_like(al_c, train_prod_mean_alphas[cat]),
            "ADAPTIVE_IMG_MEAN": al_c_img_mean,
            "ADAPTIVE_SHUFFLED": al_c_shuf,
        }
        for arm in ALL_9_ARMS:
            a = alphas_cal[arm]
            m0 = a * c0_c + (1.0 - a) * d0_c
            maps_c = _assemble_from_s0(m0, s1_c, s2_c, s3_c)
            sc_c = [_s1_score(maps_c[i]) for i in range(len(maps_c))]
            th = float(np.quantile(sc_c, 0.95, method="linear"))
            calib_thresholds[cat][arm] = th
            if arm in ("G2", "G3"):
                assert abs(th - float(cl_8g[cat][arm])) <= 1e-6, f"Parity mismatch {cat} {arm}"

    (DOCS_8H / "calibration_thresholds.json").write_text(json.dumps(calib_thresholds, indent=2), encoding="utf-8")

    # 3. Evaluate test_final across all 9 arms (reusing Phase 8G native AP/AUPRO for G2 & G3)
    df_8g_prod = pd.read_csv(ROOT / "docs/phase8g/per_product_results.csv")
    per_prod_rows = []
    per_img_records = []

    for c_idx, cat in enumerate(CATS):
        c8e = np.load(CACHE_8E / cat / "dino_bank_and_splits.npz", allow_pickle=True)
        test_8g = np.load(CACHE_8G / cat / "test_n2_maps.npz", allow_pickle=True)
        with np.load(PRED_8B / f"{cat}_predictions.npz", allow_pickle=True) as npz:
            sids = [str(x) for x in npz["sample_id"].tolist()]
            y = npz["is_anomalous"].astype(np.int32)
        n = len(sids)
        s2_t = _n2_apply(c8e["dv2_test"], c8e["sorted_dino_tr"], float(c8e["n2_scale"][0]))
        c0_t, d0_t, s1_t, s3_t = test_8g["cnn_s0"], test_8g["b3_s0"], test_8g["b6_s1"], test_8g["b9_s3"]

        nat_masks, sbins, orig_dims = [], [], []
        for sid in sids:
            rec = manifest_by_sid[sid]
            oh, ow = int(rec["height"]), int(rec["width"])
            orig_dims.append((oh, ow))
            if rec["has_mask"] and rec.get("mask_path"):
                m_nat = (np.array(Image.open(AD1_DIR / rec["mask_path"]).convert("L")) > 0).astype(np.uint8)
                frac = float(m_nat.mean())
                sbin = "tiny" if frac <= 0.005 else ("small" if frac <= 0.02 else "medium_large")
            else:
                m_nat = np.zeros((oh, ow), dtype=np.uint8)
                sbin = "normal"
            nat_masks.append(m_nat)
            sbins.append(sbin)

        al_t = _compute_alpha_maps(cat, c0_t, d0_t, s1_t, s2_t, s3_t)
        al_t_shuf = al_t.copy()
        for i in range(n):
            f = al_t_shuf[i].ravel(); rng_sh_eval.shuffle(f); al_t_shuf[i] = f.reshape(112, 112)
        al_t_img_mean = np.broadcast_to(al_t.mean(axis=(1, 2), keepdims=True), al_t.shape).copy()

        alphas_test = {
            "G2": np.zeros_like(al_t),
            "G3": np.ones_like(al_t),
            "EQUAL_STATIC": np.full_like(al_t, 0.5),
            "LEARNED_GLOBAL": np.full_like(al_t, global_alpha),
            "LEARNED_PRODUCT": np.full_like(al_t, prod_alphas[c_idx]),
            "ADAPTIVE_SPATIAL": al_t,
            "ADAPTIVE_PROD_MEAN": np.full_like(al_t, train_prod_mean_alphas[cat]),
            "ADAPTIVE_IMG_MEAN": al_t_img_mean,
            "ADAPTIVE_SHUFFLED": al_t_shuf,
        }

        cat_img = {sids[i]: {"category": cat, "sample_id": sids[i], "is_anomalous": int(y[i]), "size_bin": sbins[i]} for i in range(n)}
        for arm in ALL_9_ARMS:
            a = alphas_test[arm]
            m0 = a * c0_t + (1.0 - a) * d0_t
            m_arr = _assemble_from_s0(m0, s1_t, s2_t, s3_t)
            sc_vals = np.array([_s1_score(m_arr[i]) for i in range(n)], dtype=np.float64)
            th = calib_thresholds[cat][arm]
            pred = (sc_vals >= th).astype(np.int32)
            tp = int(((pred == 1) & (y == 1)).sum())
            fn = int(((pred == 0) & (y == 1)).sum())
            fp = int(((pred == 1) & (y == 0)).sum())
            tn = int(((pred == 0) & (y == 0)).sum())

            for i in range(n):
                cat_img[sids[i]][f"score_{arm}"] = float(sc_vals[i])
                cat_img[sids[i]][f"pred_{arm}"] = int(pred[i])
                if y[i] == 1 and nat_masks[i].any():
                    oh, ow = orig_dims[i]
                    m_nat_i = cv2.resize(m_arr[i], (ow, oh), interpolation=cv2.INTER_LINEAR)
                    ap_i, _ = compute_exact_bounded_pixel_ap_auroc([(m_nat_i, nat_masks[i])], SCRATCH_8H)
                    cat_img[sids[i]][f"pix_ap_{arm}"] = ap_i

            if arm in ("G2", "G3"):
                r8g = df_8g_prod[(df_8g_prod["category"] == cat) & (df_8g_prod["arm"] == arm)].iloc[0]
                pooled_ap = float(r8g["native_pooled_pixel_ap"])
                pooled_auc = float(r8g["native_pooled_pixel_auroc"])
                aupro_05 = float(r8g["native_aupro_0_05"])
                assert tp == int(r8g["tp"]) and fp == int(r8g["fp"]), f"Test parity fail {cat} {arm}"
            else:
                def _nat_gen():
                    for i in range(n):
                        oh, ow = orig_dims[i]
                        yield cv2.resize(m_arr[i], (ow, oh), interpolation=cv2.INTER_LINEAR), nat_masks[i]
                pooled_ap, pooled_auc = compute_exact_bounded_pixel_ap_auroc(_nat_gen(), SCRATCH_8H)
                aupro_05 = compute_bounded_aupro(_nat_gen(), max_fpr=0.05, temp_root=SCRATCH_8H)["aupro"]

            def_aps = [cat_img[sids[i]][f"pix_ap_{arm}"] for i in range(n) if y[i] == 1]
            tiny_aps = [cat_img[sids[i]][f"pix_ap_{arm}"] for i in range(n) if sbins[i] == "tiny"]
            per_prod_rows.append({
                "category": cat, "arm": arm, "threshold": th,
                "n_def": int((y == 1).sum()), "n_norm": int((y == 0).sum()),
                "tp": tp, "fn": fn, "fp": fp, "tn": tn,
                "recall": tp / max(1, tp + fn), "fpr": fp / max(1, fp + tn),
                "image_auroc": float(roc_auc_score(y, sc_vals)),
                "image_ap": float(average_precision_score(y, sc_vals)),
                "retro_recall_5pct_fpr": _retro_recall_5pct(y, sc_vals),
                "native_pooled_pixel_ap": pooled_ap,
                "native_pooled_pixel_auroc": pooled_auc,
                "native_per_image_pixel_ap": float(np.mean(def_aps)),
                "native_tiny_pixel_ap": float(np.mean(tiny_aps)) if tiny_aps else None,
                "native_aupro_0_05": aupro_05,
            })
        per_img_records.extend(cat_img.values())
        print(f"EVAL COMPLETE {cat} (elapsed={(time.perf_counter()-t0)/60.0:.2f}m)", flush=True)

    df_prod = pd.DataFrame(per_prod_rows)
    df_prod.to_csv(DOCS_8H / "per_product_results.csv", index=False)

    # Aggregate 9-arm summary
    sum_rows = []
    for arm in ALL_9_ARMS:
        sub = df_prod[df_prod["arm"] == arm]
        tp, fn, fp, tn = int(sub["tp"].sum()), int(sub["fn"].sum()), int(sub["fp"].sum()), int(sub["tn"].sum())
        sum_rows.append({
            "arm": arm,
            "pooled_tp": tp, "pooled_fn": fn, "pooled_fp": fp, "pooled_tn": tn,
            "pooled_recall": tp / (tp + fn), "pooled_fpr": fp / (fp + tn),
            "reaches_90_5_operational": bool(tp >= 394 and fp <= 8),
            "macro_image_auroc": float(sub["image_auroc"].mean()),
            "macro_retro_recall_5pct_fpr": float(sub["retro_recall_5pct_fpr"].mean()),
            "macro_native_pooled_pixel_ap": float(sub["native_pooled_pixel_ap"].mean()),
            "macro_native_per_image_pixel_ap": float(sub["native_per_image_pixel_ap"].mean()),
            "macro_native_tiny_pixel_ap": float(sub["native_tiny_pixel_ap"].mean()),
            "macro_native_aupro_0_05": float(sub["native_aupro_0_05"].mean()),
        })
    pd.DataFrame(sum_rows).to_csv(DOCS_8H / "aggregate_results.csv", index=False)

    # Paired comparisons + leave-screw-out + DP oracle on ADAPTIVE_SPATIAL
    df_img = pd.DataFrame(per_img_records)
    rng_b = np.random.Generator(np.random.PCG64(2026))
    comps = [
        ("PRIMARY: ADAPTIVE_SPATIAL - LEARNED_PRODUCT", "ADAPTIVE_SPATIAL", "LEARNED_PRODUCT"),
        ("ADAPTIVE_SPATIAL - G3", "ADAPTIVE_SPATIAL", "G3"),
        ("ADAPTIVE_SPATIAL - LEARNED_GLOBAL", "ADAPTIVE_SPATIAL", "LEARNED_GLOBAL"),
        ("ADAPTIVE_SPATIAL - ADAPTIVE_IMG_MEAN", "ADAPTIVE_SPATIAL", "ADAPTIVE_IMG_MEAN"),
        ("ADAPTIVE_SPATIAL - ADAPTIVE_SHUFFLED", "ADAPTIVE_SPATIAL", "ADAPTIVE_SHUFFLED"),
        ("ADAPTIVE_SPATIAL - ADAPTIVE_PROD_MEAN", "ADAPTIVE_SPATIAL", "ADAPTIVE_PROD_MEAN"),
    ]
    paired_rows = []
    for lbl, a_arm, b_arm in comps:
        b_ap, b_auc, b_no_screw = [], [], []
        for _ in range(2000):
            c_ap, c_auc, c_ns = [], [], []
            for c in CATS:
                sub = df_img[df_img["category"] == c]
                sd, sn = sub[sub["is_anomalous"] == 1], sub[sub["is_anomalous"] == 0]
                pk_d = rng_b.integers(0, len(sd), size=len(sd))
                pk_n = rng_b.integers(0, len(sn), size=len(sn))
                ap_d = float((sd[f"pix_ap_{a_arm}"].to_numpy()[pk_d] - sd[f"pix_ap_{b_arm}"].to_numpy()[pk_d]).mean())
                c_ap.append(ap_d)
                if c != "screw":
                    c_ns.append(ap_d)
                yb = np.concatenate([np.ones(len(sd)), np.zeros(len(sn))])
                sa = np.concatenate([sd[f"score_{a_arm}"].to_numpy()[pk_d], sn[f"score_{a_arm}"].to_numpy()[pk_n]])
                sb = np.concatenate([sd[f"score_{b_arm}"].to_numpy()[pk_d], sn[f"score_{b_arm}"].to_numpy()[pk_n]])
                c_auc.append(float(roc_auc_score(yb, sa) - roc_auc_score(yb, sb)))
            b_ap.append(np.mean(c_ap)); b_auc.append(np.mean(c_auc)); b_no_screw.append(np.mean(c_ns))

        sa_p = df_prod[df_prod["arm"] == a_arm].set_index("category")
        sb_p = df_prod[df_prod["arm"] == b_arm].set_index("category")
        df_d = df_img[df_img["is_anomalous"] == 1]
        df_n = df_img[df_img["is_anomalous"] == 0]
        paired_rows.append({
            "comparison": lbl,
            "macro_per_img_ap_diff": round(float((sa_p["native_per_image_pixel_ap"] - sb_p["native_per_image_pixel_ap"]).mean()), 4),
            "macro_per_img_ap_ci95": f"[{np.percentile(b_ap, 2.5):.4f}, {np.percentile(b_ap, 97.5):.4f}]",
            "no_screw_per_img_ap_diff": round(float((sa_p.drop("screw")["native_per_image_pixel_ap"] - sb_p.drop("screw")["native_per_image_pixel_ap"]).mean()), 4),
            "no_screw_ap_ci95": f"[{np.percentile(b_no_screw, 2.5):.4f}, {np.percentile(b_no_screw, 97.5):.4f}]",
            "macro_tiny_ap_diff": round(float((sa_p["native_tiny_pixel_ap"] - sb_p["native_tiny_pixel_ap"]).mean()), 4),
            "macro_aupro_0_05_diff": round(float((sa_p["native_aupro_0_05"] - sb_p["native_aupro_0_05"]).mean()), 4),
            "macro_retro_rec_5pct_diff": round(float((sa_p["retro_recall_5pct_fpr"] - sb_p["retro_recall_5pct_fpr"]).mean()), 4),
            "macro_auroc_diff": round(float((sa_p["image_auroc"] - sb_p["image_auroc"]).mean()), 4),
            "macro_auroc_ci95": f"[{np.percentile(b_auc, 2.5):.4f}, {np.percentile(b_auc, 97.5):.4f}]",
            "defects_recovered": int(((df_d[f"pred_{a_arm}"] == 1) & (df_d[f"pred_{b_arm}"] == 0)).sum()),
            "new_misses": int(((df_d[f"pred_{a_arm}"] == 0) & (df_d[f"pred_{b_arm}"] == 1)).sum()),
            "fp_removed": int(((df_n[f"pred_{a_arm}"] == 0) & (df_n[f"pred_{b_arm}"] == 1)).sum()),
            "fp_introduced": int(((df_n[f"pred_{a_arm}"] == 1) & (df_n[f"pred_{b_arm}"] == 0)).sum()),
        })
    pd.DataFrame(paired_rows).to_csv(DOCS_8H / "paired_comparisons.csv", index=False)
    print(f"PHASE 8H FIT & EVAL COMPLETE in {(time.perf_counter()-t0)/60.0:.2f}m, peak_rss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.0:.1f}MB")


if __name__ == "__main__":
    main()

