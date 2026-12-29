"""Phase 6M: Local CNN-Swin cross-attention at scale 2 (448x448, B_16384, dev only)."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import resource
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

from model.data.datasets import denormalize_imagenet
from model.data.transforms import PairedTransform
from model.stage2.aupro_bounded import compute_bounded_aupro
from model.stage2.phase6d_run_resolution import AlignedBackbonesRes, _generate_source_res_fixture
from model.stage2.phase6e_density_study import chunked_min_sq_dist
from model.stage2.phase6i_reliability import compute_reliability_target_28x28, reliability_aux_loss
from model.stage2.phase6i_run import _sha256_file, build_within_kind_derangement
from model.stage2.phase6k_run import _precompute_k_step, build_b16384_bank_with_ctx
from model.stage2.phase6m_models import (
    LocalCrossAttnScale2Head,
    extract_4x4_cnn1_windows,
    extract_coarse_ctx_28x28,
)
from model.stage2.synthetic import _renormalize, generate_cutpaste

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
AD1_DIR = ROOT_DIR / "mvtec_anomaly_detection"
PILOT_CATS = ["screw", "cable", "grid", "capsule", "wood"]
M_ARMS = [
    "M_POOL",
    "M_ATTN",
    "M_ATTN_UNIFORM",
    "M_ATTN_TRANSFERRED",
    "M_ATTN_MEAN_S2",
    "M_ATTN_SHUFFLED_S2",
]


def _train_m_step(
    head: LocalCrossAttnScale2Head,
    opt: torch.optim.Optimizer,
    bce: nn.Module,
    m_013: torch.Tensor,
    dc2: torch.Tensor,
    dv2: torch.Tensor,
    qc2: torch.Tensor,
    qv2: torch.Tensor,
    fine_tokens: torch.Tensor,
    valid_mask: torch.Tensor,
    coarse_ctx: torch.Tensor,
    hs: int,
    ws: int,
    mb: torch.Tensor,
    p_star: torch.Tensor,
    rel_w: torch.Tensor,
    lambda_rel: float = 0.5,
) -> Tuple[float, float]:
    dc_min = dc2.min(dim=1).values
    dv_min = dv2.min(dim=1).values
    alpha_p, _ = head.compute_alpha(qc2, qv2, dc_min, dv_min, fine_tokens, valid_mask, coarse_ctx)
    m2, _ = head.fuse_scale2(dc2, dv2, alpha_p, hs, ws)
    fused = m_013 + 0.25 * F.interpolate(m2, size=(448, 448), mode="bilinear", align_corners=False).squeeze(1).squeeze(0)
    l_bce = bce((head.logit_scale * (fused - head.margin)).float(), mb.float())
    l_rel = reliability_aux_loss(alpha_p, p_star, rel_w)
    loss = l_bce + lambda_rel * l_rel
    opt.zero_grad()
    loss.backward()
    opt.step()
    return float(l_bce.item()), float(l_rel.item())


def _descriptive_recall_at_5pct_fpr(scores: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
    """Descriptive recall at attainable <=5% pooled FPR (max 6 FAs out of 127 clean images)."""
    clean_sc = np.sort(scores[y == 0])[::-1]
    n_clean = len(clean_sc)
    max_fa = int(np.floor(0.05 * n_clean))  # 6 for n_clean=127
    # Threshold strictly above the (max_fa + 1)-th highest clean score (0-indexed: clean_sc[max_fa])
    thr = float(clean_sc[max_fa]) + 1e-12
    fa = int((scores[y == 0] > thr).sum())
    det = int((scores[y == 1] > thr).sum())
    n_def = int((y == 1).sum())
    return {
        "n_clean": n_clean, "n_defect": n_def, "max_fa_allowed": max_fa,
        "actual_fa": fa, "actual_fpr": round(fa / float(n_clean), 5),
        "detections": det, "recall": round(det / float(n_def), 5),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile-only", action="store_true")
    args = parser.parse_args()

    docs_dir = ROOT_DIR / "docs/phase6m"
    runs_dir = ROOT_DIR / "runs/phase6m"
    maps_dir = runs_dir / "maps"
    scratch_dir = runs_dir / "tmp_scratch"
    for d in (docs_dir, runs_dir, maps_dir, scratch_dir):
        d.mkdir(parents=True, exist_ok=True)

    lock = json.loads((docs_dir / "phase6m_protocol_lock.json").read_text(encoding="utf-8"))
    assert hashlib.sha256((docs_dir / "phase6m_protocol.yaml").read_bytes()).hexdigest() == lock["protocol_sha256"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bb448 = AlignedBackbonesRes(img_size=448).to(device)
    tf448 = PairedTransform(profile="test", image_size=448)

    p1 = json.loads((ROOT_DIR / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    train_by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    val_by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for s in p1["samples"]:
        if s["category"] in PILOT_CATS:
            if s["experimental_split"] == "train_nominal":
                train_by_cat[s["category"]].append(s)
            elif s["experimental_split"] == "val_nominal":
                val_by_cat[s["category"]].append(s)

    # 1. Profile screw first
    t_prof0 = time.perf_counter()
    a_screw = torch.load(ROOT_DIR / "runs/phase6d/banks_448/screw_paired_bank_448.pt", map_location="cpu", weights_only=False)
    b_screw = build_b16384_bank_with_ctx(bb448, a_screw, train_by_cat["screw"], device)
    t_bank_screw = time.perf_counter() - t_prof0

    b_screw_gpu = [
        {**sc_d, "swin_bank": sc_d["swin_bank"].to(device), "cnn_bank": sc_d["cnn_bank"].to(device) if sc_d["cnn_bank"].numel() > 0 else sc_d["cnn_bank"], "source_img_idx": sc_d["source_img_idx"].to(device)}
        for sc_d in b_screw["scales"]
    ]
    recs_screw = sorted(train_by_cat["screw"], key=lambda x: str(x["sample_id"]))
    imgs_screw = torch.stack([tf448(Image.open(AD1_DIR / r["image_path"]).convert("RGB"), None)[0] for r in recs_screw], dim=0)

    torch.manual_seed(42)
    mp_h = LocalCrossAttnScale2Head("pool", bb448.cnn.out_channels[2], bb448.vit.out_channels[2], bb448.cnn.out_channels[1], d_proj=32, hidden=32).to(device)
    ma_h = LocalCrossAttnScale2Head("attn", bb448.cnn.out_channels[2], bb448.vit.out_channels[2], bb448.cnn.out_channels[1], d_proj=32, hidden=32).to(device)
    ma_h.load_state_dict(mp_h.state_dict(), strict=False)
    n_params_pool = sum(p.numel() for p in mp_h.parameters())
    n_params_attn = sum(p.numel() for p in ma_h.parameters())

    opt_mp = torch.optim.AdamW(mp_h.parameters(), lr=1e-3, weight_decay=1e-4)
    opt_ma = torch.optim.AdamW(ma_h.parameters(), lr=1e-3, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss()

    rng_p = random.Random(42)
    cor_cnt = 0
    t_tr0 = time.perf_counter()
    for st in range(0, min(40, len(recs_screw)), 2):
        b_idxs = list(range(st, min(st + 2, len(recs_screw))))
        syn_i, syn_m, is_cl = [], [], []
        for bi in b_idxs:
            if rng_p.random() < 0.5:
                band = (0.0015, 0.01) if (cor_cnt % 2 == 0) else (0.03, 0.18)
                cor_cnt += 1
                cor, m = generate_cutpaste(denormalize_imagenet(imgs_screw[bi]), rng_p, patch_ratio_range=band)
                syn_i.append(_renormalize(cor)); syn_m.append(m.squeeze(0)); is_cl.append(False)
            else:
                syn_i.append(imgs_screw[bi]); syn_m.append(torch.zeros((448, 448), dtype=torch.float32)); is_cl.append(True)
        xb = torch.stack(syn_i, dim=0).to(device); mb = torch.stack(syn_m, dim=0).to(device)
        with torch.no_grad():
            cf, vf = bb448.extract_4scales(xb)
        for j, ex_i in enumerate(b_idxs):
            c_013 = (b_screw["clean_m013"][ex_i], b_screw["clean_dv1"][ex_i], b_screw["clean_dv3"][ex_i]) if is_cl[j] else None
            m013, dv1, dv3, dc2, dv2, qc2, qv2, hs, ws = _precompute_k_step([c[j : j + 1] for c in cf], [v[j : j + 1] for v in vf], b_screw_gpu, ex_i, device, cached_013=c_013)
            dc_2d, dv_2d = dc2.min(dim=1).values.view(hs, ws), dv2.min(dim=1).values.view(hs, ws)
            p_star, rw = compute_reliability_target_28x28(dc_2d, dv_2d, b_screw["clean_dc2"][ex_i].to(device), b_screw["clean_dv2"][ex_i].to(device), b_screw["sigma_cnn2"], b_screw["sigma_swin2"], mb[j])
            fine_tok, valid_m, _ = extract_4x4_cnn1_windows(cf[1][j : j + 1], need_coords=False)
            coarse_ctx = extract_coarse_ctx_28x28(dv3)
            _train_m_step(mp_h, opt_mp, bce, m013, dc2, dv2, qc2, qv2, fine_tok, valid_m, coarse_ctx, hs, ws, mb[j], p_star, rw)
            _train_m_step(ma_h, opt_ma, bce, m013, dc2, dv2, qc2, qv2, fine_tok, valid_m, coarse_ctx, hs, ws, mb[j], p_star, rw)
    del b_screw_gpu
    t_40 = time.perf_counter() - t_tr0
    n_train_tot = sum(len(train_by_cat[c]) for c in PILOT_CATS)
    est_bank_sec = t_bank_screw * (n_train_tot / float(len(train_by_cat["screw"])))
    est_train_sec = (t_40 / 40.0) * n_train_tot * 5.0
    est_gpu_eval_sec = 100.0
    proj_gpu_min = (est_bank_sec + est_train_sec + est_gpu_eval_sec) / 60.0
    prof_info = {
        "screw_bank_sec": round(t_bank_screw, 2),
        "screw_40img_train_sec": round(t_40, 2),
        "est_5cat_bank_sec": round(est_bank_sec, 1),
        "est_5cat_5ep_train_sec": round(est_train_sec, 1),
        "est_gpu_eval_sec": est_gpu_eval_sec,
        "projected_gpu_minutes": round(proj_gpu_min, 2),
        "n_params_pool": n_params_pool,
        "n_params_attn": n_params_attn,
        "peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0, 2),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2),
    }
    print("[PROFILE]", json.dumps(prof_info))
    (docs_dir / "phase6m_profile.json").write_text(json.dumps(prof_info, indent=2), encoding="utf-8")
    if args.profile_only:
        return
    assert proj_gpu_min < 30.0, f"Projected GPU {proj_gpu_min:.2f} min exceeds 30-min cap!"

    # 2. Build all 5 B_16384 banks
    t_gpu0 = time.perf_counter()
    banks_b: Dict[str, Dict[str, Any]] = {"screw": b_screw}
    imgs_by_cat: Dict[str, torch.Tensor] = {"screw": imgs_screw}
    for c in PILOT_CATS:
        if c == "screw":
            continue
        bank_a = torch.load(ROOT_DIR / f"runs/phase6d/banks_448/{c}_paired_bank_448.pt", map_location="cpu", weights_only=False)
        banks_b[c] = build_b16384_bank_with_ctx(bb448, bank_a, train_by_cat[c], device)
        recs = sorted(train_by_cat[c], key=lambda x: str(x["sample_id"]))
        imgs_by_cat[c] = torch.stack([tf448(Image.open(AD1_DIR / r["image_path"]).convert("RGB"), None)[0] for r in recs], dim=0)

    # 3. Reset identically initialized M_POOL & M_ATTN and train 5 epochs
    torch.manual_seed(42)
    mp_h = LocalCrossAttnScale2Head("pool", bb448.cnn.out_channels[2], bb448.vit.out_channels[2], bb448.cnn.out_channels[1], d_proj=32, hidden=32).to(device)
    ma_h = LocalCrossAttnScale2Head("attn", bb448.cnn.out_channels[2], bb448.vit.out_channels[2], bb448.cnn.out_channels[1], d_proj=32, hidden=32).to(device)
    ma_h.load_state_dict(mp_h.state_dict(), strict=False)
    opt_mp = torch.optim.AdamW(mp_h.parameters(), lr=1e-3, weight_decay=1e-4)
    opt_ma = torch.optim.AdamW(ma_h.parameters(), lr=1e-3, weight_decay=1e-4)

    rng_tr = random.Random(42)
    np_rng_tr = np.random.Generator(np.random.PCG64(42))
    train_log = []
    cor_cnt = 0

    for ep in range(5):
        order = [(c, i) for c in PILOT_CATS for i in range(len(imgs_by_cat[c]))]
        perm = np_rng_tr.permutation(len(order))
        by_cat_idx: Dict[str, List[int]] = defaultdict(list)
        for pi in perm:
            c, i = order[int(pi)]
            by_cat_idx[c].append(i)
        ep_mp_b, ep_mp_a, ep_ma_b, ep_ma_a = [], [], [], []
        for c in PILOT_CATS:
            b_scales = [
                {**sc_d, "swin_bank": sc_d["swin_bank"].to(device), "cnn_bank": sc_d["cnn_bank"].to(device) if sc_d["cnn_bank"].numel() > 0 else sc_d["cnn_bank"], "source_img_idx": sc_d["source_img_idx"].to(device)}
                for sc_d in banks_b[c]["scales"]
            ]
            idxs = by_cat_idx[c]
            for st in range(0, len(idxs), 2):
                b_idxs = idxs[st : st + 2]
                syn_i, syn_m, is_cl = [], [], []
                for bi in b_idxs:
                    if rng_tr.random() < 0.5:
                        band = (0.0015, 0.01) if (cor_cnt % 2 == 0) else (0.03, 0.18)
                        cor_cnt += 1
                        cor, m = generate_cutpaste(denormalize_imagenet(imgs_by_cat[c][bi]), rng_tr, patch_ratio_range=band)
                        syn_i.append(_renormalize(cor)); syn_m.append(m.squeeze(0)); is_cl.append(False)
                    else:
                        syn_i.append(imgs_by_cat[c][bi]); syn_m.append(torch.zeros((448, 448), dtype=torch.float32)); is_cl.append(True)
                xb = torch.stack(syn_i, dim=0).to(device); mb = torch.stack(syn_m, dim=0).to(device)
                with torch.no_grad():
                    cf, vf = bb448.extract_4scales(xb)
                for j, ex_i in enumerate(b_idxs):
                    c_013 = (banks_b[c]["clean_m013"][ex_i], banks_b[c]["clean_dv1"][ex_i], banks_b[c]["clean_dv3"][ex_i]) if is_cl[j] else None
                    m013, dv1, dv3, dc2, dv2, qc2, qv2, hs, ws = _precompute_k_step([c_t[j : j + 1] for c_t in cf], [v_t[j : j + 1] for v_t in vf], b_scales, ex_i, device, cached_013=c_013)
                    dc_2d, dv_2d = dc2.min(dim=1).values.view(hs, ws), dv2.min(dim=1).values.view(hs, ws)
                    p_star, rw = compute_reliability_target_28x28(dc_2d, dv_2d, banks_b[c]["clean_dc2"][ex_i].to(device), banks_b[c]["clean_dv2"][ex_i].to(device), banks_b[c]["sigma_cnn2"], banks_b[c]["sigma_swin2"], mb[j])
                    fine_tok, valid_m, _ = extract_4x4_cnn1_windows(cf[1][j : j + 1], need_coords=False)
                    coarse_ctx = extract_coarse_ctx_28x28(dv3)
                    mpb, mpa = _train_m_step(mp_h, opt_mp, bce, m013, dc2, dv2, qc2, qv2, fine_tok, valid_m, coarse_ctx, hs, ws, mb[j], p_star, rw)
                    mab, maa = _train_m_step(ma_h, opt_ma, bce, m013, dc2, dv2, qc2, qv2, fine_tok, valid_m, coarse_ctx, hs, ws, mb[j], p_star, rw)
                    ep_mp_b.append(mpb); ep_mp_a.append(mpa); ep_ma_b.append(mab); ep_ma_a.append(maa)
            del b_scales
        train_log.append({
            "epoch": ep + 1,
            "m_pool_bce": round(float(np.mean(ep_mp_b)), 5), "m_pool_aux": round(float(np.mean(ep_mp_a)), 5),
            "m_attn_bce": round(float(np.mean(ep_ma_b)), 5), "m_attn_aux": round(float(np.mean(ep_ma_a)), 5),
        })
        print(f"[TRAIN] ep={ep+1} {train_log[-1]}")

    torch.save(mp_h.state_dict(), runs_dir / "m_pool.pt")
    torch.save(ma_h.state_dict(), runs_dir / "m_attn.pt")
    mp_h.eval(); ma_h.eval()

    # 4. Compute training-normal global mean alpha for M_ATTN_MEAN_S2
    ma_mean_by_cat, all_ma_vals = {}, []
    with torch.no_grad():
        for c in PILOT_CATS:
            sc2 = banks_b[c]["scales"][2]
            cb2, vb2, sb2 = sc2["cnn_bank"].to(device), sc2["swin_bank"].to(device), sc2["source_img_idx"].to(device)
            cat_vals = []
            for i in range(len(imgs_by_cat[c])):
                cf, vf = bb448.extract_4scales(imgs_by_cat[c][i : i + 1].to(device))
                qc = cf[2][0].permute(1, 2, 0).reshape(-1, cf[2].shape[1])
                qv = vf[2][0].permute(1, 2, 0).reshape(-1, vf[2].shape[1])
                valid = sb2 != int(i)
                dc_min = chunked_min_sq_dist(qc, cb2[valid]) / float(sc2["norm_cnn"])
                dv_min = chunked_min_sq_dist(qv, vb2[valid]) / float(sc2["norm_swin"])
                fine_tok, valid_m, _ = extract_4x4_cnn1_windows(cf[1])
                coarse_ctx = extract_coarse_ctx_28x28(banks_b[c]["clean_dv3"][i].to(device))
                al, _ = ma_h.compute_alpha(qc, qv, dc_min, dv_min, fine_tok, valid_m, coarse_ctx)
                cat_vals.append(float(al.mean().item()))
                all_ma_vals.append(cat_vals[-1])
            ma_mean_by_cat[c] = float(np.mean(cat_vals))
    ma_global_mean = float(np.mean(all_ma_vals))
    print("[M_ATTN_MEAN] global=", round(ma_global_mean, 5), "per_cat=", {k: round(v, 5) for k, v in ma_mean_by_cat.items()})
    del imgs_by_cat

    # 5. Evaluate all 6 arms on primary_2026 & secondary_7777
    all_per_img_rows, all_cat_rows = [], []
    map_hashes = {}
    t_cpu_scoring = 0.0

    for set_name, seed_val in [("primary_2026", 2026), ("secondary_7777", 7777)]:
        py_rng = random.Random(seed_val)
        np_rng = np.random.Generator(np.random.PCG64(seed_val))
        set_maps_dir = maps_dir / set_name
        set_maps_dir.mkdir(parents=True, exist_ok=True)

        for c in PILOT_CATS:
            b_scales = [
                {**sc_d, "swin_bank": sc_d["swin_bank"].to(device), "cnn_bank": sc_d["cnn_bank"].to(device) if sc_d["cnn_bank"].numel() > 0 else sc_d["cnn_bank"], "source_img_idx": sc_d["source_img_idx"].to(device)}
                for sc_d in banks_b[c]["scales"]
            ]
            recs = sorted(val_by_cat[c], key=lambda x: str(x["sample_id"]))
            sample_ids_rep, kinds_list, orig_hws, masks_native, masks_448 = [], [], [], [], []
            m013_l, dv1_l, dv3_l, dc2_l, dv2_l, qc2_l, qv2_l = [], [], [], [], [], [], []
            ft_l, cc_l, mp_a_l, ma_a_l, ma_unif_l, ma_w_l = [], [], [], [], [], []
            valid_mask_cpu, coords_cpu = None, None

            for r in recs:
                pil_orig = Image.open(AD1_DIR / r["image_path"]).convert("RGB")
                ow, oh = pil_orig.size
                for kind in ("clean", "tiny_scar", "medium_patch"):
                    cor_pil, mask_nat = _generate_source_res_fixture(pil_orig, kind, py_rng, np_rng)
                    x448, _, _ = tf448(cor_pil, None)
                    with torch.no_grad():
                        cf, vf = bb448.extract_4scales(x448.unsqueeze(0).to(device))
                        m013, dv1, dv3, dc2, dv2, qc2, qv2, hs, ws = _precompute_k_step(cf, vf, b_scales, None, device)
                        dc_min, dv_min = dc2.min(dim=1).values, dv2.min(dim=1).values
                        fine_tok, valid_m, coords = extract_4x4_cnn1_windows(cf[1])
                        coarse_ctx = extract_coarse_ctx_28x28(dv3)
                        valid_mask_cpu = valid_m.cpu()
                        coords_cpu = coords.cpu().numpy()
                        a_mp, _ = mp_h.compute_alpha(qc2, qv2, dc_min, dv_min, fine_tok, valid_m, coarse_ctx)
                        a_ma, w_ma = ma_h.compute_alpha(qc2, qv2, dc_min, dv_min, fine_tok, valid_m, coarse_ctx)
                        a_unif, _ = ma_h.compute_alpha(qc2, qv2, dc_min, dv_min, fine_tok, valid_m, coarse_ctx, override_attn=valid_m.float())
                    m013_l.append(m013.cpu()); dv1_l.append(dv1.cpu()); dv3_l.append(dv3.cpu())
                    dc2_l.append(dc2.cpu()); dv2_l.append(dv2.cpu()); qc2_l.append(qc2.cpu()); qv2_l.append(qv2.cpu())
                    ft_l.append(fine_tok.cpu()); cc_l.append(coarse_ctx.cpu())
                    mp_a_l.append(a_mp.cpu()); ma_a_l.append(a_ma.cpu()); ma_unif_l.append(a_unif.cpu()); ma_w_l.append(w_ma.cpu())
                    sample_ids_rep.append(str(r["sample_id"])); kinds_list.append(kind)
                    orig_hws.append((oh, ow)); masks_native.append(mask_nat)
                    masks_448.append(cv2.resize(mask_nat.astype(np.float32), (448, 448), interpolation=cv2.INTER_NEAREST) > 0.5)

            perm_wk = build_within_kind_derangement(sample_ids_rep, kinds_list, seed=609)
            n_tot = len(sample_ids_rep)
            arm_maps_448 = {a: [] for a in M_ARMS}
            arm_scores = {a: [] for a in M_ARMS}
            arm_maps_nat = {a: [] for a in M_ARMS}
            ma_ref_idx = []
            valid_m_gpu = valid_mask_cpu.to(device)

            for i in range(n_tot):
                dc_i, dv_i, m013_i = dc2_l[i].to(device), dv2_l[i].to(device), m013_l[i].to(device)
                dc_min, dv_min = dc_i.min(dim=1).values, dv_i.min(dim=1).values
                with torch.no_grad():
                    a_trans, _ = ma_h.compute_alpha(
                        qc2_l[i].to(device), qv2_l[i].to(device), dc_min, dv_min,
                        ft_l[i].to(device), valid_m_gpu, cc_l[i].to(device),
                        override_attn=ma_w_l[int(perm_wk[i])].to(device),
                    )
                oh, ow = orig_hws[i]
                al_cfg = {
                    "M_POOL": mp_a_l[i].to(device),
                    "M_ATTN": ma_a_l[i].to(device),
                    "M_ATTN_UNIFORM": ma_unif_l[i].to(device),
                    "M_ATTN_TRANSFERRED": a_trans,
                    "M_ATTN_MEAN_S2": torch.full((hs * ws,), ma_global_mean, device=device),
                    "M_ATTN_SHUFFLED_S2": ma_a_l[int(perm_wk[i])].to(device),
                }
                row = {"set": set_name, "category": c, "sample_id": sample_ids_rep[i], "kind": kinds_list[i]}
                if kinds_list[i] != "clean":
                    m448 = masks_448[i]
                    mpa448 = F.interpolate(mp_a_l[i].view(1, 1, hs, ws), size=(448, 448), mode="bilinear", align_corners=False).squeeze().numpy()
                    maa448 = F.interpolate(ma_a_l[i].view(1, 1, hs, ws), size=(448, 448), mode="bilinear", align_corners=False).squeeze().numpy()
                    row["mp_alpha_in_mask"] = float(mpa448[m448].mean()) if m448.any() else 0.0
                    row["ma_alpha_in_mask"] = float(maa448[m448].mean()) if m448.any() else 0.0
                for arm, al_v in al_cfg.items():
                    with torch.no_grad():
                        m2, r_idx = ma_h.fuse_scale2(dc_i, dv_i, al_v, hs, ws)
                        m448_arr = (m013_i + 0.25 * F.interpolate(m2, size=(448, 448), mode="bilinear", align_corners=False).squeeze(1).squeeze(0)).cpu().numpy().astype(np.float32)
                    if arm == "M_ATTN":
                        ma_ref_idx.append(r_idx.cpu().numpy().astype(np.int32))
                    sc = float(m448_arr.max())
                    mp_nat = cv2.resize(m448_arr, (ow, oh), interpolation=cv2.INTER_LINEAR).astype(np.float32)
                    arm_maps_448[arm].append(m448_arr); arm_maps_nat[arm].append(mp_nat); arm_scores[arm].append(sc)
                    row[f"score_{arm}"] = sc
                    if kinds_list[i] != "clean":
                        row[f"pix_ap_{arm}"] = float(average_precision_score(masks_native[i].ravel(), mp_nat.ravel()))
                all_per_img_rows.append(row)

            npz_path = set_maps_dir / f"{c}_maps.npz"
            save_dict: Dict[str, np.ndarray] = {
                "sample_id": np.asarray(sample_ids_rep),
                "kind": np.asarray(kinds_list),
                "window_coords_784x16x2": coords_cpu,
                "attn_weights_784x16": np.stack([w.numpy().astype(np.float32) for w in ma_w_l], axis=0),
                "dv1_56x56": np.stack([t.numpy().astype(np.float32) for t in dv1_l], axis=0),
                "dv3_14x14": np.stack([t.numpy().astype(np.float32) for t in dv3_l], axis=0),
                "d_cnn_s2_28x28": np.stack([t.min(dim=1).values.numpy().reshape(hs, ws).astype(np.float32) for t in dc2_l], axis=0),
                "d_swin_s2_28x28": np.stack([t.min(dim=1).values.numpy().reshape(hs, ws).astype(np.float32) for t in dv2_l], axis=0),
                "m_pool_alpha_28x28": np.stack([a.numpy().reshape(hs, ws).astype(np.float32) for a in mp_a_l], axis=0),
                "m_attn_alpha_28x28": np.stack([a.numpy().reshape(hs, ws).astype(np.float32) for a in ma_a_l], axis=0),
                "m_attn_ref_idx_28x28": np.stack(ma_ref_idx, axis=0),
            }
            for arm in M_ARMS:
                save_dict[f"map448_{arm}"] = np.stack(arm_maps_448[arm], axis=0)
            np.savez_compressed(npz_path, **save_dict)
            map_hashes[f"{set_name}/{c}_maps.npz"] = _sha256_file(npz_path)

            t_c0 = time.perf_counter()
            y_img = np.asarray([0 if k == "clean" else 1 for k in kinds_list], dtype=np.int32)
            tiny_idxs = [idx for idx, k in enumerate(kinds_list) if k in ("clean", "tiny_scar")]
            med_idxs = [idx for idx, k in enumerate(kinds_list) if k in ("clean", "medium_patch")]
            for arm in M_ARMS:
                sc_all = np.asarray(arm_scores[arm], dtype=np.float64)
                m_all = compute_bounded_aupro(((arm_maps_nat[arm][j], masks_native[j]) for j in range(n_tot)), max_fpr=0.05, temp_root=scratch_dir, compute_ap=True)
                m_tiny = compute_bounded_aupro(((arm_maps_nat[arm][j], masks_native[j]) for j in tiny_idxs), max_fpr=0.05, temp_root=scratch_dir, compute_ap=True)
                m_med = compute_bounded_aupro(((arm_maps_nat[arm][j], masks_native[j]) for j in med_idxs), max_fpr=0.05, temp_root=scratch_dir, compute_ap=True)
                all_cat_rows.append({
                    "set": set_name, "category": c, "arm": arm,
                    "image_auroc": round(float(roc_auc_score(y_img, sc_all)), 6),
                    "tiny_image_auroc": round(float(roc_auc_score(y_img[tiny_idxs], sc_all[tiny_idxs])), 6),
                    "med_image_auroc": round(float(roc_auc_score(y_img[med_idxs], sc_all[med_idxs])), 6),
                    "all_pixel_ap": round(float(m_all["pixel_ap"]), 6),
                    "all_aupro_0_05": round(float(m_all["aupro"]), 6),
                    "tiny_pixel_ap": round(float(m_tiny["pixel_ap"]), 6),
                    "tiny_aupro_0_05": round(float(m_tiny["aupro"]), 6),
                    "med_pixel_ap": round(float(m_med["pixel_ap"]), 6),
                })
            t_cpu_scoring += time.perf_counter() - t_c0
            del b_scales, m013_l, dv1_l, dv3_l, dc2_l, dv2_l, qc2_l, qv2_l, ft_l, cc_l, arm_maps_448, arm_maps_nat, masks_native, masks_448

    df_img = pd.DataFrame(all_per_img_rows)
    df_cat = pd.DataFrame(all_cat_rows)
    df_img.to_csv(runs_dir / "phase6m_per_image_results.csv", index=False)
    df_cat.to_csv(docs_dir / "phase6m_per_category_results.csv", index=False)
    macro_m = df_cat.groupby(["set", "arm"])[["image_auroc", "tiny_image_auroc", "med_image_auroc", "all_pixel_ap", "all_aupro_0_05", "tiny_pixel_ap", "tiny_aupro_0_05", "med_pixel_ap"]].mean().round(6)
    macro_m.to_csv(docs_dir / "phase6m_macro_summary.csv")

    # Pooled AUROC & descriptive recall at <=5% pooled FPR
    pooled_stats = {}
    for set_name in ("primary_2026", "secondary_7777"):
        sub = df_img[df_img["set"] == set_name]
        y_all = (sub["kind"] != "clean").astype(int).values
        pooled_stats[set_name] = {}
        for arm in M_ARMS:
            sc = sub[f"score_{arm}"].values
            pooled_stats[set_name][arm] = {
                "pooled_image_auroc": round(float(roc_auc_score(y_all, sc)), 6),
                "desc_recall_at_le_5pct_fpr": _descriptive_recall_at_5pct_fpr(sc, y_all),
            }

    m6i = pd.read_csv(ROOT_DIR / "docs/phase6i/phase6i_macro_summary.csv").set_index(["set", "arm"])
    m6j = pd.read_csv(ROOT_DIR / "docs/phase6j/phase6j_macro_summary.csv").set_index(["set", "arm"])
    mp_m = macro_m.loc["primary_2026"]
    mp_i = m6i.loc["primary_2026"]
    mp_j = m6j.loc["primary_2026"]

    ma_tiny = float(mp_m.loc["M_ATTN", "tiny_pixel_ap"])
    ma_med = float(mp_m.loc["M_ATTN", "med_pixel_ap"])
    ma_aupro = float(mp_m.loc["M_ATTN", "all_aupro_0_05"])
    adv_pass = (
        ma_tiny >= float(mp_i.loc["FIXED_0010_NN", "tiny_pixel_ap"]) + 0.005
        and ma_tiny >= float(mp_j.loc["STATIC_BALANCED", "tiny_pixel_ap"]) + 0.005
        and ma_tiny >= float(mp_m.loc["M_POOL", "tiny_pixel_ap"]) + 0.005
        and ma_tiny > float(mp_m.loc["M_ATTN_UNIFORM", "tiny_pixel_ap"])
        and ma_tiny > float(mp_m.loc["M_ATTN_TRANSFERRED", "tiny_pixel_ap"])
        and ma_tiny > float(mp_m.loc["M_ATTN_MEAN_S2", "tiny_pixel_ap"])
        and ma_tiny > float(mp_m.loc["M_ATTN_SHUFFLED_S2", "tiny_pixel_ap"])
        and ma_med >= 0.594113
        and ma_aupro >= float(mp_i.loc["FIXED_0010_NN", "all_aupro_0_05"]) - 0.005
    )

    total_sec = time.perf_counter() - t_gpu0
    summary = {
        "total_runtime_sec": round(total_sec, 2),
        "cpu_aupro_scoring_sec": round(t_cpu_scoring, 2),
        "gpu_and_io_sec": round(total_sec - t_cpu_scoring, 2),
        "n_params_pool": n_params_pool,
        "n_params_attn": n_params_attn,
        "peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0, 2),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2),
        "train_log": train_log,
        "m_attn_mean_global_alpha": round(ma_global_mean, 6),
        "m_attn_mean_per_cat_alpha": {k: round(v, 6) for k, v in ma_mean_by_cat.items()},
        "pooled_detection_stats": pooled_stats,
        "advancement_screen_passed": bool(adv_pass),
        "map_hashes": map_hashes,
    }
    (docs_dir / "phase6m_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[MACRO_M]\n", macro_m.to_string())
    print("[SUMMARY]", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

