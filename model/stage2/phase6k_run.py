"""Phase 6K: Equal-capacity local vs aligned cross-scale context at scale 2 (448x448, B_16384)."""
from __future__ import annotations

import argparse
import copy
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
from model.stage2.phase6b_paired_fusion import _chunked_sq_dists
from model.stage2.phase6d_run_resolution import AlignedBackbonesRes, _generate_source_res_fixture
from model.stage2.phase6e_density_study import chunked_min_sq_dist
from model.stage2.phase6i_reliability import compute_reliability_target_28x28, reliability_aux_loss
from model.stage2.phase6i_run import _sha256_file, build_within_kind_derangement
from model.stage2.phase6k_models import (
    Scale2ContextGateHead,
    extract_hier_ctx_28x28,
    extract_local_ctx_28x28,
)
from model.stage2.synthetic import _renormalize, generate_cutpaste
from tests.test_phase6e_nested_banks import expand_2x2_nested_indices

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
AD1_DIR = ROOT_DIR / "mvtec_anomaly_detection"
PILOT_CATS = ["screw", "cable", "grid", "capsule", "wood"]
K_ARMS = [
    "K_LOCAL",
    "K_HIER",
    "K_HIER_NO_FINE",
    "K_HIER_NO_COARSE",
    "K_HIER_CTX_SHUF",
    "K_HIER_MEAN_S2",
    "K_HIER_SHUFFLED_S2",
]


@torch.no_grad()
def build_b16384_bank_with_ctx(
    bb448: AlignedBackbonesRes,
    bank_a_4096: Dict[str, Any],
    train_samples: List[Dict[str, Any]],
    device: torch.device,
) -> Dict[str, Any]:
    """Build B_16384 + cache clean_m013, clean_dc2, clean_dv2, clean_dv1, clean_dv3, sigmas."""
    tf448 = PairedTransform(profile="test", image_size=448)
    recs = sorted(train_samples, key=lambda x: str(x["sample_id"]))
    assert [r["sample_id"] for r in recs] == bank_a_4096["source_sample_ids"]
    n_imgs = len(recs)

    cnn_s2 = []
    swin_per_scale = [[] for _ in range(4)]
    for st in range(0, n_imgs, 4):
        br = recs[st : st + 4]
        imgs = torch.stack([tf448(Image.open(AD1_DIR / r["image_path"]).convert("RGB"), None)[0] for r in br], dim=0).to(device)
        cf, vf = bb448.extract_4scales(imgs)
        cnn_s2.append(cf[2].permute(0, 2, 3, 1).reshape(len(br), -1, cf[2].shape[1]).cpu().float())
        for s in range(4):
            swin_per_scale[s].append(vf[s].permute(0, 2, 3, 1).reshape(len(br), -1, vf[s].shape[1]).cpu().float())

    scales_b = []
    clean_m013_acc = torch.zeros((n_imgs, 448, 448), dtype=torch.float32)
    clean_dv1 = torch.zeros((n_imgs, 56, 56), dtype=torch.float32)
    clean_dv2 = torch.zeros((n_imgs, 28, 28), dtype=torch.float32)
    clean_dv3 = torch.zeros((n_imgs, 14, 14), dtype=torch.float32)
    clean_dc2 = torch.zeros((n_imgs, 28, 28), dtype=torch.float32)
    sigma_cnn2, sigma_swin2 = 1.0, 1.0

    for s in range(4):
        sc_a = bank_a_4096["scales"][s]
        h448, w448 = sc_a["grid"]
        p448 = h448 * w448
        sel_b = expand_2x2_nested_indices(sc_a["selected_indices"], h448, w448)
        sel_t = torch.from_numpy(sel_b).long()
        v_all = torch.cat(swin_per_scale[s], dim=0)
        v_flat = v_all.reshape(n_imgs * p448, v_all.shape[2])
        src_all = torch.arange(n_imgs, dtype=torch.int32).unsqueeze(1).expand(n_imgs, p448).reshape(-1)
        vb = v_flat[sel_t].to(device)
        sb = src_all[sel_t].to(device)
        v_raw_list = [chunked_min_sq_dist(v_all[i].to(device), vb, sb, exclude_img_idx=i, patch_chunk=1024, bank_chunk=8192) for i in range(n_imgs)]
        v_mins = [t.mean().item() for t in v_raw_list]
        norm_v = float(np.mean(v_mins)) + 1e-6

        if s in (0, 1, 3):
            for i in range(n_imgs):
                dv_n = (v_raw_list[i] / norm_v).view(1, 1, h448, w448)
                clean_m013_acc[i] += 0.25 * F.interpolate(dv_n, size=(448, 448), mode="bilinear", align_corners=False).squeeze().cpu()
            if s == 1:
                clean_dv1 = torch.stack([(t / norm_v).view(h448, w448).cpu() for t in v_raw_list], dim=0)
            elif s == 3:
                clean_dv3 = torch.stack([(t / norm_v).view(h448, w448).cpu() for t in v_raw_list], dim=0)
        else:
            clean_dv2 = torch.stack([(t / norm_v).view(h448, w448).cpu() for t in v_raw_list], dim=0)
            sigma_swin2 = float(clean_dv2.std().item())

        if s == 2:
            c_all = torch.cat(cnn_s2, dim=0)
            c_flat = c_all.reshape(n_imgs * p448, c_all.shape[2])
            cb = c_flat[sel_t].to(device)
            c_raw_list = [chunked_min_sq_dist(c_all[i].to(device), cb, sb, exclude_img_idx=i, patch_chunk=1024, bank_chunk=8192) for i in range(n_imgs)]
            norm_c = float(np.mean([t.mean().item() for t in c_raw_list])) + 1e-6
            clean_dc2 = torch.stack([(t / norm_c).view(h448, w448).cpu() for t in c_raw_list], dim=0)
            sigma_cnn2 = float(clean_dc2.std().item())
            cb_cpu = cb.cpu()
        else:
            cb_cpu = torch.empty((0,), dtype=torch.float32)
            norm_c = float(sc_a["norm_cnn"])

        scales_b.append({
            "scale": s, "grid": (h448, w448), "bank_patches": int(len(sel_b)),
            "selected_indices": sel_b.astype(np.int64), "source_img_idx": sb.cpu(),
            "cnn_bank": cb_cpu, "swin_bank": vb.cpu(),
            "norm_cnn": norm_c, "norm_swin": norm_v,
        })
    return {
        "category": bank_a_4096["category"], "category_id": bank_a_4096["category_id"],
        "num_train_images": n_imgs, "source_sample_ids": bank_a_4096["source_sample_ids"],
        "scales": scales_b,
        "clean_m013": clean_m013_acc, "clean_dv1": clean_dv1, "clean_dv3": clean_dv3,
        "clean_dc2": clean_dc2, "clean_dv2": clean_dv2,
        "sigma_cnn2": sigma_cnn2, "sigma_swin2": sigma_swin2,
    }


@torch.no_grad()
def _precompute_k_step(
    cf: List[torch.Tensor],
    vf: List[torch.Tensor],
    b_scales: List[Dict[str, Any]],
    exclude_img_idx: int | None,
    device: torch.device,
    cached_013: Tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    if cached_013 is not None:
        m_013, dv1_56, dv3_14 = cached_013[0].to(device), cached_013[1].to(device), cached_013[2].to(device)
    else:
        dv_ups = []
        dv1_56 = torch.empty((56, 56), device=device)
        dv3_14 = torch.empty((14, 14), device=device)
        for s in (0, 1, 3):
            sc_d = b_scales[s]
            hs_s, ws_s = vf[s].shape[2], vf[s].shape[3]
            qv = vf[s][0].permute(1, 2, 0).reshape(-1, vf[s].shape[1])
            raw_v = chunked_min_sq_dist(qv, sc_d["swin_bank"], sc_d["source_img_idx"], exclude_img_idx=exclude_img_idx, patch_chunk=1024, bank_chunk=8192)
            dv_n = (raw_v / float(sc_d["norm_swin"])).view(1, 1, hs_s, ws_s)
            if s == 1:
                dv1_56 = dv_n.squeeze()
            elif s == 3:
                dv3_14 = dv_n.squeeze()
            dv_ups.append(F.interpolate(dv_n, size=(448, 448), mode="bilinear", align_corners=False).squeeze())
        m_013 = 0.25 * (dv_ups[0] + dv_ups[1] + dv_ups[2])

    sc2 = b_scales[2]
    hs, ws = cf[2].shape[2], cf[2].shape[3]
    qc = cf[2][0].permute(1, 2, 0).reshape(-1, cf[2].shape[1])
    qv = vf[2][0].permute(1, 2, 0).reshape(-1, vf[2].shape[1])
    cb, vb, sb = sc2["cnn_bank"], sc2["swin_bank"], sc2["source_img_idx"]
    if exclude_img_idx is not None:
        valid = sb != int(exclude_img_idx)
        cb, vb = cb[valid], vb[valid]
    dc2 = _chunked_sq_dists(qc, cb) / float(sc2["norm_cnn"])
    dv2 = _chunked_sq_dists(qv, vb) / float(sc2["norm_swin"])
    return m_013, dv1_56, dv3_14, dc2, dv2, qc, qv, hs, ws


def _train_k_step(
    head: Scale2ContextGateHead,
    opt: torch.optim.Optimizer,
    bce: nn.Module,
    m_013: torch.Tensor,
    dc2: torch.Tensor,
    dv2: torch.Tensor,
    qc2: torch.Tensor,
    qv2: torch.Tensor,
    ctx_a: torch.Tensor,
    ctx_b: torch.Tensor,
    hs: int,
    ws: int,
    mb: torch.Tensor,
    p_star: torch.Tensor,
    rel_w: torch.Tensor,
    lambda_rel: float = 0.5,
) -> Tuple[float, float]:
    dc_min = dc2.min(dim=1).values
    dv_min = dv2.min(dim=1).values
    alpha_p = head.compute_alpha(qc2, qv2, dc_min, dv_min, ctx_a, ctx_b)
    m2, _ = head.fuse_scale2(dc2, dv2, alpha_p, hs, ws)
    fused = m_013 + 0.25 * F.interpolate(m2, size=(448, 448), mode="bilinear", align_corners=False).squeeze(1).squeeze(0)
    l_bce = bce((head.logit_scale * (fused - head.margin)).float(), mb.float())
    l_rel = reliability_aux_loss(alpha_p, p_star, rel_w)
    loss = l_bce + lambda_rel * l_rel
    opt.zero_grad()
    loss.backward()
    opt.step()
    return float(l_bce.item()), float(l_rel.item())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile-only", action="store_true")
    args = parser.parse_args()

    docs_dir = ROOT_DIR / "docs/phase6k"
    runs_dir = ROOT_DIR / "runs/phase6k"
    maps_dir = runs_dir / "maps"
    scratch_dir = runs_dir / "tmp_scratch"
    for d in (docs_dir, runs_dir, maps_dir, scratch_dir):
        d.mkdir(parents=True, exist_ok=True)

    lock = json.loads((docs_dir / "phase6k_protocol_lock.json").read_text(encoding="utf-8"))
    assert hashlib.sha256((docs_dir / "phase6k_protocol.yaml").read_bytes()).hexdigest() == lock["protocol_sha256"]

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
    kl_h = Scale2ContextGateHead(bb448.cnn.out_channels[2], bb448.vit.out_channels[2], ctx_dim=4, hidden=32).to(device)
    kh_h = copy.deepcopy(kl_h).to(device)
    opt_kl = torch.optim.AdamW(kl_h.parameters(), lr=1e-3, weight_decay=1e-4)
    opt_kh = torch.optim.AdamW(kh_h.parameters(), lr=1e-3, weight_decay=1e-4)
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
            la, lb = extract_local_ctx_28x28(dc_2d, dv_2d)
            ha, hb = extract_hier_ctx_28x28(dv1, dv3)
            _train_k_step(kl_h, opt_kl, bce, m013, dc2, dv2, qc2, qv2, la, lb, hs, ws, mb[j], p_star, rw)
            _train_k_step(kh_h, opt_kh, bce, m013, dc2, dv2, qc2, qv2, ha, hb, hs, ws, mb[j], p_star, rw)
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
        "peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0, 2),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2),
    }
    print("[PROFILE]", json.dumps(prof_info))
    (docs_dir / "phase6k_profile.json").write_text(json.dumps(prof_info, indent=2), encoding="utf-8")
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

    # 3. Reset identically initialized K_LOCAL & K_HIER and train 5 epochs
    torch.manual_seed(42)
    kl_h = Scale2ContextGateHead(bb448.cnn.out_channels[2], bb448.vit.out_channels[2], ctx_dim=4, hidden=32).to(device)
    kh_h = copy.deepcopy(kl_h).to(device)
    opt_kl = torch.optim.AdamW(kl_h.parameters(), lr=1e-3, weight_decay=1e-4)
    opt_kh = torch.optim.AdamW(kh_h.parameters(), lr=1e-3, weight_decay=1e-4)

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
        ep_kl_b, ep_kl_a, ep_kh_b, ep_kh_a = [], [], [], []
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
                    la, lb = extract_local_ctx_28x28(dc_2d, dv_2d)
                    ha, hb = extract_hier_ctx_28x28(dv1, dv3)
                    klb, kla = _train_k_step(kl_h, opt_kl, bce, m013, dc2, dv2, qc2, qv2, la, lb, hs, ws, mb[j], p_star, rw)
                    khb, kha = _train_k_step(kh_h, opt_kh, bce, m013, dc2, dv2, qc2, qv2, ha, hb, hs, ws, mb[j], p_star, rw)
                    ep_kl_b.append(klb); ep_kl_a.append(kla); ep_kh_b.append(khb); ep_kh_a.append(kha)
            del b_scales
        train_log.append({
            "epoch": ep + 1,
            "k_local_bce": round(float(np.mean(ep_kl_b)), 5), "k_local_aux": round(float(np.mean(ep_kl_a)), 5),
            "k_hier_bce": round(float(np.mean(ep_kh_b)), 5), "k_hier_aux": round(float(np.mean(ep_kh_a)), 5),
        })
        print(f"[TRAIN] ep={ep+1} {train_log[-1]}")

    torch.save(kl_h.state_dict(), runs_dir / "k_local.pt")
    torch.save(kh_h.state_dict(), runs_dir / "k_hier.pt")
    kl_h.eval(); kh_h.eval()

    # 4. Compute training-normal mean fine_ctx, coarse_ctx, and K_HIER global mean alpha
    fine_sum, coarse_sum = torch.zeros((784, 2), device=device), torch.zeros((784, 2), device=device)
    n_tot_train = 0
    kh_mean_by_cat, all_kh_vals = {}, []
    with torch.no_grad():
        for c in PILOT_CATS:
            for i in range(len(imgs_by_cat[c])):
                fa, ca = extract_hier_ctx_28x28(banks_b[c]["clean_dv1"][i].to(device), banks_b[c]["clean_dv3"][i].to(device))
                fine_sum += fa; coarse_sum += ca; n_tot_train += 1
        mean_fine_ctx = (fine_sum / float(n_tot_train)).mean(dim=0, keepdim=True).expand(784, 2).contiguous()
        mean_coarse_ctx = (coarse_sum / float(n_tot_train)).mean(dim=0, keepdim=True).expand(784, 2).contiguous()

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
                fa, ca = extract_hier_ctx_28x28(banks_b[c]["clean_dv1"][i].to(device), banks_b[c]["clean_dv3"][i].to(device))
                cat_vals.append(float(kh_h.compute_alpha(qc, qv, dc_min, dv_min, fa, ca).mean().item()))
                all_kh_vals.append(cat_vals[-1])
            kh_mean_by_cat[c] = float(np.mean(cat_vals))
    kh_global_mean = float(np.mean(all_kh_vals))
    print("[K_HIER_MEAN] global=", round(kh_global_mean, 5), "per_cat=", {k: round(v, 5) for k, v in kh_mean_by_cat.items()})
    del imgs_by_cat

    # 5. Evaluate all 7 arms on primary_2026 & secondary_7777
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
            kl_a_l, kh_a_l, kh_nf_l, kh_nc_l = [], [], [], []
            fa_l, ca_l = [], []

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
                        la, lb = extract_local_ctx_28x28(dc_min.view(hs, ws), dv_min.view(hs, ws))
                        fa, ca = extract_hier_ctx_28x28(dv1, dv3)
                        kl_a_l.append(kl_h.compute_alpha(qc2, qv2, dc_min, dv_min, la, lb).cpu())
                        kh_a_l.append(kh_h.compute_alpha(qc2, qv2, dc_min, dv_min, fa, ca).cpu())
                        kh_nf_l.append(kh_h.compute_alpha(qc2, qv2, dc_min, dv_min, mean_fine_ctx, ca).cpu())
                        kh_nc_l.append(kh_h.compute_alpha(qc2, qv2, dc_min, dv_min, fa, mean_coarse_ctx).cpu())
                    m013_l.append(m013.cpu()); dv1_l.append(dv1.cpu()); dv3_l.append(dv3.cpu())
                    dc2_l.append(dc2.cpu()); dv2_l.append(dv2.cpu()); qc2_l.append(qc2.cpu()); qv2_l.append(qv2.cpu())
                    fa_l.append(fa.cpu()); ca_l.append(ca.cpu())
                    sample_ids_rep.append(str(r["sample_id"])); kinds_list.append(kind)
                    orig_hws.append((oh, ow)); masks_native.append(mask_nat)
                    masks_448.append(cv2.resize(mask_nat.astype(np.float32), (448, 448), interpolation=cv2.INTER_NEAREST) > 0.5)

            perm_wk = build_within_kind_derangement(sample_ids_rep, kinds_list, seed=609)
            n_tot = len(sample_ids_rep)
            arm_maps_448 = {a: [] for a in K_ARMS}
            arm_scores = {a: [] for a in K_ARMS}
            arm_maps_nat = {a: [] for a in K_ARMS}
            kh_ref_idx = []

            for i in range(n_tot):
                dc_i, dv_i, m013_i = dc2_l[i].to(device), dv2_l[i].to(device), m013_l[i].to(device)
                dc_min, dv_min = dc_i.min(dim=1).values, dv_i.min(dim=1).values
                with torch.no_grad():
                    al_ctx_shuf = kh_h.compute_alpha(
                        qc2_l[i].to(device), qv2_l[i].to(device), dc_min, dv_min,
                        fa_l[int(perm_wk[i])].to(device), ca_l[int(perm_wk[i])].to(device),
                    )
                oh, ow = orig_hws[i]
                al_cfg = {
                    "K_LOCAL": kl_a_l[i].to(device),
                    "K_HIER": kh_a_l[i].to(device),
                    "K_HIER_NO_FINE": kh_nf_l[i].to(device),
                    "K_HIER_NO_COARSE": kh_nc_l[i].to(device),
                    "K_HIER_CTX_SHUF": al_ctx_shuf,
                    "K_HIER_MEAN_S2": torch.full((hs * ws,), kh_global_mean, device=device),
                    "K_HIER_SHUFFLED_S2": kh_a_l[int(perm_wk[i])].to(device),
                }
                row = {"set": set_name, "category": c, "sample_id": sample_ids_rep[i], "kind": kinds_list[i]}
                if kinds_list[i] != "clean":
                    m448 = masks_448[i]
                    kla448 = F.interpolate(kl_a_l[i].view(1, 1, hs, ws), size=(448, 448), mode="bilinear", align_corners=False).squeeze().numpy()
                    kha448 = F.interpolate(kh_a_l[i].view(1, 1, hs, ws), size=(448, 448), mode="bilinear", align_corners=False).squeeze().numpy()
                    row["kl_alpha_in_mask"] = float(kla448[m448].mean()) if m448.any() else 0.0
                    row["kh_alpha_in_mask"] = float(kha448[m448].mean()) if m448.any() else 0.0
                for arm, al_v in al_cfg.items():
                    with torch.no_grad():
                        m2, r_idx = kh_h.fuse_scale2(dc_i, dv_i, al_v, hs, ws)
                        m448_arr = (m013_i + 0.25 * F.interpolate(m2, size=(448, 448), mode="bilinear", align_corners=False).squeeze(1).squeeze(0)).cpu().numpy().astype(np.float32)
                    if arm == "K_HIER":
                        kh_ref_idx.append(r_idx.cpu().numpy().astype(np.int32))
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
                "dv1_56x56": np.stack([t.numpy().astype(np.float32) for t in dv1_l], axis=0),
                "dv3_14x14": np.stack([t.numpy().astype(np.float32) for t in dv3_l], axis=0),
                "d_cnn_s2_28x28": np.stack([t.min(dim=1).values.numpy().reshape(hs, ws).astype(np.float32) for t in dc2_l], axis=0),
                "d_swin_s2_28x28": np.stack([t.min(dim=1).values.numpy().reshape(hs, ws).astype(np.float32) for t in dv2_l], axis=0),
                "k_local_alpha_28x28": np.stack([a.numpy().reshape(hs, ws).astype(np.float32) for a in kl_a_l], axis=0),
                "k_hier_alpha_28x28": np.stack([a.numpy().reshape(hs, ws).astype(np.float32) for a in kh_a_l], axis=0),
                "k_hier_ref_idx_28x28": np.stack(kh_ref_idx, axis=0),
            }
            for arm in K_ARMS:
                save_dict[f"map448_{arm}"] = np.stack(arm_maps_448[arm], axis=0)
            np.savez_compressed(npz_path, **save_dict)
            map_hashes[f"{set_name}/{c}_maps.npz"] = _sha256_file(npz_path)

            t_c0 = time.perf_counter()
            y_img = np.asarray([0 if k == "clean" else 1 for k in kinds_list], dtype=np.int32)
            tiny_idxs = [idx for idx, k in enumerate(kinds_list) if k in ("clean", "tiny_scar")]
            med_idxs = [idx for idx, k in enumerate(kinds_list) if k in ("clean", "medium_patch")]
            for arm in K_ARMS:
                sc_all = np.asarray(arm_scores[arm], dtype=np.float64)
                m_all = compute_bounded_aupro(((arm_maps_nat[arm][j], masks_native[j]) for j in range(n_tot)), max_fpr=0.05, temp_root=scratch_dir, compute_ap=True)
                m_tiny = compute_bounded_aupro(((arm_maps_nat[arm][j], masks_native[j]) for j in tiny_idxs), max_fpr=0.05, temp_root=scratch_dir, compute_ap=True)
                m_med = compute_bounded_aupro(((arm_maps_nat[arm][j], masks_native[j]) for j in med_idxs), max_fpr=0.05, temp_root=scratch_dir, compute_ap=True)
                all_cat_rows.append({
                    "set": set_name, "category": c, "arm": arm,
                    "image_auroc": round(float(roc_auc_score(y_img, sc_all)), 6),
                    "all_pixel_ap": round(float(m_all["pixel_ap"]), 6),
                    "all_aupro_0_05": round(float(m_all["aupro"]), 6),
                    "tiny_pixel_ap": round(float(m_tiny["pixel_ap"]), 6),
                    "tiny_aupro_0_05": round(float(m_tiny["aupro"]), 6),
                    "med_pixel_ap": round(float(m_med["pixel_ap"]), 6),
                })
            t_cpu_scoring += time.perf_counter() - t_c0
            del b_scales, m013_l, dv1_l, dv3_l, dc2_l, dv2_l, qc2_l, qv2_l, arm_maps_448, arm_maps_nat, masks_native, masks_448

    df_img = pd.DataFrame(all_per_img_rows)
    df_cat = pd.DataFrame(all_cat_rows)
    df_img.to_csv(runs_dir / "phase6k_per_image_results.csv", index=False)
    df_cat.to_csv(docs_dir / "phase6k_per_category_results.csv", index=False)
    macro_k = df_cat.groupby(["set", "arm"])[["image_auroc", "all_pixel_ap", "all_aupro_0_05", "tiny_pixel_ap", "tiny_aupro_0_05", "med_pixel_ap"]].mean().round(6)
    macro_k.to_csv(docs_dir / "phase6k_macro_summary.csv")

    m6i = pd.read_csv(ROOT_DIR / "docs/phase6i/phase6i_macro_summary.csv").set_index(["set", "arm"])
    m6j = pd.read_csv(ROOT_DIR / "docs/phase6j/phase6j_macro_summary.csv").set_index(["set", "arm"])
    mp_k = macro_k.loc["primary_2026"]
    mp_i = m6i.loc["primary_2026"]
    mp_j = m6j.loc["primary_2026"]

    kh_tiny = float(mp_k.loc["K_HIER", "tiny_pixel_ap"])
    kh_med = float(mp_k.loc["K_HIER", "med_pixel_ap"])
    kh_aupro = float(mp_k.loc["K_HIER", "all_aupro_0_05"])
    adv_pass = (
        kh_tiny >= float(mp_i.loc["FIXED_0010_NN", "tiny_pixel_ap"]) + 0.005
        and kh_tiny >= float(mp_j.loc["STATIC_BALANCED", "tiny_pixel_ap"]) + 0.005
        and kh_tiny >= float(mp_k.loc["K_LOCAL", "tiny_pixel_ap"]) + 0.005
        and kh_tiny > float(mp_k.loc["K_HIER_MEAN_S2", "tiny_pixel_ap"])
        and kh_tiny > float(mp_k.loc["K_HIER_SHUFFLED_S2", "tiny_pixel_ap"])
        and kh_med >= 0.594113
        and kh_aupro >= float(mp_i.loc["FIXED_0010_NN", "all_aupro_0_05"]) - 0.005
    )

    total_sec = time.perf_counter() - t_gpu0
    summary = {
        "total_runtime_sec": round(total_sec, 2),
        "cpu_aupro_scoring_sec": round(t_cpu_scoring, 2),
        "gpu_and_io_sec": round(total_sec - t_cpu_scoring, 2),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0, 2),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2),
        "train_log": train_log,
        "k_hier_mean_global_alpha": round(kh_global_mean, 6),
        "k_hier_mean_per_cat_alpha": {k: round(v, 6) for k, v in kh_mean_by_cat.items()},
        "advancement_screen_passed": bool(adv_pass),
        "map_hashes": map_hashes,
    }
    (docs_dir / "phase6k_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[MACRO_K]\n", macro_k.to_string())
    print("[SUMMARY]", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

