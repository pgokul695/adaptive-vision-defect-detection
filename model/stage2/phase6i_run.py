"""Phase 6I: Controlled comparison of original vs branch-reliability gate objective at scale 2."""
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
from model.stage2.phase6g_models import Scale2AdaptiveHead, build_source_disjoint_derangement
from model.stage2.phase6i_reliability import compute_reliability_target_28x28, reliability_aux_loss
from model.stage2.synthetic import _renormalize, generate_cutpaste
from tests.test_phase6e_nested_banks import expand_2x2_nested_indices

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
AD1_DIR = ROOT_DIR / "mvtec_anomaly_detection"
PILOT_CATS = ["screw", "cable", "grid", "capsule", "wood"]
ALL_ARMS = [
    "B1_SWIN_ONLY_NN",
    "FIXED_0010_NN",
    "STATIC_S2",
    "CONTROL",
    "RELIABILITY_S2",
    "RELIABILITY_MEAN_S2",
    "RELIABILITY_SHUFFLED_S2",
    "RELIABILITY_SHUFFLED_6G_STYLE",
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def build_b16384_bank_with_clean_s2(
    bb448: AlignedBackbonesRes,
    bank_a_4096: Dict[str, Any],
    train_samples: List[Dict[str, Any]],
    device: torch.device,
) -> Dict[str, Any]:
    """Build B_16384 + cache clean_m013, clean_d_cnn2, clean_d_swin2, and training-normal sigmas."""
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
    clean_dc2 = torch.zeros((n_imgs, 28, 28), dtype=torch.float32)
    clean_dv2 = torch.zeros((n_imgs, 28, 28), dtype=torch.float32)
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
        v_raw_list = [chunked_min_sq_dist(v_all[i].to(device), vb, sb, exclude_img_idx=i) for i in range(n_imgs)]
        v_mins = [t.mean().item() for t in v_raw_list]
        norm_v = float(np.mean(v_mins)) + 1e-6

        if s in (0, 1, 3):
            for i in range(n_imgs):
                dv_n = (v_raw_list[i] / norm_v).view(1, 1, h448, w448)
                clean_m013_acc[i] += 0.25 * F.interpolate(dv_n, size=(448, 448), mode="bilinear", align_corners=False).squeeze().cpu()
        else:
            dv2_all = torch.stack([(t / norm_v).view(h448, w448).cpu() for t in v_raw_list], dim=0)
            clean_dv2 = dv2_all
            sigma_swin2 = float(dv2_all.std().item())

        if s == 2:
            c_all = torch.cat(cnn_s2, dim=0)
            c_flat = c_all.reshape(n_imgs * p448, c_all.shape[2])
            cb = c_flat[sel_t].to(device)
            c_raw_list = [chunked_min_sq_dist(c_all[i].to(device), cb, sb, exclude_img_idx=i) for i in range(n_imgs)]
            c_mins = [t.mean().item() for t in c_raw_list]
            norm_c = float(np.mean(c_mins)) + 1e-6
            dc2_all = torch.stack([(t / norm_c).view(h448, w448).cpu() for t in c_raw_list], dim=0)
            clean_dc2 = dc2_all
            sigma_cnn2 = float(dc2_all.std().item())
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
        "clean_m013": clean_m013_acc,
        "clean_dc2": clean_dc2,
        "clean_dv2": clean_dv2,
        "sigma_cnn2": sigma_cnn2,
        "sigma_swin2": sigma_swin2,
    }


@torch.no_grad()
def _precompute_s2_step(
    cf: List[torch.Tensor],
    vf: List[torch.Tensor],
    b_scales: List[Dict[str, Any]],
    exclude_img_idx: int | None,
    device: torch.device,
    cached_m013: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Compute m_013 [448,448], dc2 [P,M], dv2 [P,M], qc2 [P,Cc], qv2 [P,Cv] for 1 image."""
    if cached_m013 is not None:
        m_013 = cached_m013.to(device)
    else:
        dv_ups = []
        for s in (0, 1, 3):
            sc_d = b_scales[s]
            hs_s, ws_s = vf[s].shape[2], vf[s].shape[3]
            qv = vf[s][0].permute(1, 2, 0).reshape(-1, vf[s].shape[1])
            raw_v = chunked_min_sq_dist(qv, sc_d["swin_bank"], sc_d["source_img_idx"], exclude_img_idx=exclude_img_idx)
            dv_n = (raw_v / float(sc_d["norm_swin"])).view(1, 1, hs_s, ws_s)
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
    return m_013, dc2, dv2, qc, qv, hs, ws


def _train_step(
    head: Scale2AdaptiveHead,
    opt: torch.optim.Optimizer,
    bce: nn.Module,
    m_013: torch.Tensor,
    dc2: torch.Tensor,
    dv2: torch.Tensor,
    qc2: torch.Tensor,
    qv2: torch.Tensor,
    hs: int,
    ws: int,
    mb: torch.Tensor,
    p_star: torch.Tensor | None = None,
    rel_w: torch.Tensor | None = None,
    lambda_rel: float = 0.5,
) -> Tuple[float, float]:
    dc_min = dc2.min(dim=1).values
    dv_min = dv2.min(dim=1).values
    alpha_p = head.compute_alpha(qc2, qv2, dc_min, dv_min)
    m2, _ = head.fuse_scale2(dc2, dv2, alpha_p, hs, ws)
    fused = m_013 + 0.25 * F.interpolate(m2, size=(448, 448), mode="bilinear", align_corners=False).squeeze(1).squeeze(0)
    l_bce = bce((head.logit_scale * (fused - head.margin)).float(), mb.float())
    l_rel_val = 0.0
    if p_star is not None and rel_w is not None:
        l_rel = reliability_aux_loss(alpha_p, p_star, rel_w)
        l_rel_val = float(l_rel.item())
        loss = l_bce + lambda_rel * l_rel
    else:
        loss = l_bce
    opt.zero_grad()
    loss.backward()
    opt.step()
    return float(l_bce.item()), l_rel_val


def build_within_kind_derangement(sample_ids: List[str], kinds: List[str], seed: int = 609) -> np.ndarray:
    """Permute gate maps ONLY within the same corruption family (kind) AND across distinct source IDs."""
    n = len(sample_ids)
    perm = np.arange(n, dtype=np.int64)
    for k in sorted(set(kinds)):
        idxs = [i for i, kv in enumerate(kinds) if kv == k]
        sub_sids = [sample_ids[i] for i in idxs]
        sub_perm = build_source_disjoint_derangement(sub_sids, seed=seed)
        for pos, orig_i in enumerate(idxs):
            perm[orig_i] = idxs[int(sub_perm[pos])]
            assert kinds[perm[orig_i]] == kinds[orig_i]
            assert sample_ids[perm[orig_i]] != sample_ids[orig_i]
    return perm


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile-only", action="store_true")
    args = parser.parse_args()

    docs_dir = ROOT_DIR / "docs/phase6i"
    runs_dir = ROOT_DIR / "runs/phase6i"
    maps_dir = runs_dir / "maps"
    scratch_dir = runs_dir / "tmp_scratch"
    for d in (docs_dir, runs_dir, maps_dir, scratch_dir):
        d.mkdir(parents=True, exist_ok=True)

    lock = json.loads((docs_dir / "phase6i_protocol_lock.json").read_text(encoding="utf-8"))
    assert hashlib.sha256((docs_dir / "phase6i_protocol.yaml").read_bytes()).hexdigest() == lock["protocol_sha256"]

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
    b_screw = build_b16384_bank_with_clean_s2(bb448, a_screw, train_by_cat["screw"], device)
    t_bank_screw = time.perf_counter() - t_prof0

    b_screw_gpu = [
        {**sc_d, "swin_bank": sc_d["swin_bank"].to(device), "cnn_bank": sc_d["cnn_bank"].to(device) if sc_d["cnn_bank"].numel() > 0 else sc_d["cnn_bank"], "source_img_idx": sc_d["source_img_idx"].to(device)}
        for sc_d in b_screw["scales"]
    ]
    recs_screw = sorted(train_by_cat["screw"], key=lambda x: str(x["sample_id"]))
    imgs_screw = torch.stack([tf448(Image.open(AD1_DIR / r["image_path"]).convert("RGB"), None)[0] for r in recs_screw], dim=0)

    torch.manual_seed(42)
    static_h = Scale2AdaptiveHead("static", bb448.cnn.out_channels[2], bb448.vit.out_channels[2]).to(device)
    ctrl_h = Scale2AdaptiveHead("adaptive", bb448.cnn.out_channels[2], bb448.vit.out_channels[2], hidden=32).to(device)
    rel_h = copy.deepcopy(ctrl_h).to(device)
    opt_s = torch.optim.AdamW(static_h.parameters(), lr=1e-3, weight_decay=1e-4)
    opt_c = torch.optim.AdamW(ctrl_h.parameters(), lr=1e-3, weight_decay=1e-4)
    opt_r = torch.optim.AdamW(rel_h.parameters(), lr=1e-3, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss()

    rng_p = random.Random(42)
    t_tr0 = time.perf_counter()
    for st in range(0, min(40, len(recs_screw)), 2):
        b_idxs = list(range(st, min(st + 2, len(recs_screw))))
        syn_i, syn_m, is_cl = [], [], []
        for bi in b_idxs:
            if rng_p.random() < 0.5:
                cor, m = generate_cutpaste(denormalize_imagenet(imgs_screw[bi]), rng_p)
                syn_i.append(_renormalize(cor)); syn_m.append(m.squeeze(0)); is_cl.append(False)
            else:
                syn_i.append(imgs_screw[bi]); syn_m.append(torch.zeros((448, 448), dtype=torch.float32)); is_cl.append(True)
        xb = torch.stack(syn_i, dim=0).to(device); mb = torch.stack(syn_m, dim=0).to(device)
        with torch.no_grad():
            cf, vf = bb448.extract_4scales(xb)
        for j, ex_i in enumerate(b_idxs):
            cm = b_screw["clean_m013"][ex_i] if is_cl[j] else None
            m013, dc2, dv2, qc2, qv2, hs, ws = _precompute_s2_step([c[j : j + 1] for c in cf], [v[j : j + 1] for v in vf], b_screw_gpu, ex_i, device, cached_m013=cm)
            p_star, rw = compute_reliability_target_28x28(
                dc2.min(dim=1).values.view(hs, ws), dv2.min(dim=1).values.view(hs, ws),
                b_screw["clean_dc2"][ex_i].to(device), b_screw["clean_dv2"][ex_i].to(device),
                b_screw["sigma_cnn2"], b_screw["sigma_swin2"], mb[j],
            )
            _train_step(static_h, opt_s, bce, m013, dc2, dv2, qc2, qv2, hs, ws, mb[j])
            _train_step(ctrl_h, opt_c, bce, m013, dc2, dv2, qc2, qv2, hs, ws, mb[j])
            _train_step(rel_h, opt_r, bce, m013, dc2, dv2, qc2, qv2, hs, ws, mb[j], p_star=p_star, rel_w=rw, lambda_rel=0.5)
    del b_screw_gpu
    t_40 = time.perf_counter() - t_tr0
    n_train_tot = sum(len(train_by_cat[c]) for c in PILOT_CATS)
    est_bank_sec = t_bank_screw * (n_train_tot / float(len(train_by_cat["screw"])))
    est_train_sec = (t_40 / 40.0) * n_train_tot * 5.0
    est_gpu_eval_sec = 120.0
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
    (docs_dir / "phase6i_profile.json").write_text(json.dumps(prof_info, indent=2), encoding="utf-8")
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
        banks_b[c] = build_b16384_bank_with_clean_s2(bb448, bank_a, train_by_cat[c], device)
        recs = sorted(train_by_cat[c], key=lambda x: str(x["sample_id"]))
        imgs_by_cat[c] = torch.stack([tf448(Image.open(AD1_DIR / r["image_path"]).convert("RGB"), None)[0] for r in recs], dim=0)

    # 3. Reset identically initialized heads & train matched 5 epochs
    torch.manual_seed(42)
    static_h = Scale2AdaptiveHead("static", bb448.cnn.out_channels[2], bb448.vit.out_channels[2]).to(device)
    ctrl_h = Scale2AdaptiveHead("adaptive", bb448.cnn.out_channels[2], bb448.vit.out_channels[2], hidden=32).to(device)
    rel_h = copy.deepcopy(ctrl_h).to(device)
    opt_s = torch.optim.AdamW(static_h.parameters(), lr=1e-3, weight_decay=1e-4)
    opt_c = torch.optim.AdamW(ctrl_h.parameters(), lr=1e-3, weight_decay=1e-4)
    opt_r = torch.optim.AdamW(rel_h.parameters(), lr=1e-3, weight_decay=1e-4)

    rng_tr = random.Random(42)
    np_rng_tr = np.random.Generator(np.random.PCG64(42))
    train_log = []
    train_cat_pref_dz: Dict[str, List[float]] = defaultdict(list)

    for ep in range(5):
        order = [(c, i) for c in PILOT_CATS for i in range(len(imgs_by_cat[c]))]
        perm = np_rng_tr.permutation(len(order))
        by_cat_idx: Dict[str, List[int]] = defaultdict(list)
        for pi in perm:
            c, i = order[int(pi)]
            by_cat_idx[c].append(i)
        ep_ls, ep_lc, ep_lr_bce, ep_lr_aux = [], [], [], []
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
                        cor, m = generate_cutpaste(denormalize_imagenet(imgs_by_cat[c][bi]), rng_tr)
                        syn_i.append(_renormalize(cor)); syn_m.append(m.squeeze(0)); is_cl.append(False)
                    else:
                        syn_i.append(imgs_by_cat[c][bi]); syn_m.append(torch.zeros((448, 448), dtype=torch.float32)); is_cl.append(True)
                xb = torch.stack(syn_i, dim=0).to(device); mb = torch.stack(syn_m, dim=0).to(device)
                with torch.no_grad():
                    cf, vf = bb448.extract_4scales(xb)
                for j, ex_i in enumerate(b_idxs):
                    cm = banks_b[c]["clean_m013"][ex_i] if is_cl[j] else None
                    m013, dc2, dv2, qc2, qv2, hs, ws = _precompute_s2_step([c_t[j : j + 1] for c_t in cf], [v_t[j : j + 1] for v_t in vf], b_scales, ex_i, device, cached_m013=cm)
                    p_star, rw = compute_reliability_target_28x28(
                        dc2.min(dim=1).values.view(hs, ws), dv2.min(dim=1).values.view(hs, ws),
                        banks_b[c]["clean_dc2"][ex_i].to(device), banks_b[c]["clean_dv2"][ex_i].to(device),
                        banks_b[c]["sigma_cnn2"], banks_b[c]["sigma_swin2"], mb[j],
                    )
                    if ep == 0 and not is_cl[j] and float(rw.sum().item()) > 0:
                        train_cat_pref_dz[c].append(float(((p_star - 0.5) * rw).sum().item() / (rw.sum().item() + 1e-6)))
                    ls, _ = _train_step(static_h, opt_s, bce, m013, dc2, dv2, qc2, qv2, hs, ws, mb[j])
                    lc, _ = _train_step(ctrl_h, opt_c, bce, m013, dc2, dv2, qc2, qv2, hs, ws, mb[j])
                    lrb, lra = _train_step(rel_h, opt_r, bce, m013, dc2, dv2, qc2, qv2, hs, ws, mb[j], p_star=p_star, rel_w=rw, lambda_rel=0.5)
                    ep_ls.append(ls); ep_lc.append(lc); ep_lr_bce.append(lrb); ep_lr_aux.append(lra)
            del b_scales
        train_log.append({
            "epoch": ep + 1,
            "static_loss": round(float(np.mean(ep_ls)), 5),
            "control_loss": round(float(np.mean(ep_lc)), 5),
            "rel_bce_loss": round(float(np.mean(ep_lr_bce)), 5),
            "rel_aux_loss": round(float(np.mean(ep_lr_aux)), 5),
            "static_alpha": round(float(torch.sigmoid(static_h.static_logit).item()), 5),
        })
        print(f"[TRAIN] ep={ep+1} {train_log[-1]}")

    torch.save(static_h.state_dict(), runs_dir / "static_s2.pt")
    torch.save(ctrl_h.state_dict(), runs_dir / "control_s2.pt")
    torch.save(rel_h.state_dict(), runs_dir / "reliability_s2.pt")
    static_h.eval(); ctrl_h.eval(); rel_h.eval()

    # 4. Compute train_nominal mean alpha for RELIABILITY_MEAN_S2 & product-specific constant preference
    rel_mean_by_cat, all_rel_vals = {}, []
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
                cat_vals.append(float(rel_h.compute_alpha(qc, qv, dc_min, dv_min).mean().item()))
                all_rel_vals.append(cat_vals[-1])
            rel_mean_by_cat[c] = float(np.mean(cat_vals))
    rel_global_mean = float(np.mean(all_rel_vals))
    train_const_pref = {c: ("CNN" if np.mean(train_cat_pref_dz[c]) >= 0.0 else "Swin") for c in PILOT_CATS}
    print("[TRAIN_CONST_PREF]", train_const_pref, "rel_global_mean=", round(rel_global_mean, 5))
    del imgs_by_cat

    # 5. Evaluate primary_2026 & secondary_7777 one category at a time
    static_alpha_val = float(torch.sigmoid(static_h.static_logit).item())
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
            m013_l, dc2_l, dv2_l, ctrl_a_l, rel_a_l = [], [], [], [], []

            for r in recs:
                pil_orig = Image.open(AD1_DIR / r["image_path"]).convert("RGB")
                ow, oh = pil_orig.size
                for kind in ("clean", "tiny_scar", "medium_patch"):
                    cor_pil, mask_nat = _generate_source_res_fixture(pil_orig, kind, py_rng, np_rng)
                    x448, _, _ = tf448(cor_pil, None)
                    with torch.no_grad():
                        cf, vf = bb448.extract_4scales(x448.unsqueeze(0).to(device))
                        m013, dc2, dv2, qc2, qv2, hs, ws = _precompute_s2_step(cf, vf, b_scales, None, device)
                        dc_min, dv_min = dc2.min(dim=1).values, dv2.min(dim=1).values
                        ctrl_a_l.append(ctrl_h.compute_alpha(qc2, qv2, dc_min, dv_min).cpu())
                        rel_a_l.append(rel_h.compute_alpha(qc2, qv2, dc_min, dv_min).cpu())
                    m013_l.append(m013.cpu()); dc2_l.append(dc2.cpu()); dv2_l.append(dv2.cpu())
                    sample_ids_rep.append(str(r["sample_id"])); kinds_list.append(kind)
                    orig_hws.append((oh, ow)); masks_native.append(mask_nat)
                    masks_448.append(cv2.resize(mask_nat.astype(np.float32), (448, 448), interpolation=cv2.INTER_NEAREST) > 0.5)

            perm_wk = build_within_kind_derangement(sample_ids_rep, kinds_list, seed=609)
            perm_6g = build_source_disjoint_derangement(sample_ids_rep, seed=607)
            n_tot = len(sample_ids_rep)
            arm_maps_448 = {a: [] for a in ALL_ARMS}
            arm_scores = {a: [] for a in ALL_ARMS}
            arm_maps_nat = {a: [] for a in ALL_ARMS}
            rel_ref_idx = []

            for i in range(n_tot):
                dc_i, dv_i, m013_i = dc2_l[i].to(device), dv2_l[i].to(device), m013_l[i].to(device)
                oh, ow = orig_hws[i]
                al_cfg = {
                    "B1_SWIN_ONLY_NN": torch.zeros(hs * ws, device=device),
                    "FIXED_0010_NN": torch.ones(hs * ws, device=device),
                    "STATIC_S2": torch.full((hs * ws,), static_alpha_val, device=device),
                    "CONTROL": ctrl_a_l[i].to(device),
                    "RELIABILITY_S2": rel_a_l[i].to(device),
                    "RELIABILITY_MEAN_S2": torch.full((hs * ws,), rel_global_mean, device=device),
                    "RELIABILITY_SHUFFLED_S2": rel_a_l[int(perm_wk[i])].to(device),
                    "RELIABILITY_SHUFFLED_6G_STYLE": rel_a_l[int(perm_6g[i])].to(device),
                }
                row = {"set": set_name, "category": c, "sample_id": sample_ids_rep[i], "kind": kinds_list[i]}
                if kinds_list[i] != "clean":
                    m448 = masks_448[i]
                    ca448 = F.interpolate(ctrl_a_l[i].view(1, 1, hs, ws), size=(448, 448), mode="bilinear", align_corners=False).squeeze().numpy()
                    ra448 = F.interpolate(rel_a_l[i].view(1, 1, hs, ws), size=(448, 448), mode="bilinear", align_corners=False).squeeze().numpy()
                    row["ctrl_alpha_in_mask"] = float(ca448[m448].mean()) if m448.any() else 0.0
                    row["rel_alpha_in_mask"] = float(ra448[m448].mean()) if m448.any() else 0.0
                for arm, al_v in al_cfg.items():
                    with torch.no_grad():
                        m2, r_idx = rel_h.fuse_scale2(dc_i, dv_i, al_v, hs, ws)
                        m448_arr = (m013_i + 0.25 * F.interpolate(m2, size=(448, 448), mode="bilinear", align_corners=False).squeeze(1).squeeze(0)).cpu().numpy().astype(np.float32)
                    if arm == "RELIABILITY_S2":
                        rel_ref_idx.append(r_idx.cpu().numpy().astype(np.int32))
                    sc = float(m448_arr.max())
                    mp_nat = cv2.resize(m448_arr, (ow, oh), interpolation=cv2.INTER_LINEAR).astype(np.float32)
                    arm_maps_448[arm].append(m448_arr); arm_maps_nat[arm].append(mp_nat); arm_scores[arm].append(sc)
                    row[f"score_{arm}"] = sc
                    if kinds_list[i] != "clean":
                        row[f"pix_ap_{arm}"] = float(average_precision_score(masks_native[i].ravel(), mp_nat.ravel()))
                all_per_img_rows.append(row)

            # Save lossless outputs incrementally per category
            npz_path = set_maps_dir / f"{c}_maps.npz"
            save_dict: Dict[str, np.ndarray] = {
                "sample_id": np.asarray(sample_ids_rep),
                "kind": np.asarray(kinds_list),
                "m013_448": np.stack([t.numpy().astype(np.float32) for t in m013_l], axis=0),
                "d_cnn_s2_28x28": np.stack([t.min(dim=1).values.numpy().reshape(hs, ws).astype(np.float32) for t in dc2_l], axis=0),
                "d_swin_s2_28x28": np.stack([t.min(dim=1).values.numpy().reshape(hs, ws).astype(np.float32) for t in dv2_l], axis=0),
                "control_alpha_28x28": np.stack([a.numpy().reshape(hs, ws).astype(np.float32) for a in ctrl_a_l], axis=0),
                "rel_alpha_28x28": np.stack([a.numpy().reshape(hs, ws).astype(np.float32) for a in rel_a_l], axis=0),
                "rel_ref_idx_28x28": np.stack(rel_ref_idx, axis=0),
            }
            for arm in ALL_ARMS:
                save_dict[f"map448_{arm}"] = np.stack(arm_maps_448[arm], axis=0)
            np.savez_compressed(npz_path, **save_dict)
            map_hashes[f"{set_name}/{c}_maps.npz"] = _sha256_file(npz_path)

            t_c0 = time.perf_counter()
            y_img = np.asarray([0 if k == "clean" else 1 for k in kinds_list], dtype=np.int32)
            tiny_idxs = [idx for idx, k in enumerate(kinds_list) if k in ("clean", "tiny_scar")]
            med_idxs = [idx for idx, k in enumerate(kinds_list) if k in ("clean", "medium_patch")]
            for arm in ALL_ARMS:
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
            del b_scales, m013_l, dc2_l, dv2_l, arm_maps_448, arm_maps_nat, masks_native, masks_448

    df_img = pd.DataFrame(all_per_img_rows)
    df_cat = pd.DataFrame(all_cat_rows)
    df_img.to_csv(runs_dir / "phase6i_per_image_results.csv", index=False)
    df_cat.to_csv(docs_dir / "phase6i_per_category_results.csv", index=False)
    macro = df_cat.groupby(["set", "arm"])[["image_auroc", "all_pixel_ap", "all_aupro_0_05", "tiny_pixel_ap", "tiny_aupro_0_05", "med_pixel_ap"]].mean().round(6)
    macro.to_csv(docs_dir / "phase6i_macro_summary.csv")

    m_prim = macro.loc["primary_2026"]
    adv_pass = (
        float(m_prim.loc["RELIABILITY_S2", "tiny_pixel_ap"]) >= float(m_prim.loc["FIXED_0010_NN", "tiny_pixel_ap"]) + 0.005
        and float(m_prim.loc["RELIABILITY_S2", "tiny_pixel_ap"]) >= float(m_prim.loc["STATIC_S2", "tiny_pixel_ap"]) + 0.005
        and float(m_prim.loc["RELIABILITY_S2", "tiny_pixel_ap"]) > float(m_prim.loc["RELIABILITY_MEAN_S2", "tiny_pixel_ap"])
        and float(m_prim.loc["RELIABILITY_S2", "tiny_pixel_ap"]) > float(m_prim.loc["RELIABILITY_SHUFFLED_S2", "tiny_pixel_ap"])
        and float(m_prim.loc["RELIABILITY_S2", "all_aupro_0_05"]) >= float(m_prim.loc["FIXED_0010_NN", "all_aupro_0_05"]) - 0.005
    )

    total_sec = time.perf_counter() - t_gpu0
    summary = {
        "total_runtime_sec": round(total_sec, 2),
        "cpu_aupro_scoring_sec": round(t_cpu_scoring, 2),
        "gpu_and_io_sec": round(total_sec - t_cpu_scoring, 2),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0, 2),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2),
        "train_log": train_log,
        "train_only_product_const_pref": train_const_pref,
        "static_alpha_final": round(static_alpha_val, 6),
        "rel_mean_global_alpha": round(rel_global_mean, 6),
        "rel_mean_per_cat_alpha": {k: round(v, 6) for k, v in rel_mean_by_cat.items()},
        "advancement_screen_passed": bool(adv_pass),
        "map_hashes": map_hashes,
    }
    (docs_dir / "phase6i_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[MACRO]\n", macro.to_string())
    print("[SUMMARY]", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

