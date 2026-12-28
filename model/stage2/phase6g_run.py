"""Phase 6G: Controlled scale-2 adaptive fusion at 448x448 with B_16384 paired normal banks."""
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
from model.stage2.phase6b_paired_fusion import _chunked_sq_dists
from model.stage2.phase6d_run_resolution import AlignedBackbonesRes, _generate_source_res_fixture
from model.stage2.phase6e_density_study import build_nested_448_banks_for_category, chunked_min_sq_dist
from model.stage2.phase6g_models import Scale2AdaptiveHead, build_source_disjoint_derangement
from model.stage2.synthetic import _renormalize, generate_cutpaste
from tests.test_phase6e_nested_banks import expand_2x2_nested_indices

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
AD1_DIR = ROOT_DIR / "mvtec_anomaly_detection"
PILOT_CATS = ["screw", "cable", "grid", "capsule", "wood"]
ALL_ARMS = [
    "B1_SWIN_ONLY_NN",
    "FIXED_0010_NN",
    "STATIC_S2",
    "ADAPTIVE_S2",
    "MEAN_S2",
    "SHUFFLED_S2",
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def build_b16384_bank_only(
    bb448: AlignedBackbonesRes,
    bank_a_4096: Dict[str, Any],
    train_samples: List[Dict[str, Any]],
    device: torch.device,
) -> Dict[str, Any]:
    """Build B_16384 (2x2 nested blocks) identically to Phase 6E, skipping C_4096_rand and unused CNN norms."""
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

        if s == 2:
            c_all = torch.cat(cnn_s2, dim=0)
            c_flat = c_all.reshape(n_imgs * p448, c_all.shape[2])
            cb = c_flat[sel_t].to(device)
            c_mins = [chunked_min_sq_dist(c_all[i].to(device), cb, sb, exclude_img_idx=i).mean().item() for i in range(n_imgs)]
            cb_cpu = cb.cpu()
            norm_c = float(np.mean(c_mins)) + 1e-6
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
    }


@torch.no_grad()
def _precompute_swin_013_and_scale2_dists(
    cf: List[torch.Tensor],
    vf: List[torch.Tensor],
    b_scales: List[Dict[str, Any]],
    exclude_img_idx: int | None,
    device: torch.device,
    cached_m013: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute Swin-only 0,1,3 sum map [B,448,448] and scale-2 [B,P,M] normalized CNN/Swin dists."""
    b = cf[0].shape[0]
    m_013_list = []
    dc2_list, dv2_list = [], []
    qc2_list, qv2_list = [], []

    for bi in range(b):
        if cached_m013 is not None:
            m_013_list.append(cached_m013.to(device))
        else:
            dv_ups = []
            for s in (0, 1, 3):
                sc_d = b_scales[s]
                hs, ws = vf[s].shape[2], vf[s].shape[3]
                qv = vf[s][bi].permute(1, 2, 0).reshape(-1, vf[s].shape[1])
                vb = sc_d["swin_bank"].to(device)
                sb = sc_d["source_img_idx"].to(device)
                raw_v = chunked_min_sq_dist(qv, vb, sb, exclude_img_idx=exclude_img_idx)
                dv_n = (raw_v / float(sc_d["norm_swin"])).view(1, 1, hs, ws)
                dv_ups.append(F.interpolate(dv_n, size=(448, 448), mode="bilinear", align_corners=False).squeeze())
            m_013_list.append(0.25 * (dv_ups[0] + dv_ups[1] + dv_ups[2]))

        sc2 = b_scales[2]
        qc = cf[2][bi].permute(1, 2, 0).reshape(-1, cf[2].shape[1])
        qv = vf[2][bi].permute(1, 2, 0).reshape(-1, vf[2].shape[1])
        cb = sc2["cnn_bank"].to(device)
        vb = sc2["swin_bank"].to(device)
        sb = sc2["source_img_idx"].to(device)
        if exclude_img_idx is not None:
            valid = sb != int(exclude_img_idx)
            cb = cb[valid]
            vb = vb[valid]
        dc2 = _chunked_sq_dists(qc, cb) / float(sc2["norm_cnn"])
        dv2 = _chunked_sq_dists(qv, vb) / float(sc2["norm_swin"])
        dc2_list.append(dc2)
        dv2_list.append(dv2)
        qc2_list.append(qc)
        qv2_list.append(qv)

    return (
        torch.stack(m_013_list, dim=0),
        torch.stack(dc2_list, dim=0),
        torch.stack(dv2_list, dim=0),
        torch.stack(qc2_list, dim=0),
        torch.stack(qv2_list, dim=0),
        torch.tensor([cf[2].shape[2], cf[2].shape[3]], dtype=torch.int64),
    )


def _train_step_head(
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
) -> float:
    b = m_013.shape[0]
    m2_ups = []
    for bi in range(b):
        dc_min = dc2[bi].min(dim=1).values
        dv_min = dv2[bi].min(dim=1).values
        alpha_p = head.compute_alpha(qc2[bi], qv2[bi], dc_min, dv_min)
        m2, _ = head.fuse_scale2(dc2[bi], dv2[bi], alpha_p, hs, ws)
        m2_ups.append(F.interpolate(m2, size=(448, 448), mode="bilinear", align_corners=False).squeeze(1).squeeze(0))
    fused = m_013 + 0.25 * torch.stack(m2_ups, dim=0)
    loss = bce((head.logit_scale * (fused - head.margin)).float(), mb.float())
    opt.zero_grad()
    loss.backward()
    opt.step()
    return float(loss.item())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile-only", action="store_true")
    args = parser.parse_args()

    docs_dir = ROOT_DIR / "docs/phase6g"
    runs_dir = ROOT_DIR / "runs/phase6g"
    maps_dir = runs_dir / "maps"
    scratch_dir = runs_dir / "tmp_scratch"
    for d in (docs_dir, runs_dir, maps_dir, scratch_dir):
        d.mkdir(parents=True, exist_ok=True)

    lock = json.loads((docs_dir / "phase6g_protocol_lock.json").read_text(encoding="utf-8"))
    assert hashlib.sha256((docs_dir / "phase6g_protocol.yaml").read_bytes()).hexdigest() == lock["protocol_sha256"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bb448 = AlignedBackbonesRes(img_size=448).to(device)
    tf448 = PairedTransform(profile="test", image_size=448)

    p1 = json.loads((ROOT_DIR / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    train_by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    val_by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    cat_id_map: Dict[str, int] = {}
    for s in p1["samples"]:
        if s["category"] in PILOT_CATS:
            cat_id_map[s["category"]] = int(s["category_id"])
            if s["experimental_split"] == "train_nominal":
                train_by_cat[s["category"]].append(s)
            elif s["experimental_split"] == "val_nominal":
                val_by_cat[s["category"]].append(s)

    # 1. Profile screw first
    t_prof0 = time.perf_counter()
    a_screw = torch.load(ROOT_DIR / "runs/phase6d/banks_448/screw_paired_bank_448.pt", map_location="cpu", weights_only=False)
    b_screw = build_b16384_bank_only(bb448, a_screw, train_by_cat["screw"], device)
    t_bank_screw = time.perf_counter() - t_prof0

    # Move screw banks to GPU once for the training profile loop
    b_screw_gpu = []
    for sc_d in b_screw["scales"]:
        b_screw_gpu.append({
            **sc_d,
            "swin_bank": sc_d["swin_bank"].to(device),
            "cnn_bank": sc_d["cnn_bank"].to(device) if sc_d["cnn_bank"].numel() > 0 else sc_d["cnn_bank"],
            "source_img_idx": sc_d["source_img_idx"].to(device),
        })

    # Profile 1 training epoch on screw (both STATIC_S2 and ADAPTIVE_S2)
    recs_screw = sorted(train_by_cat["screw"], key=lambda x: str(x["sample_id"]))
    imgs_screw = torch.stack([tf448(Image.open(AD1_DIR / r["image_path"]).convert("RGB"), None)[0] for r in recs_screw], dim=0)
    static_head = Scale2AdaptiveHead("static", bb448.cnn.out_channels[2], bb448.vit.out_channels[2]).to(device)
    adapt_head = Scale2AdaptiveHead("adaptive", bb448.cnn.out_channels[2], bb448.vit.out_channels[2], hidden=32).to(device)
    opt_s = torch.optim.AdamW(static_head.parameters(), lr=1e-3, weight_decay=1e-4)
    opt_a = torch.optim.AdamW(adapt_head.parameters(), lr=1e-3, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss()

    rng_prof = random.Random(42)
    t_tr0 = time.perf_counter()
    for st in range(0, min(40, len(recs_screw)), 2):
        b_idxs = list(range(st, min(st + 2, len(recs_screw))))
        syn_i, syn_m, is_cl = [], [], []
        for bi in b_idxs:
            if rng_prof.random() < 0.5:
                cor, m = generate_cutpaste(denormalize_imagenet(imgs_screw[bi]), rng_prof)
                syn_i.append(_renormalize(cor))
                syn_m.append(m.squeeze(0))
                is_cl.append(False)
            else:
                syn_i.append(imgs_screw[bi])
                syn_m.append(torch.zeros((448, 448), dtype=torch.float32))
                is_cl.append(True)
        xb = torch.stack(syn_i, dim=0).to(device)
        mb = torch.stack(syn_m, dim=0).to(device)
        with torch.no_grad():
            cf, vf = bb448.extract_4scales(xb)
        for j, ex_i in enumerate(b_idxs):
            cm = b_screw["clean_m013"][ex_i] if is_cl[j] else None
            m_013, dc2, dv2, qc2, qv2, hw = _precompute_swin_013_and_scale2_dists(
                [c[j : j + 1] for c in cf], [v[j : j + 1] for v in vf], b_screw_gpu, ex_i, device, cached_m013=cm
            )
            _train_step_head(static_head, opt_s, bce, m_013, dc2, dv2, qc2, qv2, int(hw[0]), int(hw[1]), mb[j : j + 1])
            _train_step_head(adapt_head, opt_a, bce, m_013, dc2, dv2, qc2, qv2, int(hw[0]), int(hw[1]), mb[j : j + 1])
    del b_screw_gpu
    t_40 = time.perf_counter() - t_tr0
    n_train_tot = sum(len(train_by_cat[c]) for c in PILOT_CATS)
    est_train_sec = (t_40 / 40.0) * n_train_tot * 5.0
    est_bank_sec = t_bank_screw * (n_train_tot / float(len(train_by_cat["screw"])))
    est_eval_sec = 160.0  # ~2.7 min for 2x 381 evals on 1 bank
    proj_min = (est_bank_sec + est_train_sec + est_eval_sec) / 60.0
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    prof_info = {
        "screw_bank_sec": round(t_bank_screw, 2),
        "screw_40img_train_sec": round(t_40, 2),
        "est_5cat_bank_sec": round(est_bank_sec, 1),
        "est_5cat_5ep_train_sec": round(est_train_sec, 1),
        "est_eval_sec": est_eval_sec,
        "projected_total_minutes": round(proj_min, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "peak_rss_mb": round(peak_rss_mb, 2),
    }
    print("[PROFILE]", json.dumps(prof_info))
    (docs_dir / "phase6g_profile.json").write_text(json.dumps(prof_info, indent=2), encoding="utf-8")
    if args.profile_only:
        return
    assert proj_min < 30.0, f"Projected {proj_min:.2f} min exceeds 30 GPU-min cap!"

    # 2. Build all 5 B_16384 banks in CPU RAM (~1.7 GB total)
    t_all0 = time.perf_counter()
    banks_b: Dict[str, Dict[str, Any]] = {"screw": b_screw}
    imgs_by_cat: Dict[str, torch.Tensor] = {"screw": imgs_screw}
    for c in PILOT_CATS:
        if c == "screw":
            continue
        bank_a = torch.load(ROOT_DIR / f"runs/phase6d/banks_448/{c}_paired_bank_448.pt", map_location="cpu", weights_only=False)
        bank_b = build_b16384_bank_only(bb448, bank_a, train_by_cat[c], device)
        banks_b[c] = bank_b
        recs = sorted(train_by_cat[c], key=lambda x: str(x["sample_id"]))
        imgs_by_cat[c] = torch.stack([tf448(Image.open(AD1_DIR / r["image_path"]).convert("RGB"), None)[0] for r in recs], dim=0)

    # 3. Reset fresh heads and train STATIC_S2 and ADAPTIVE_S2 identically for 5 epochs
    torch.manual_seed(42)
    static_head = Scale2AdaptiveHead("static", bb448.cnn.out_channels[2], bb448.vit.out_channels[2]).to(device)
    adapt_head = Scale2AdaptiveHead("adaptive", bb448.cnn.out_channels[2], bb448.vit.out_channels[2], hidden=32).to(device)
    opt_s = torch.optim.AdamW(static_head.parameters(), lr=1e-3, weight_decay=1e-4)
    opt_a = torch.optim.AdamW(adapt_head.parameters(), lr=1e-3, weight_decay=1e-4)
    rng_tr = random.Random(42)
    np_rng_tr = np.random.Generator(np.random.PCG64(42))

    train_log = []
    for ep in range(5):
        order = [(c, i) for c in PILOT_CATS for i in range(len(imgs_by_cat[c]))]
        perm = np_rng_tr.permutation(len(order))
        by_cat_idx: Dict[str, List[int]] = defaultdict(list)
        for pi in perm:
            c, i = order[int(pi)]
            by_cat_idx[c].append(i)
        ep_ls, ep_la = [], []
        for c in PILOT_CATS:
            idxs = by_cat_idx[c]
            b_scales = [
                {
                    **sc_d,
                    "swin_bank": sc_d["swin_bank"].to(device),
                    "cnn_bank": sc_d["cnn_bank"].to(device) if sc_d["cnn_bank"].numel() > 0 else sc_d["cnn_bank"],
                    "source_img_idx": sc_d["source_img_idx"].to(device),
                }
                for sc_d in banks_b[c]["scales"]
            ]
            for st in range(0, len(idxs), 2):
                b_idxs = idxs[st : st + 2]
                syn_i, syn_m, is_cl = [], [], []
                for bi in b_idxs:
                    if rng_tr.random() < 0.5:
                        cor, m = generate_cutpaste(denormalize_imagenet(imgs_by_cat[c][bi]), rng_tr)
                        syn_i.append(_renormalize(cor))
                        syn_m.append(m.squeeze(0))
                        is_cl.append(False)
                    else:
                        syn_i.append(imgs_by_cat[c][bi])
                        syn_m.append(torch.zeros((448, 448), dtype=torch.float32))
                        is_cl.append(True)
                xb = torch.stack(syn_i, dim=0).to(device)
                mb = torch.stack(syn_m, dim=0).to(device)
                with torch.no_grad():
                    cf, vf = bb448.extract_4scales(xb)
                for j, ex_i in enumerate(b_idxs):
                    cm = banks_b[c]["clean_m013"][ex_i] if is_cl[j] else None
                    m_013, dc2, dv2, qc2, qv2, hw = _precompute_swin_013_and_scale2_dists(
                        [c_t[j : j + 1] for c_t in cf], [v_t[j : j + 1] for v_t in vf], b_scales, ex_i, device, cached_m013=cm
                    )
                    ep_ls.append(_train_step_head(static_head, opt_s, bce, m_013, dc2, dv2, qc2, qv2, int(hw[0]), int(hw[1]), mb[j : j + 1]))
                    ep_la.append(_train_step_head(adapt_head, opt_a, bce, m_013, dc2, dv2, qc2, qv2, int(hw[0]), int(hw[1]), mb[j : j + 1]))
            del b_scales
        train_log.append({
            "epoch": ep + 1,
            "static_loss": round(float(np.mean(ep_ls)), 5),
            "adaptive_loss": round(float(np.mean(ep_la)), 5),
            "static_alpha": round(float(torch.sigmoid(static_head.static_logit).item()), 5),
        })
        print(f"[TRAIN] ep={ep+1} static_loss={train_log[-1]['static_loss']} adapt_loss={train_log[-1]['adaptive_loss']} static_alpha={train_log[-1]['static_alpha']}")

    torch.save(static_head.state_dict(), runs_dir / "static_s2.pt")
    torch.save(adapt_head.state_dict(), runs_dir / "adaptive_s2.pt")
    static_head.eval()
    adapt_head.eval()

    # 4. Compute train_nominal mean alpha_2 globally and per product (self-excluded)
    mean_alpha_by_cat: Dict[str, float] = {}
    all_alpha_vals = []
    with torch.no_grad():
        for c in PILOT_CATS:
            b_scales = [
                {
                    **sc_d,
                    "swin_bank": sc_d["swin_bank"].to(device),
                    "cnn_bank": sc_d["cnn_bank"].to(device) if sc_d["cnn_bank"].numel() > 0 else sc_d["cnn_bank"],
                    "source_img_idx": sc_d["source_img_idx"].to(device),
                }
                for sc_d in banks_b[c]["scales"]
            ]
            sc2 = b_scales[2]
            cb2 = sc2["cnn_bank"].to(device)
            vb2 = sc2["swin_bank"].to(device)
            sb2 = sc2["source_img_idx"].to(device)
            cat_vals = []
            for i in range(len(imgs_by_cat[c])):
                xb = imgs_by_cat[c][i : i + 1].to(device)
                cf, vf = bb448.extract_4scales(xb)
                qc = cf[2][0].permute(1, 2, 0).reshape(-1, cf[2].shape[1])
                qv = vf[2][0].permute(1, 2, 0).reshape(-1, vf[2].shape[1])
                valid = sb2 != int(i)
                dc_min = chunked_min_sq_dist(qc, cb2[valid]) / float(sc2["norm_cnn"])
                dv_min = chunked_min_sq_dist(qv, vb2[valid]) / float(sc2["norm_swin"])
                al = adapt_head.compute_alpha(qc, qv, dc_min, dv_min)
                cat_vals.append(float(al.mean().item()))
                all_alpha_vals.append(float(al.mean().item()))
            mean_alpha_by_cat[c] = float(np.mean(cat_vals))
    global_mean_alpha = float(np.mean(all_alpha_vals))
    print(f"[MEAN_S2] global={global_mean_alpha:.5f} per_cat={ {k: round(v, 5) for k, v in mean_alpha_by_cat.items()} }")

    del imgs_by_cat

    # 5. Evaluate primary (seed=2026) and secondary (seed=7777) dev sets one category at a time
    df6e = pd.read_csv(ROOT_DIR / "runs/phase6e/per_image_density_results.csv").set_index(["category", "sample_id", "kind"])
    static_alpha_val = float(torch.sigmoid(static_head.static_logit).item())

    all_per_img_rows = []
    all_cat_rows = []
    map_hashes = {}
    evidence_rows = []

    for set_name, seed_val in [("primary_2026", 2026), ("secondary_7777", 7777)]:
        py_rng = random.Random(seed_val)
        np_rng = np.random.Generator(np.random.PCG64(seed_val))
        set_maps_dir = maps_dir / set_name
        set_maps_dir.mkdir(parents=True, exist_ok=True)

        for c in PILOT_CATS:
            b_scales = [
                {
                    **sc_d,
                    "swin_bank": sc_d["swin_bank"].to(device),
                    "cnn_bank": sc_d["cnn_bank"].to(device) if sc_d["cnn_bank"].numel() > 0 else sc_d["cnn_bank"],
                    "source_img_idx": sc_d["source_img_idx"].to(device),
                }
                for sc_d in banks_b[c]["scales"]
            ]
            recs = sorted(val_by_cat[c], key=lambda x: str(x["sample_id"]))
            sample_ids_rep, kinds_list, orig_hws, masks_native = [], [], [], []
            m013_list, dc2_list, dv2_list, adapt_alphas_list = [], [], [], []

            for r in recs:
                pil_orig = Image.open(AD1_DIR / r["image_path"]).convert("RGB")
                ow, oh = pil_orig.size
                for kind in ("clean", "tiny_scar", "medium_patch"):
                    cor_pil, mask_nat = _generate_source_res_fixture(pil_orig, kind, py_rng, np_rng)
                    x448, _, _ = tf448(cor_pil, None)
                    with torch.no_grad():
                        cf, vf = bb448.extract_4scales(x448.unsqueeze(0).to(device))
                        m_013, dc2, dv2, qc2, qv2, hw = _precompute_swin_013_and_scale2_dists(cf, vf, b_scales, None, device)
                        dc_min = dc2[0].min(dim=1).values
                        dv_min = dv2[0].min(dim=1).values
                        al_adapt = adapt_head.compute_alpha(qc2[0], qv2[0], dc_min, dv_min).cpu()
                    m013_list.append(m_013[0].cpu())
                    dc2_list.append(dc2[0].cpu())
                    dv2_list.append(dv2[0].cpu())
                    adapt_alphas_list.append(al_adapt)
                    sample_ids_rep.append(str(r["sample_id"]))
                    kinds_list.append(kind)
                    orig_hws.append((oh, ow))
                    masks_native.append(mask_nat)

            hs, ws = int(hw[0]), int(hw[1])
            perm_shuf = build_source_disjoint_derangement(sample_ids_rep, seed=607)
            n_tot = len(sample_ids_rep)
            arm_maps_448: Dict[str, List[np.ndarray]] = {a: [] for a in ALL_ARMS}
            arm_scores: Dict[str, List[float]] = {a: [] for a in ALL_ARMS}
            arm_maps_native: Dict[str, List[np.ndarray]] = {a: [] for a in ALL_ARMS}
            ref_idx_adapt = []

            for i in range(n_tot):
                dc_i = dc2_list[i].to(device)
                dv_i = dv2_list[i].to(device)
                m013_i = m013_list[i].to(device)
                oh, ow = orig_hws[i]

                alpha_map_cfg = {
                    "B1_SWIN_ONLY_NN": torch.zeros(hs * ws, device=device),
                    "FIXED_0010_NN": torch.ones(hs * ws, device=device),
                    "STATIC_S2": torch.full((hs * ws,), static_alpha_val, device=device),
                    "ADAPTIVE_S2": adapt_alphas_list[i].to(device),
                    "MEAN_S2": torch.full((hs * ws,), global_mean_alpha, device=device),
                    "SHUFFLED_S2": adapt_alphas_list[int(perm_shuf[i])].to(device),
                }
                row = {"set": set_name, "category": c, "sample_id": sample_ids_rep[i], "kind": kinds_list[i]}
                for arm, al_vec in alpha_map_cfg.items():
                    with torch.no_grad():
                        m2, r_idx = adapt_head.fuse_scale2(dc_i, dv_i, al_vec, hs, ws)
                        m_448 = (m013_i + 0.25 * F.interpolate(m2, size=(448, 448), mode="bilinear", align_corners=False).squeeze(1).squeeze(0)).cpu().numpy().astype(np.float32)
                    if arm == "ADAPTIVE_S2":
                        ref_idx_adapt.append(r_idx.cpu().numpy().astype(np.int32))
                    sc = float(m_448.max())
                    mp_nat = cv2.resize(m_448, (ow, oh), interpolation=cv2.INTER_LINEAR).astype(np.float32)
                    arm_maps_448[arm].append(m_448)
                    arm_maps_native[arm].append(mp_nat)
                    arm_scores[arm].append(sc)
                    row[f"score_{arm}"] = sc
                    if kinds_list[i] != "clean":
                        row[f"pix_ap_{arm}"] = float(average_precision_score(masks_native[i].ravel(), mp_nat.ravel()))

                # Parity check against archived Phase 6E B_16384 on primary_2026
                if set_name == "primary_2026":
                    e_row = df6e.loc[(c, sample_ids_rep[i], kinds_list[i])]
                    assert abs(row["score_B1_SWIN_ONLY_NN"] - float(e_row["score_B_16384_B1_SWIN_ONLY_NN"])) < 1e-4
                    assert abs(row["score_FIXED_0010_NN"] - float(e_row["score_B_16384_FIXED_0010_NN"])) < 1e-4
                all_per_img_rows.append(row)

            # Save raw float32 448x448 maps + adaptive weights + ref indices incrementally per category
            npz_path = set_maps_dir / f"{c}_maps.npz"
            save_dict: Dict[str, np.ndarray] = {
                "sample_id": np.asarray(sample_ids_rep),
                "kind": np.asarray(kinds_list),
                "adaptive_alpha_28x28": np.stack([a.numpy().reshape(hs, ws).astype(np.float32) for a in adapt_alphas_list], axis=0),
                "adaptive_ref_idx_28x28": np.stack(ref_idx_adapt, axis=0),
            }
            for arm in ALL_ARMS:
                save_dict[f"map448_{arm}"] = np.stack(arm_maps_448[arm], axis=0)
            np.savez_compressed(npz_path, **save_dict)
            map_hashes[f"{set_name}/{c}_maps.npz"] = _sha256_file(npz_path)

            # Record representative helped/hurt/unchanged evidence IDs on primary_2026
            if set_name == "primary_2026":
                cat_def = [r for r in all_per_img_rows if r["set"] == set_name and r["category"] == c and r["kind"] != "clean"]
                cat_def_sorted = sorted(cat_def, key=lambda r: r["pix_ap_ADAPTIVE_S2"] - r["pix_ap_FIXED_0010_NN"])
                for tag, rec_ev in [("hurt", cat_def_sorted[0]), ("unchanged", cat_def_sorted[len(cat_def_sorted) // 2]), ("helped", cat_def_sorted[-1])]:
                    evidence_rows.append({
                        "category": c, "tag": tag, "sample_id": rec_ev["sample_id"], "kind": rec_ev["kind"],
                        "ap_FIXED_0010": round(rec_ev["pix_ap_FIXED_0010_NN"], 6),
                        "ap_STATIC_S2": round(rec_ev["pix_ap_STATIC_S2"], 6),
                        "ap_ADAPTIVE_S2": round(rec_ev["pix_ap_ADAPTIVE_S2"], 6),
                        "ap_MEAN_S2": round(rec_ev["pix_ap_MEAN_S2"], 6),
                        "ap_SHUFFLED_S2": round(rec_ev["pix_ap_SHUFFLED_S2"], 6),
                    })

            y_img = np.asarray([0 if k == "clean" else 1 for k in kinds_list], dtype=np.int32)
            tiny_idxs = [idx for idx, k in enumerate(kinds_list) if k in ("clean", "tiny_scar")]
            med_idxs = [idx for idx, k in enumerate(kinds_list) if k in ("clean", "medium_patch")]
            for arm in ALL_ARMS:
                sc_all = np.asarray(arm_scores[arm], dtype=np.float64)
                m_all = compute_bounded_aupro(((arm_maps_native[arm][j], masks_native[j]) for j in range(n_tot)), max_fpr=0.05, temp_root=scratch_dir, compute_ap=True)
                m_tiny = compute_bounded_aupro(((arm_maps_native[arm][j], masks_native[j]) for j in tiny_idxs), max_fpr=0.05, temp_root=scratch_dir, compute_ap=True)
                m_med = compute_bounded_aupro(((arm_maps_native[arm][j], masks_native[j]) for j in med_idxs), max_fpr=0.05, temp_root=scratch_dir, compute_ap=True)
                all_cat_rows.append({
                    "set": set_name, "category": c, "arm": arm,
                    "image_auroc": round(float(roc_auc_score(y_img, sc_all)), 6),
                    "all_pixel_ap": round(float(m_all["pixel_ap"]), 6),
                    "all_aupro_0_05": round(float(m_all["aupro"]), 6),
                    "tiny_pixel_ap": round(float(m_tiny["pixel_ap"]), 6),
                    "tiny_aupro_0_05": round(float(m_tiny["aupro"]), 6),
                    "med_pixel_ap": round(float(m_med["pixel_ap"]), 6),
                })

            del m013_list, dc2_list, dv2_list, arm_maps_448, arm_maps_native, masks_native

    df_img = pd.DataFrame(all_per_img_rows)
    df_cat = pd.DataFrame(all_cat_rows)
    df_img.to_csv(runs_dir / "phase6g_per_image_results.csv", index=False)
    df_cat.to_csv(docs_dir / "phase6g_per_category_results.csv", index=False)
    macro = df_cat.groupby(["set", "arm"])[["image_auroc", "all_pixel_ap", "all_aupro_0_05", "tiny_pixel_ap", "tiny_aupro_0_05", "med_pixel_ap"]].mean().round(6)
    macro.to_csv(docs_dir / "phase6g_macro_summary.csv")

    # Advancement screen check on primary_2026
    m_prim = macro.loc["primary_2026"]
    adv_pass = (
        float(m_prim.loc["ADAPTIVE_S2", "tiny_pixel_ap"]) >= float(m_prim.loc["FIXED_0010_NN", "tiny_pixel_ap"]) + 0.005
        and float(m_prim.loc["ADAPTIVE_S2", "tiny_pixel_ap"]) >= float(m_prim.loc["STATIC_S2", "tiny_pixel_ap"]) + 0.005
        and float(m_prim.loc["ADAPTIVE_S2", "tiny_pixel_ap"]) > float(m_prim.loc["MEAN_S2", "tiny_pixel_ap"])
        and float(m_prim.loc["ADAPTIVE_S2", "tiny_pixel_ap"]) > float(m_prim.loc["SHUFFLED_S2", "tiny_pixel_ap"])
        and float(m_prim.loc["ADAPTIVE_S2", "all_aupro_0_05"]) >= float(m_prim.loc["FIXED_0010_NN", "all_aupro_0_05"]) - 0.005
    )

    summary = {
        "total_runtime_sec": round(time.perf_counter() - t_all0, 2),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0, 2),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2),
        "train_log": train_log,
        "static_alpha_final": round(static_alpha_val, 6),
        "mean_s2_global_alpha": round(global_mean_alpha, 6),
        "mean_s2_per_cat_alpha": {k: round(v, 6) for k, v in mean_alpha_by_cat.items()},
        "advancement_screen_passed": bool(adv_pass),
        "map_hashes": map_hashes,
        "evidence_examples": evidence_rows,
    }
    (docs_dir / "phase6g_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[MACRO]\n", macro.to_string())
    print("[SUMMARY]", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

