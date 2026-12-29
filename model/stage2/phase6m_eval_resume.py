"""Resume Phase 6M evaluation from saved checkpoints and primary_2026 .npz maps using /dev/shm scratch."""
from __future__ import annotations

import json
import random
import resource
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

from model.data.transforms import PairedTransform
from model.stage2.aupro_bounded import compute_bounded_aupro
from model.stage2.phase6d_run_resolution import AlignedBackbonesRes, _generate_source_res_fixture
from model.stage2.phase6i_run import _sha256_file, build_within_kind_derangement
from model.stage2.phase6k_run import _precompute_k_step, build_b16384_bank_with_ctx
from model.stage2.phase6m_models import (
    LocalCrossAttnScale2Head,
    extract_4x4_cnn1_windows,
    extract_coarse_ctx_28x28,
)
from model.stage2.phase6m_run import M_ARMS, PILOT_CATS, ROOT_DIR, AD1_DIR, _descriptive_recall_at_5pct_fpr

TRAIN_LOG_FROM_RUN = [
    {"epoch": 1, "m_pool_bce": 0.28358, "m_pool_aux": 0.19851, "m_attn_bce": 0.28357, "m_attn_aux": 0.19856},
    {"epoch": 2, "m_pool_bce": 0.1448, "m_pool_aux": 0.16632, "m_attn_bce": 0.14479, "m_attn_aux": 0.16634},
    {"epoch": 3, "m_pool_bce": 0.11294, "m_pool_aux": 0.14593, "m_attn_bce": 0.11294, "m_attn_aux": 0.14591},
    {"epoch": 4, "m_pool_bce": 0.10608, "m_pool_aux": 0.15289, "m_attn_bce": 0.10609, "m_attn_aux": 0.15281},
    {"epoch": 5, "m_pool_bce": 0.10071, "m_pool_aux": 0.14566, "m_attn_bce": 0.1007, "m_attn_aux": 0.14577},
]
MA_GLOBAL_MEAN = 0.65929


def main() -> None:
    t0 = time.perf_counter()
    docs_dir = ROOT_DIR / "docs/phase6m"
    runs_dir = ROOT_DIR / "runs/phase6m"
    maps_dir = runs_dir / "maps"
    scratch_dir = Path("/dev/shm/phase6m_scratch")
    scratch_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p1 = json.loads((ROOT_DIR / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    train_by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    val_by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for s in p1["samples"]:
        if s["category"] in PILOT_CATS:
            if s["experimental_split"] == "train_nominal":
                train_by_cat[s["category"]].append(s)
            elif s["experimental_split"] == "val_nominal":
                val_by_cat[s["category"]].append(s)

    all_per_img_rows: List[Dict[str, Any]] = []
    all_cat_rows: List[Dict[str, Any]] = []
    map_hashes: Dict[str, str] = {}
    t_cpu_scoring = 0.0

    # 1. Score primary_2026 directly from saved .npz archives
    py_rng = random.Random(2026)
    np_rng = np.random.Generator(np.random.PCG64(2026))
    for c in PILOT_CATS:
        npz_path = maps_dir / "primary_2026" / f"{c}_maps.npz"
        map_hashes[f"primary_2026/{c}_maps.npz"] = _sha256_file(npz_path)
        npz = np.load(npz_path)
        sample_ids_rep = npz["sample_id"].tolist()
        kinds_list = npz["kind"].tolist()
        mpa_28 = npz["m_pool_alpha_28x28"]
        maa_28 = npz["m_attn_alpha_28x28"]

        recs = sorted(val_by_cat[c], key=lambda x: str(x["sample_id"]))
        orig_hws, masks_native, masks_448 = [], [], []
        for r in recs:
            pil_orig = Image.open(AD1_DIR / r["image_path"]).convert("RGB")
            ow, oh = pil_orig.size
            for kind in ("clean", "tiny_scar", "medium_patch"):
                _, mask_nat = _generate_source_res_fixture(pil_orig, kind, py_rng, np_rng)
                orig_hws.append((oh, ow))
                masks_native.append(mask_nat)
                masks_448.append(cv2.resize(mask_nat.astype(np.float32), (448, 448), interpolation=cv2.INTER_NEAREST) > 0.5)

        n_tot = len(sample_ids_rep)
        arm_maps_nat = {a: [] for a in M_ARMS}
        arm_scores = {a: [] for a in M_ARMS}

        for i in range(n_tot):
            oh, ow = orig_hws[i]
            row: Dict[str, Any] = {"set": "primary_2026", "category": c, "sample_id": sample_ids_rep[i], "kind": kinds_list[i]}
            if kinds_list[i] != "clean":
                m448 = masks_448[i]
                mpa448 = F.interpolate(torch.from_numpy(mpa_28[i]).view(1, 1, 28, 28), size=(448, 448), mode="bilinear", align_corners=False).squeeze().numpy()
                maa448 = F.interpolate(torch.from_numpy(maa_28[i]).view(1, 1, 28, 28), size=(448, 448), mode="bilinear", align_corners=False).squeeze().numpy()
                row["mp_alpha_in_mask"] = float(mpa448[m448].mean()) if m448.any() else 0.0
                row["ma_alpha_in_mask"] = float(maa448[m448].mean()) if m448.any() else 0.0
            for arm in M_ARMS:
                m448_arr = npz[f"map448_{arm}"][i]
                sc = float(m448_arr.max())
                mp_nat = cv2.resize(m448_arr, (ow, oh), interpolation=cv2.INTER_LINEAR).astype(np.float32)
                arm_maps_nat[arm].append(mp_nat)
                arm_scores[arm].append(sc)
                row[f"score_{arm}"] = sc
                if kinds_list[i] != "clean":
                    row[f"pix_ap_{arm}"] = float(average_precision_score(masks_native[i].ravel(), mp_nat.ravel()))
            all_per_img_rows.append(row)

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
                "set": "primary_2026", "category": c, "arm": arm,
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
        del npz, arm_maps_nat, masks_native, masks_448

    # 2. Evaluate secondary_7777 from saved checkpoints (compact .npz to respect 937 MB free disk)
    bb448 = AlignedBackbonesRes(img_size=448).to(device)
    tf448 = PairedTransform(profile="test", image_size=448)
    mp_h = LocalCrossAttnScale2Head("pool", bb448.cnn.out_channels[2], bb448.vit.out_channels[2], bb448.cnn.out_channels[1], d_proj=32, hidden=32).to(device)
    ma_h = LocalCrossAttnScale2Head("attn", bb448.cnn.out_channels[2], bb448.vit.out_channels[2], bb448.cnn.out_channels[1], d_proj=32, hidden=32).to(device)
    mp_h.load_state_dict(torch.load(runs_dir / "m_pool.pt", map_location=device, weights_only=True))
    ma_h.load_state_dict(torch.load(runs_dir / "m_attn.pt", map_location=device, weights_only=True))
    mp_h.eval(); ma_h.eval()

    py_rng = random.Random(7777)
    np_rng = np.random.Generator(np.random.PCG64(7777))
    sec_maps_dir = maps_dir / "secondary_7777"
    sec_maps_dir.mkdir(parents=True, exist_ok=True)

    for c in PILOT_CATS:
        bank_a = torch.load(ROOT_DIR / f"runs/phase6d/banks_448/{c}_paired_bank_448.pt", map_location="cpu", weights_only=False)
        bank_b = build_b16384_bank_with_ctx(bb448, bank_a, train_by_cat[c], device)
        b_scales = [
            {**sc_d, "swin_bank": sc_d["swin_bank"].to(device), "cnn_bank": sc_d["cnn_bank"].to(device) if sc_d["cnn_bank"].numel() > 0 else sc_d["cnn_bank"], "source_img_idx": sc_d["source_img_idx"].to(device)}
            for sc_d in bank_b["scales"]
        ]
        recs = sorted(val_by_cat[c], key=lambda x: str(x["sample_id"]))
        sample_ids_rep, kinds_list, orig_hws, masks_native, masks_448 = [], [], [], [], []
        m013_l, dc2_l, dv2_l, qc2_l, qv2_l, ft_l, cc_l = [], [], [], [], [], [], []
        mp_a_l, ma_a_l, ma_unif_l, ma_w_l = [], [], [], []
        valid_mask_cpu, coords_cpu = None, None

        for r in recs:
            pil_orig = Image.open(AD1_DIR / r["image_path"]).convert("RGB")
            ow, oh = pil_orig.size
            for kind in ("clean", "tiny_scar", "medium_patch"):
                cor_pil, mask_nat = _generate_source_res_fixture(pil_orig, kind, py_rng, np_rng)
                x448, _, _ = tf448(cor_pil, None)
                with torch.no_grad():
                    cf, vf = bb448.extract_4scales(x448.unsqueeze(0).to(device))
                    m013, _, dv3, dc2, dv2, qc2, qv2, hs, ws = _precompute_k_step(cf, vf, b_scales, None, device)
                    dc_min, dv_min = dc2.min(dim=1).values, dv2.min(dim=1).values
                    fine_tok, valid_m, coords = extract_4x4_cnn1_windows(cf[1])
                    coarse_ctx = extract_coarse_ctx_28x28(dv3)
                    valid_mask_cpu = valid_m.cpu()
                    coords_cpu = coords.cpu().numpy()
                    a_mp, _ = mp_h.compute_alpha(qc2, qv2, dc_min, dv_min, fine_tok, valid_m, coarse_ctx)
                    a_ma, w_ma = ma_h.compute_alpha(qc2, qv2, dc_min, dv_min, fine_tok, valid_m, coarse_ctx)
                    a_unif, _ = ma_h.compute_alpha(qc2, qv2, dc_min, dv_min, fine_tok, valid_m, coarse_ctx, override_attn=valid_m.float())
                m013_l.append(m013.cpu()); dc2_l.append(dc2.cpu()); dv2_l.append(dv2.cpu())
                qc2_l.append(qc2.cpu()); qv2_l.append(qv2.cpu()); ft_l.append(fine_tok.cpu()); cc_l.append(coarse_ctx.cpu())
                mp_a_l.append(a_mp.cpu()); ma_a_l.append(a_ma.cpu()); ma_unif_l.append(a_unif.cpu()); ma_w_l.append(w_ma.cpu())
                sample_ids_rep.append(str(r["sample_id"])); kinds_list.append(kind)
                orig_hws.append((oh, ow)); masks_native.append(mask_nat)
                masks_448.append(cv2.resize(mask_nat.astype(np.float32), (448, 448), interpolation=cv2.INTER_NEAREST) > 0.5)

        perm_wk = build_within_kind_derangement(sample_ids_rep, kinds_list, seed=609)
        n_tot = len(sample_ids_rep)
        arm_maps_nat = {a: [] for a in M_ARMS}
        arm_scores = {a: [] for a in M_ARMS}
        mp_maps_448, ma_maps_448, ma_ref_idx = [], [], []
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
                "M_ATTN_MEAN_S2": torch.full((hs * ws,), MA_GLOBAL_MEAN, device=device),
                "M_ATTN_SHUFFLED_S2": ma_a_l[int(perm_wk[i])].to(device),
            }
            row = {"set": "secondary_7777", "category": c, "sample_id": sample_ids_rep[i], "kind": kinds_list[i]}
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
                if arm == "M_POOL":
                    mp_maps_448.append(m448_arr)
                elif arm == "M_ATTN":
                    ma_maps_448.append(m448_arr)
                    ma_ref_idx.append(r_idx.cpu().numpy().astype(np.int32))
                sc = float(m448_arr.max())
                mp_nat = cv2.resize(m448_arr, (ow, oh), interpolation=cv2.INTER_LINEAR).astype(np.float32)
                arm_maps_nat[arm].append(mp_nat); arm_scores[arm].append(sc)
                row[f"score_{arm}"] = sc
                if kinds_list[i] != "clean":
                    row[f"pix_ap_{arm}"] = float(average_precision_score(masks_native[i].ravel(), mp_nat.ravel()))
            all_per_img_rows.append(row)

        npz_path = sec_maps_dir / f"{c}_maps.npz"
        np.savez_compressed(
            npz_path,
            sample_id=np.asarray(sample_ids_rep),
            kind=np.asarray(kinds_list),
            window_coords_784x16x2=coords_cpu,
            attn_weights_784x16=np.stack([w.numpy().astype(np.float32) for w in ma_w_l], axis=0),
            m_pool_alpha_28x28=np.stack([a.numpy().reshape(hs, ws).astype(np.float32) for a in mp_a_l], axis=0),
            m_attn_alpha_28x28=np.stack([a.numpy().reshape(hs, ws).astype(np.float32) for a in ma_a_l], axis=0),
            m_attn_ref_idx_28x28=np.stack(ma_ref_idx, axis=0),
            map448_M_POOL=np.stack(mp_maps_448, axis=0),
            map448_M_ATTN=np.stack(ma_maps_448, axis=0),
        )
        map_hashes[f"secondary_7777/{c}_maps.npz"] = _sha256_file(npz_path)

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
                "set": "secondary_7777", "category": c, "arm": arm,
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
        del bank_a, bank_b, b_scales, m013_l, dc2_l, dv2_l, qc2_l, qv2_l, ft_l, cc_l, arm_maps_nat, masks_native, masks_448

    shutil.rmtree(scratch_dir, ignore_errors=True)
    df_img = pd.DataFrame(all_per_img_rows)
    df_cat = pd.DataFrame(all_cat_rows)
    df_img.to_csv(runs_dir / "phase6m_per_image_results.csv", index=False)
    df_cat.to_csv(docs_dir / "phase6m_per_category_results.csv", index=False)
    macro_m = df_cat.groupby(["set", "arm"])[["image_auroc", "tiny_image_auroc", "med_image_auroc", "all_pixel_ap", "all_aupro_0_05", "tiny_pixel_ap", "tiny_aupro_0_05", "med_pixel_ap"]].mean().round(6)
    macro_m.to_csv(docs_dir / "phase6m_macro_summary.csv")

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

    summary = {
        "eval_resume_runtime_sec": round(time.perf_counter() - t0, 2),
        "cpu_aupro_scoring_sec": round(t_cpu_scoring, 2),
        "n_params_pool": sum(p.numel() for p in mp_h.parameters()),
        "n_params_attn": sum(p.numel() for p in ma_h.parameters()),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0, 2),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2),
        "train_log": TRAIN_LOG_FROM_RUN,
        "m_attn_mean_global_alpha": MA_GLOBAL_MEAN,
        "pooled_detection_stats": pooled_stats,
        "advancement_screen_passed": bool(adv_pass),
        "map_hashes": map_hashes,
    }
    (docs_dir / "phase6m_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[MACRO_M]\n", macro_m.to_string())
    print("[SUMMARY]", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

