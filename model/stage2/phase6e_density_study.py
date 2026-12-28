"""Phase 6E: 448x448 reference bank density study (4,096 vs 16,384 nested 2x2 blocks + 4,096 random-cell)."""
from __future__ import annotations

import hashlib
import json
import random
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
from model.stage2.phase6d_run_resolution import AlignedBackbonesRes, _generate_source_res_fixture
from tests.test_phase6e_nested_banks import expand_2x2_nested_indices

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
AD1_DIR = ROOT_DIR / "mvtec_anomaly_detection"
PILOT_CATS = ["screw", "cable", "grid", "capsule", "wood"]
ARMS = ["B0_CNN_ONLY_NN", "B1_SWIN_ONLY_NN", "FIXED_0010_NN"]
BANKS = ["A_4096", "B_16384", "C_4096_rand"]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def chunked_min_sq_dist(
    q: torch.Tensor,
    bank: torch.Tensor,
    bank_src: torch.Tensor | None = None,
    exclude_img_idx: int | None = None,
    patch_chunk: int = 512,
    bank_chunk: int = 4096,
) -> torch.Tensor:
    """Exact chunked 1-NN squared distance [P] without materializing full [P, M]."""
    p = q.shape[0]
    m = bank.shape[0]
    out_min = torch.full((p,), float("inf"), dtype=torch.float32, device=q.device)
    b_norm_all = (bank * bank).sum(dim=1)
    for b_st in range(0, m, bank_chunk):
        b_ed = min(m, b_st + bank_chunk)
        bc = bank[b_st:b_ed]
        bn = b_norm_all[b_st:b_ed]
        src_c = bank_src[b_st:b_ed] if bank_src is not None else None
        ex_mask = (src_c == int(exclude_img_idx)) if (src_c is not None and exclude_img_idx is not None) else None
        for p_st in range(0, p, patch_chunk):
            p_ed = min(p, p_st + patch_chunk)
            qc = q[p_st:p_ed]
            qn = (qc * qc).sum(dim=1, keepdim=True)
            d2 = torch.clamp(qn + bn.unsqueeze(0) - 2.0 * (qc @ bc.t()), min=0.0)
            if ex_mask is not None and ex_mask.any():
                d2[:, ex_mask] = float("inf")
            out_min[p_st:p_ed] = torch.minimum(out_min[p_st:p_ed], d2.min(dim=1).values)
    return out_min


@torch.no_grad()
def build_nested_448_banks_for_category(
    bb448: AlignedBackbonesRes,
    bank_a_4096: Dict[str, Any],
    train_samples: List[Dict[str, Any]],
    cat_id: int,
    device: torch.device,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Build B_16384 (2x2 blocks) and C_4096_rand (random cell per block) from identical train images."""
    tf448 = PairedTransform(profile="test", image_size=448)
    recs = sorted(train_samples, key=lambda x: str(x["sample_id"]))
    assert [r["sample_id"] for r in recs] == bank_a_4096["source_sample_ids"]
    n_imgs = len(recs)

    cnn_per_scale = [[] for _ in range(4)]
    swin_per_scale = [[] for _ in range(4)]
    for st in range(0, n_imgs, 4):
        br = recs[st : st + 4]
        imgs = torch.stack([tf448(Image.open(AD1_DIR / r["image_path"]).convert("RGB"), None)[0] for r in br], dim=0).to(device)
        cf, vf = bb448.extract_4scales(imgs)
        for s in range(4):
            cnn_per_scale[s].append(cf[s].permute(0, 2, 3, 1).reshape(len(br), -1, cf[s].shape[1]).cpu().float())
            swin_per_scale[s].append(vf[s].permute(0, 2, 3, 1).reshape(len(br), -1, vf[s].shape[1]).cpu().float())

    scales_b, scales_c = [], []
    for s in range(4):
        sc_a = bank_a_4096["scales"][s]
        h448, w448 = sc_a["grid"]
        p448 = h448 * w448
        sel_a = sc_a["selected_indices"]
        sel_b = expand_2x2_nested_indices(sel_a, h448, w448)
        assert set(sel_a.tolist()).issubset(set(sel_b.tolist()))

        # C_4096_rand: pick 1 of the 4 cells per block deterministically
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([605, int(cat_id), int(s)])))
        choices = rng.integers(0, 4, size=len(sel_a))
        img_i = sel_a // p448
        rem = sel_a % p448
        y0, x0 = rem // w448, rem % w448
        dy = choices // 2
        dx = choices % 2
        sel_c = img_i * p448 + (y0 + dy) * w448 + (x0 + dx)
        assert len(np.unique(sel_c)) == len(sel_a)

        c_all = torch.cat(cnn_per_scale[s], dim=0)
        v_all = torch.cat(swin_per_scale[s], dim=0)
        c_flat = c_all.reshape(n_imgs * p448, c_all.shape[2])
        v_flat = v_all.reshape(n_imgs * p448, v_all.shape[2])
        src_all = torch.arange(n_imgs, dtype=torch.int32).unsqueeze(1).expand(n_imgs, p448).reshape(-1)

        for target_list, sel_idx in [(scales_b, sel_b), (scales_c, sel_c)]:
            sel_t = torch.from_numpy(sel_idx).long()
            cb = c_flat[sel_t].to(device)
            vb = v_flat[sel_t].to(device)
            sb = src_all[sel_t].to(device)
            c_mins, v_mins = [], []
            for i in range(n_imgs):
                dc_m = chunked_min_sq_dist(c_all[i].to(device), cb, sb, exclude_img_idx=i)
                dv_m = chunked_min_sq_dist(v_all[i].to(device), vb, sb, exclude_img_idx=i)
                c_mins.append(dc_m.mean().item())
                v_mins.append(dv_m.mean().item())
            target_list.append({
                "scale": s, "grid": (h448, w448), "bank_patches": int(len(sel_idx)),
                "selected_indices": sel_idx.astype(np.int64), "source_img_idx": sb.cpu(),
                "cnn_bank": cb.cpu(), "swin_bank": vb.cpu(),
                "norm_cnn": float(np.mean(c_mins)) + 1e-6, "norm_swin": float(np.mean(v_mins)) + 1e-6,
            })

    meta = {"category": bank_a_4096["category"], "category_id": cat_id, "num_train_images": n_imgs, "source_sample_ids": bank_a_4096["source_sample_ids"]}
    return {**meta, "scales": scales_b}, {**meta, "scales": scales_c}


@torch.no_grad()
def score_image_across_banks(
    bb448: AlignedBackbonesRes,
    banks_dict: Dict[str, List[Dict[str, Any]]],
    x448: torch.Tensor,
    orig_hw: Tuple[int, int],
    device: torch.device,
) -> Dict[str, Any]:
    """Extract 448 features ONCE, score across A_4096, B_16384, C_4096_rand, and check raw 1-NN monotonicity."""
    cf, vf = bb448.extract_4scales(x448.unsqueeze(0).to(device))
    oh, ow = orig_hw
    res: Dict[str, Any] = {}
    raw_mins: Dict[str, Tuple[List[torch.Tensor], List[torch.Tensor]]] = {}

    for bk in BANKS:
        b_scales = banks_dict[bk]
        dc_ups, dv_ups = [], []
        raw_c_list, raw_v_list = [], []
        for s in range(4):
            sc_d = b_scales[s]
            hs, ws = cf[s].shape[2], cf[s].shape[3]
            qc = cf[s][0].permute(1, 2, 0).reshape(-1, cf[s].shape[1])
            qv = vf[s][0].permute(1, 2, 0).reshape(-1, vf[s].shape[1])
            raw_c = chunked_min_sq_dist(qc, sc_d["cnn_bank"].to(device))
            raw_v = chunked_min_sq_dist(qv, sc_d["swin_bank"].to(device))
            raw_c_list.append(raw_c.cpu())
            raw_v_list.append(raw_v.cpu())
            dc_n = (raw_c / float(sc_d["norm_cnn"])).view(1, 1, hs, ws)
            dv_n = (raw_v / float(sc_d["norm_swin"])).view(1, 1, hs, ws)
            dc_ups.append(F.interpolate(dc_n, size=(448, 448), mode="bilinear", align_corners=False).squeeze())
            dv_ups.append(F.interpolate(dv_n, size=(448, 448), mode="bilinear", align_corners=False).squeeze())
        raw_mins[bk] = (raw_c_list, raw_v_list)

        m_b0 = (0.25 * sum(dc_ups)).cpu().numpy().astype(np.float32)
        m_b1 = (0.25 * sum(dv_ups)).cpu().numpy().astype(np.float32)
        m_0010 = (0.25 * (dv_ups[0] + dv_ups[1] + dc_ups[2] + dv_ups[3])).cpu().numpy().astype(np.float32)
        for arm_k, m_sz in [("B0_CNN_ONLY_NN", m_b0), ("B1_SWIN_ONLY_NN", m_b1), ("FIXED_0010_NN", m_0010)]:
            res[(bk, arm_k)] = (
                float(m_sz.max()),
                cv2.resize(m_sz, (ow, oh), interpolation=cv2.INTER_LINEAR).astype(np.float32),
            )
        res[(bk, "raw_cnn_max")] = max(float(t.max()) for t in raw_c_list)
        res[(bk, "raw_swin_max")] = max(float(t.max()) for t in raw_v_list)

    # Verify raw exact 1-NN monotonicity: B_16384 <= A_4096 within FP32 rounding
    for s in range(4):
        assert torch.all(raw_mins["B_16384"][0][s] <= raw_mins["A_4096"][0][s] + 1e-3), f"CNN monotonicity violated at scale {s}"
        assert torch.all(raw_mins["B_16384"][1][s] <= raw_mins["A_4096"][1][s] + 1e-3), f"Swin monotonicity violated at scale {s}"
    return res


def main() -> None:
    docs_dir = ROOT_DIR / "docs/phase6e"
    runs_dir = ROOT_DIR / "runs/phase6e"
    fig_dir = docs_dir / "figures"
    scratch_dir = runs_dir / "tmp_scratch"
    for d in (docs_dir, runs_dir, fig_dir, scratch_dir):
        d.mkdir(parents=True, exist_ok=True)

    lock = json.loads((docs_dir / "phase6e_protocol_lock.json").read_text(encoding="utf-8"))
    assert _sha256_file(docs_dir / "phase6e_protocol.yaml") == lock["protocol_sha256"]

    p1 = json.loads((ROOT_DIR / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    train_by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    val_by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    cat_id_map: Dict[str, int] = {}
    for s in p1["samples"]:
        c = s["category"]
        if c in PILOT_CATS:
            cat_id_map[c] = int(s["category_id"])
            if s["experimental_split"] == "train_nominal":
                train_by_cat[c].append(s)
            elif s["experimental_split"] == "val_nominal":
                val_by_cat[c].append(s)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bb448 = AlignedBackbonesRes(448).to(device)
    tf448 = PairedTransform(profile="test", image_size=448)

    # 1. Profile screw first
    t_p0 = time.perf_counter()
    a_screw = torch.load(ROOT_DIR / "runs/phase6d/banks_448/screw_paired_bank_448.pt", map_location="cpu", weights_only=False)
    b_screw, c_screw = build_nested_448_banks_for_category(bb448, a_screw, train_by_cat["screw"], cat_id_map["screw"], device)
    dt_screw = time.perf_counter() - t_p0
    proj_min = (dt_screw * 5.0) / 60.0 + 6.0
    print(f"[PROFILE] screw 16384+4096_rand build: {dt_screw:.2f}s -> est total 5-cat study: {proj_min:.2f} min")
    assert proj_min < 28.0

    # 2. Evaluate one category at a time to bound host RAM
    py_rng = random.Random(2026)
    np_rng = np.random.Generator(np.random.PCG64(2026))
    per_img_rows = []
    cat_rows = []

    for c in PILOT_CATS:
        bank_a = a_screw if c == "screw" else torch.load(ROOT_DIR / f"runs/phase6d/banks_448/{c}_paired_bank_448.pt", map_location="cpu", weights_only=False)
        if c == "screw":
            bank_b, bank_c = b_screw, c_screw
        else:
            bank_b, bank_c = build_nested_448_banks_for_category(bb448, bank_a, train_by_cat[c], cat_id_map[c], device)
        banks_dict = {"A_4096": bank_a["scales"], "B_16384": bank_b["scales"], "C_4096_rand": bank_c["scales"]}

        recs = sorted(val_by_cat[c], key=lambda x: str(x["sample_id"]))
        masks_native, kinds_list = [], []
        preds_store = {(bk, arm): [] for bk in BANKS for arm in ARMS}
        scores_store = {(bk, arm): [] for bk in BANKS for arm in ARMS}
        raw_tails = {bk: {"cnn": [], "swin": []} for bk in BANKS}

        for r in recs:
            pil_orig = Image.open(AD1_DIR / r["image_path"]).convert("RGB")
            ow, oh = pil_orig.size
            for kind in ("clean", "tiny_scar", "medium_patch"):
                cor_pil, mask_nat = _generate_source_res_fixture(pil_orig, kind, py_rng, np_rng)
                x448, _, _ = tf448(cor_pil, None)
                out = score_image_across_banks(bb448, banks_dict, x448, (oh, ow), device)
                masks_native.append(mask_nat)
                kinds_list.append(kind)
                row = {"category": c, "sample_id": r["sample_id"], "kind": kind}
                for bk in BANKS:
                    if kind == "clean":
                        raw_tails[bk]["cnn"].append(out[(bk, "raw_cnn_max")])
                        raw_tails[bk]["swin"].append(out[(bk, "raw_swin_max")])
                    for arm in ARMS:
                        sc, mp = out[(bk, arm)]
                        scores_store[(bk, arm)].append(sc)
                        preds_store[(bk, arm)].append(mp)
                        row[f"score_{bk}_{arm}"] = sc
                        if kind != "clean":
                            row[f"pix_ap_{bk}_{arm}"] = float(average_precision_score(mask_nat.ravel(), mp.ravel()))
                per_img_rows.append(row)

        if c in ("screw", "capsule"):
            ci = next(idx for idx, k in enumerate(kinds_list) if k == "clean")
            fig, axes = plt.subplots(1, 3, figsize=(10, 3))
            axes[0].imshow(Image.open(AD1_DIR / recs[ci // 3]["image_path"]).convert("RGB").resize((448, 448))); axes[0].set_title(f"{c} Clean")
            axes[1].imshow(cv2.resize(preds_store[("A_4096", "B0_CNN_ONLY_NN")][ci], (448, 448)), cmap="inferno"); axes[1].set_title("B0 A_4096")
            axes[2].imshow(cv2.resize(preds_store[("B_16384", "B0_CNN_ONLY_NN")][ci], (448, 448)), cmap="inferno"); axes[2].set_title("B0 B_16384")
            for ax in axes:
                ax.axis("off")
            fig.tight_layout()
            fig.savefig(fig_dir / f"density_b0_{c}.png", dpi=150)
            plt.close(fig)

        y_img = np.asarray([0 if k == "clean" else 1 for k in kinds_list], dtype=np.int32)
        tiny_idxs = [idx for idx, k in enumerate(kinds_list) if k in ("clean", "tiny_scar")]
        med_idxs = [idx for idx, k in enumerate(kinds_list) if k in ("clean", "medium_patch")]

        for bk in BANKS:
            for arm in ARMS:
                sc_all = np.asarray(scores_store[(bk, arm)], dtype=np.float64)
                norm_sc = sc_all[y_img == 0]
                def_sc = sc_all[y_img == 1]
                m_all = compute_bounded_aupro(((preds_store[(bk, arm)][j], masks_native[j]) for j in range(len(masks_native))), max_fpr=0.05, temp_root=scratch_dir, compute_ap=True)
                m_tiny = compute_bounded_aupro(((preds_store[(bk, arm)][j], masks_native[j]) for j in tiny_idxs), max_fpr=0.05, temp_root=scratch_dir, compute_ap=True)
                m_med = compute_bounded_aupro(((preds_store[(bk, arm)][j], masks_native[j]) for j in med_idxs), max_fpr=0.05, temp_root=scratch_dir, compute_ap=True)
                cat_rows.append({
                    "category": c, "bank": bk, "arm": arm,
                    "image_auroc": round(float(roc_auc_score(y_img, sc_all)), 6),
                    "all_pixel_ap": round(float(m_all["pixel_ap"]), 6),
                    "all_aupro_0_05": round(float(m_all["aupro"]), 6),
                    "tiny_pixel_ap": round(float(m_tiny["pixel_ap"]), 6),
                    "tiny_aupro_0_05": round(float(m_tiny["aupro"]), 6),
                    "med_pixel_ap": round(float(m_med["pixel_ap"]), 6),
                    "clean_mean": round(float(norm_sc.mean()), 4), "clean_p95": round(float(np.quantile(norm_sc, 0.95)), 4), "clean_p99": round(float(np.quantile(norm_sc, 0.99)), 4),
                    "defect_mean": round(float(def_sc.mean()), 4), "raw_cnn_p99": round(float(np.quantile(raw_tails[bk]["cnn"], 0.99)), 4), "raw_swin_p99": round(float(np.quantile(raw_tails[bk]["swin"], 0.99)), 4),
                })

        del bank_a, bank_b, bank_c, banks_dict, preds_store

    df_pi = pd.DataFrame(per_img_rows)
    df_cat = pd.DataFrame(cat_rows)
    df_pi.to_csv(runs_dir / "per_image_density_results.csv", index=False)
    df_cat.to_csv(docs_dir / "phase6e_per_category_results.csv", index=False)
    macro = df_cat.groupby(["arm", "bank"])[["image_auroc", "all_pixel_ap", "all_aupro_0_05", "tiny_pixel_ap", "tiny_aupro_0_05", "med_pixel_ap", "clean_p99"]].mean().round(6)
    macro.to_csv(docs_dir / "phase6e_macro_summary.csv")

    # 2,000-replicate paired source-ID bootstrap (resampling source IDs within category, keeping all 3 variants together)
    boot_rng = np.random.default_rng(605)
    boot_b0_auroc_deltas = []
    boot_f0010_tiny_ap_deltas = []
    cat_sources = {c: sorted(df_pi[df_pi["category"] == c]["sample_id"].unique().tolist()) for c in PILOT_CATS}
    # Index rows by (category, sample_id)
    by_cat_sid = {(c, sid): df_pi[(df_pi["category"] == c) & (df_pi["sample_id"] == sid)] for c in PILOT_CATS for sid in cat_sources[c]}

    for _ in range(2000):
        b0_au_a, b0_au_b, f_tap_a, f_tap_b = [], [], [], []
        for c in PILOT_CATS:
            sids = cat_sources[c]
            drawn = boot_rng.choice(sids, size=len(sids), replace=True)
            sub = pd.concat([by_cat_sid[(c, s)] for s in drawn], ignore_index=True)
            y = (sub["kind"] != "clean").astype(int).values
            b0_au_a.append(roc_auc_score(y, sub["score_A_4096_B0_CNN_ONLY_NN"].values))
            b0_au_b.append(roc_auc_score(y, sub["score_B_16384_B0_CNN_ONLY_NN"].values))
            t_sub = sub[sub["kind"] == "tiny_scar"]
            f_tap_a.append(t_sub["pix_ap_A_4096_FIXED_0010_NN"].mean())
            f_tap_b.append(t_sub["pix_ap_B_16384_FIXED_0010_NN"].mean())
        boot_b0_auroc_deltas.append(float(np.mean(b0_au_b) - np.mean(b0_au_a)))
        boot_f0010_tiny_ap_deltas.append(float(np.mean(f_tap_b) - np.mean(f_tap_a)))

    summary = {
        "raw_1nn_monotonicity_verified": True,
        "macro_summary": macro.reset_index().to_dict(orient="records"),
        "bootstrap_2000": {
            "b0_image_auroc_16384_minus_4096": {
                "mean": round(float(np.mean(boot_b0_auroc_deltas)), 6),
                "ci95_low": round(float(np.quantile(boot_b0_auroc_deltas, 0.025)), 6),
                "ci95_high": round(float(np.quantile(boot_b0_auroc_deltas, 0.975)), 6),
            },
            "fixed0010_tiny_img_ap_16384_minus_4096": {
                "mean": round(float(np.mean(boot_f0010_tiny_ap_deltas)), 6),
                "ci95_low": round(float(np.quantile(boot_f0010_tiny_ap_deltas, 0.025)), 6),
                "ci95_high": round(float(np.quantile(boot_f0010_tiny_ap_deltas, 0.975)), 6),
            },
        },
        "peak_host_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0, 2),
    }
    (docs_dir / "phase6e_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("=== PHASE 6E MACRO SUMMARY ===")
    print(macro.to_string())
    print("\n=== BOOTSTRAP 2000 ===")
    print(json.dumps(summary["bootstrap_2000"], indent=2))


if __name__ == "__main__":
    main()

