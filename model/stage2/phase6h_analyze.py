"""Phase 6H: CPU-only mechanistic analysis of Phase 6G scale-2 adaptive gate."""
from __future__ import annotations

import hashlib
import json
import random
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

from model.stage2.aupro_bounded import compute_bounded_aupro
from model.stage2.phase6d_run_resolution import _generate_source_res_fixture
from model.stage2.phase6g_models import build_source_disjoint_derangement

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
AD1_DIR = ROOT_DIR / "mvtec_anomaly_detection"
PILOT_CATS = ["screw", "cable", "grid", "capsule", "wood"]


def decompose_gate_variance(alpha_maps: np.ndarray, categories: List[str], sample_ids: List[str]) -> Dict[str, float]:
    """Decompose total variance of alpha [N, H, W] into between-product, between-source, and within-image."""
    total_var = float(np.var(alpha_maps))
    img_means = alpha_maps.mean(axis=(1, 2))
    within_img_var = float(np.mean(np.var(alpha_maps, axis=(1, 2))))

    cat_arr = np.asarray(categories)
    uniq_cats = sorted(set(categories))
    cat_means = np.array([img_means[cat_arr == c].mean() for c in uniq_cats])
    cat_weights = np.array([np.sum(cat_arr == c) / len(categories) for c in uniq_cats])
    global_mean = float(np.sum(cat_weights * cat_means))
    between_product_var = float(np.sum(cat_weights * (cat_means - global_mean) ** 2))

    between_source_within_prod = 0.0
    for c in uniq_cats:
        cm = cat_arr == c
        c_sids = np.asarray(sample_ids)[cm]
        c_imeans = img_means[cm]
        src_means = [c_imeans[c_sids == s].mean() for s in sorted(set(c_sids.tolist()))]
        between_source_within_prod += float(np.sum(cm) / len(categories)) * float(np.var(src_means))

    return {
        "total_var": round(total_var, 8),
        "between_product_var": round(between_product_var, 8),
        "between_source_within_product_var": round(between_source_within_prod, 8),
        "within_image_spatial_var": round(within_img_var, 8),
        "frac_between_product": round(between_product_var / max(total_var, 1e-12), 4),
        "frac_between_source_within_product": round(between_source_within_prod / max(total_var, 1e-12), 4),
        "frac_within_image_spatial": round(within_img_var / max(total_var, 1e-12), 4),
    }


def upsample_alpha_to_native(alpha_28: np.ndarray, orig_hw: Tuple[int, int]) -> np.ndarray:
    """Apply exact Phase 6G locked geometry: bilinear(448, align_corners=False) -> cv2.INTER_LINEAR(ow, oh)."""
    oh, ow = orig_hw
    t = torch.from_numpy(alpha_28.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    up448 = F.interpolate(t, size=(448, 448), mode="bilinear", align_corners=False).squeeze().numpy().astype(np.float32)
    return cv2.resize(up448, (ow, oh), interpolation=cv2.INTER_LINEAR).astype(np.float32)


def main() -> None:
    docs_dir = ROOT_DIR / "docs/phase6h"
    fig_dir = docs_dir / "figures"
    scratch_dir = ROOT_DIR / "runs/phase6h/tmp_scratch"
    for d in (docs_dir, fig_dir, scratch_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Verify Phase 6G hashes & protocol lock
    g_lock = json.loads((ROOT_DIR / "docs/phase6g/phase6g_protocol_lock.json").read_text(encoding="utf-8"))
    assert hashlib.sha256((ROOT_DIR / "docs/phase6g/phase6g_protocol.yaml").read_bytes()).hexdigest() == g_lock["protocol_sha256"]
    g_summary = json.loads((ROOT_DIR / "docs/phase6g/phase6g_summary.json").read_text(encoding="utf-8"))
    for rel, exp_h in g_summary["map_hashes"].items():
        p = ROOT_DIR / "runs/phase6g/maps" / rel
        assert hashlib.sha256(p.read_bytes()).hexdigest() == exp_h
    df6g = pd.read_csv(ROOT_DIR / "runs/phase6g/phase6g_per_image_results.csv")

    p1 = json.loads((ROOT_DIR / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    val_by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for s in p1["samples"]:
        if s["category"] in PILOT_CATS and s["experimental_split"] == "val_nominal":
            val_by_cat[s["category"]].append(s)

    gate_cat_rows = []
    shuffle_audit_rows = []
    delta_alpha_records = []
    branch_choice_records = []
    medium_reg_records = []

    all_clean_alphas, all_clean_cats, all_clean_sids = [], [], []
    all_alphas, all_cats, all_sids = [], [], []
    clean_vs_corrupt_nonmask_corrs = {"tiny_scar": [], "medium_patch": []}

    for set_name, seed_val in [("primary_2026", 2026), ("secondary_7777", 7777)]:
        py_rng = random.Random(seed_val)
        np_rng = np.random.Generator(np.random.PCG64(seed_val))

        for c in PILOT_CATS:
            npz = np.load(ROOT_DIR / f"runs/phase6g/maps/{set_name}/{c}_maps.npz")
            sample_ids = npz["sample_id"].tolist()
            kinds = npz["kind"].tolist()
            alphas_28 = npz["adaptive_alpha_28x28"]  # [N, 28, 28]
            m_b1_448 = npz["map448_B1_SWIN_ONLY_NN"]
            m_fix_448 = npz["map448_FIXED_0010_NN"]
            m_adp_448 = npz["map448_ADAPTIVE_S2"]

            # Verify SHUFFLED_S2 derangement properties
            perm_shuf = build_source_disjoint_derangement(sample_ids, seed=607)
            same_source_pairs = sum(1 for i, j in enumerate(perm_shuf) if sample_ids[int(j)] == sample_ids[i])
            same_kind_pairs = sum(1 for i, j in enumerate(perm_shuf) if kinds[int(j)] == kinds[i])
            shuffle_audit_rows.append({
                "set": set_name, "category": c, "n": len(sample_ids),
                "same_source_pairs": int(same_source_pairs),
                "same_kind_pairs": int(same_kind_pairs),
                "frac_same_kind": round(same_kind_pairs / float(len(sample_ids)), 4),
            })

            # Reconstruct exact native masks (CPU-only, identical RNG)
            recs = sorted(val_by_cat[c], key=lambda x: str(x["sample_id"]))
            masks_nat, masks_448, orig_hws = [], [], []
            idx_check = 0
            for r in recs:
                pil_orig = Image.open(AD1_DIR / r["image_path"]).convert("RGB")
                ow, oh = pil_orig.size
                for kind in ("clean", "tiny_scar", "medium_patch"):
                    assert sample_ids[idx_check] == str(r["sample_id"])
                    assert kinds[idx_check] == kind
                    _, mask_nat = _generate_source_res_fixture(pil_orig, kind, py_rng, np_rng)
                    masks_nat.append(mask_nat)
                    m448 = cv2.resize(mask_nat.astype(np.float32), (448, 448), interpolation=cv2.INTER_NEAREST) > 0.5
                    masks_448.append(m448)
                    orig_hws.append((oh, ow))
                    idx_check += 1

            # Evaluate raw alpha_2 as an anomaly map
            alpha_nat_list = [upsample_alpha_to_native(alphas_28[i], orig_hws[i]) for i in range(len(sample_ids))]
            alpha_scores = np.asarray([float(a.max()) for a in alpha_nat_list], dtype=np.float64)
            y_img = np.asarray([0 if k == "clean" else 1 for k in kinds], dtype=np.int32)
            tiny_idxs = [i for i, k in enumerate(kinds) if k in ("clean", "tiny_scar")]
            med_idxs = [i for i, k in enumerate(kinds) if k in ("clean", "medium_patch")]

            m_all = compute_bounded_aupro(((alpha_nat_list[j], masks_nat[j]) for j in range(len(sample_ids))), max_fpr=0.05, temp_root=scratch_dir, compute_ap=True)
            m_tiny = compute_bounded_aupro(((alpha_nat_list[j], masks_nat[j]) for j in tiny_idxs), max_fpr=0.05, temp_root=scratch_dir, compute_ap=True)
            m_med = compute_bounded_aupro(((alpha_nat_list[j], masks_nat[j]) for j in med_idxs), max_fpr=0.05, temp_root=scratch_dir, compute_ap=True)
            clean_a = np.stack([alphas_28[i] for i, k in enumerate(kinds) if k == "clean"], axis=0)
            gate_cat_rows.append({
                "set": set_name, "category": c,
                "gate_image_auroc": round(float(roc_auc_score(y_img, alpha_scores)), 6),
                "gate_all_pixel_ap": round(float(m_all["pixel_ap"]), 6),
                "gate_all_aupro_0_05": round(float(m_all["aupro"]), 6),
                "gate_tiny_pixel_ap": round(float(m_tiny["pixel_ap"]), 6),
                "gate_tiny_aupro_0_05": round(float(m_tiny["aupro"]), 6),
                "gate_med_pixel_ap": round(float(m_med["pixel_ap"]), 6),
                "clean_alpha_mean": round(float(clean_a.mean()), 5),
                "clean_alpha_p95": round(float(np.quantile(clean_a, 0.95)), 5),
                "clean_alpha_p99": round(float(np.quantile(clean_a, 0.99)), 5),
                "clean_alpha_max": round(float(clean_a.max()), 5),
            })

            if set_name == "primary_2026":
                for i in range(len(sample_ids)):
                    all_alphas.append(alphas_28[i]); all_cats.append(c); all_sids.append(sample_ids[i])
                    if kinds[i] == "clean":
                        all_clean_alphas.append(alphas_28[i]); all_clean_cats.append(c); all_clean_sids.append(sample_ids[i])

            # Paired clean vs tiny_scar/medium_patch analysis & output-level branch choice
            sub_df = df6g[(df6g["set"] == set_name) & (df6g["category"] == c)].set_index(["sample_id", "kind"])
            for s_idx in range(0, len(sample_ids), 3):
                # clean=s_idx, tiny=s_idx+1, medium=s_idx+2
                sid = sample_ids[s_idx]
                a_clean_28 = alphas_28[s_idx]
                a_clean_448 = F.interpolate(torch.from_numpy(a_clean_28).unsqueeze(0).unsqueeze(0), size=(448, 448), mode="bilinear", align_corners=False).squeeze().numpy()
                for offset, kind in [(1, "tiny_scar"), (2, "medium_patch")]:
                    j = s_idx + offset
                    m448 = masks_448[j]
                    a_cor_28 = alphas_28[j]
                    a_cor_448 = F.interpolate(torch.from_numpy(a_cor_28).unsqueeze(0).unsqueeze(0), size=(448, 448), mode="bilinear", align_corners=False).squeeze().numpy()
                    da_448 = a_cor_448 - a_clean_448
                    if m448.any():
                        da_in = float(da_448[m448].mean())
                        a_in = float(a_cor_448[m448].mean())
                        frac_gt_05 = float((a_cor_448[m448] > 0.5).mean())
                    else:
                        da_in, a_in, frac_gt_05 = 0.0, 0.0, 0.0
                    da_out = float(da_448[~m448].mean())
                    a_out = float(a_cor_448[~m448].mean())
                    delta_alpha_records.append({
                        "set": set_name, "category": c, "sample_id": sid, "kind": kind,
                        "alpha_in_mask": a_in, "alpha_out_mask": a_out,
                        "delta_alpha_in_mask": da_in, "delta_alpha_out_mask": da_out,
                        "frac_mask_alpha_gt_0_5": frac_gt_05,
                    })

                    if set_name == "primary_2026" and np.std(a_clean_448[~m448]) > 1e-8 and np.std(a_cor_448[~m448]) > 1e-8:
                        clean_vs_corrupt_nonmask_corrs[kind].append(float(np.corrcoef(a_clean_448[~m448], a_cor_448[~m448])[0, 1]))

                    # Output-level proxy branch separation: defect mean - non-mask mean
                    b1_j, fix_j, adp_j = m_b1_448[j], m_fix_448[j], m_adp_448[j]
                    sep_b1 = float(b1_j[m448].mean() - b1_j[~m448].mean()) if m448.any() else 0.0
                    sep_fix = float(fix_j[m448].mean() - fix_j[~m448].mean()) if m448.any() else 0.0
                    ap_b1 = float(sub_df.loc[(sid, kind), "pix_ap_B1_SWIN_ONLY_NN"])
                    ap_fix = float(sub_df.loc[(sid, kind), "pix_ap_FIXED_0010_NN"])
                    ap_adp = float(sub_df.loc[(sid, kind), "pix_ap_ADAPTIVE_S2"])
                    branch_choice_records.append({
                        "set": set_name, "category": c, "sample_id": sid, "kind": kind,
                        "alpha_in_mask": a_in, "delta_alpha_in_mask": da_in,
                        "sep_b1_proxy": sep_b1, "sep_fix_proxy": sep_fix,
                        "cnn_adv_sep": sep_fix - sep_b1,
                        "ap_b1": ap_b1, "ap_fix": ap_fix, "ap_adp": ap_adp,
                        "cnn_adv_ap": ap_fix - ap_b1,
                    })

                    if kind == "medium_patch":
                        medium_reg_records.append({
                            "set": set_name, "category": c, "sample_id": sid,
                            "ap_fix": ap_fix, "ap_adp": ap_adp, "ap_diff": ap_adp - ap_fix,
                            "frac_mask_alpha_gt_0_5": frac_gt_05,
                            "adp_in_mean": float(adp_j[m448].mean()), "fix_in_mean": float(fix_j[m448].mean()),
                            "adp_out_p99": float(np.quantile(adp_j[~m448], 0.99)), "fix_out_p99": float(np.quantile(fix_j[~m448], 0.99)),
                            "adp_max": float(adp_j.max()), "fix_max": float(fix_j.max()),
                        })

            del npz, m_b1_448, m_fix_448, m_adp_448, alpha_nat_list, masks_nat, masks_448

    # Save gate-only summary & shuffle audit
    df_gate_cat = pd.DataFrame(gate_cat_rows)
    df_gate_cat.to_csv(docs_dir / "phase6h_gate_only_per_category.csv", index=False)
    gate_macro = df_gate_cat.groupby("set")[["gate_image_auroc", "gate_all_pixel_ap", "gate_all_aupro_0_05", "gate_tiny_pixel_ap", "gate_tiny_aupro_0_05", "gate_med_pixel_ap", "clean_alpha_mean", "clean_alpha_p99"]].mean().round(6)
    gate_macro.to_csv(docs_dir / "phase6h_gate_only_macro.csv")
    pd.DataFrame(shuffle_audit_rows).to_csv(docs_dir / "phase6h_shuffle_audit.csv", index=False)

    # Variance decomposition
    var_clean = decompose_gate_variance(np.stack(all_clean_alphas, axis=0), all_clean_cats, all_clean_sids)
    var_all = decompose_gate_variance(np.stack(all_alphas, axis=0), all_cats, all_sids)

    # Distributions of delta_alpha inside vs outside mask
    df_da = pd.DataFrame(delta_alpha_records)
    da_stats = {}
    for set_name in ("primary_2026", "secondary_7777"):
        da_stats[set_name] = {}
        for kind in ("tiny_scar", "medium_patch"):
            sub = df_da[(df_da["set"] == set_name) & (df_da["kind"] == kind)]
            da_stats[set_name][kind] = {
                "n": int(len(sub)),
                "alpha_in_mean": round(float(sub["alpha_in_mask"].mean()), 4),
                "alpha_in_median": round(float(sub["alpha_in_mask"].median()), 4),
                "alpha_in_iqr": [round(float(sub["alpha_in_mask"].quantile(0.25)), 4), round(float(sub["alpha_in_mask"].quantile(0.75)), 4)],
                "alpha_out_mean": round(float(sub["alpha_out_mask"].mean()), 4),
                "delta_in_mean": round(float(sub["delta_alpha_in_mask"].mean()), 4),
                "delta_in_p90": round(float(sub["delta_alpha_in_mask"].quantile(0.90)), 4),
                "delta_out_mean": round(float(sub["delta_alpha_out_mask"].mean()), 4),
                "frac_mask_alpha_gt_0_5_mean": round(float(sub["frac_mask_alpha_gt_0_5"].mean()), 4),
            }

    # Branch-choice quadrants & correlation (output-level proxies)
    df_bc = pd.DataFrame(branch_choice_records)
    bc_summary = {}
    for set_name in ("primary_2026", "secondary_7777"):
        bc_summary[set_name] = {}
        for kind in ("tiny_scar", "medium_patch"):
            sub = df_bc[(df_bc["set"] == set_name) & (df_bc["kind"] == kind)]
            neither = (sub[["ap_b1", "ap_fix"]].max(axis=1) < 0.10)
            valid = sub[~neither]
            cnn_better = valid["cnn_adv_ap"] > 0
            gate_cnn = valid["alpha_in_mask"] > 0.5
            q_cnn_right = int((cnn_better & gate_cnn).sum())
            q_swin_right = int((~cnn_better & ~gate_cnn).sum())
            q_wrong = int((cnn_better != gate_cnn).sum())
            corr_raw = float(np.corrcoef(sub["alpha_in_mask"], sub["cnn_adv_sep"])[0, 1])
            # Within-category demeaned correlation (controlling for product)
            a_dem = sub["alpha_in_mask"] - sub.groupby("category")["alpha_in_mask"].transform("mean")
            adv_dem = sub["cnn_adv_sep"] - sub.groupby("category")["cnn_adv_sep"].transform("mean")
            corr_within_cat = float(np.corrcoef(a_dem, adv_dem)[0, 1])
            bc_summary[set_name][kind] = {
                "n": int(len(sub)),
                "neither_useful_lt_0_10": int(neither.sum()),
                "cnn_helps_gate_favors_cnn": q_cnn_right,
                "swin_helps_gate_favors_swin": q_swin_right,
                "gate_wrong_choice": q_wrong,
                "corr_alpha_vs_cnn_adv_sep_raw": round(corr_raw, 4),
                "corr_alpha_vs_cnn_adv_sep_within_product": round(corr_within_cat, 4),
            }

    # Medium-defect regression breakdown
    df_mr = pd.DataFrame(medium_reg_records)
    mr_summary = {}
    for set_name in ("primary_2026", "secondary_7777"):
        sub = df_mr[df_mr["set"] == set_name]
        mr_summary[set_name] = {
            "mean_per_source_ap_diff": round(float(sub["ap_diff"].mean()), 6),
            "mean_frac_mask_alpha_gt_0_5": round(float(sub["frac_mask_alpha_gt_0_5"].mean()), 4),
            "corr_ap_diff_vs_mask_coverage": round(float(np.corrcoef(sub["ap_diff"], sub["frac_mask_alpha_gt_0_5"])[0, 1]), 4),
            "mean_adp_in_mask": round(float(sub["adp_in_mean"].mean()), 4),
            "mean_fix_in_mask": round(float(sub["fix_in_mean"].mean()), 4),
            "mean_adp_out_p99": round(float(sub["adp_out_p99"].mean()), 4),
            "mean_fix_out_p99": round(float(sub["fix_out_p99"].mean()), 4),
        }

    # Render 3 representative figures (helped, hurt, unchanged from primary_2026)
    ex_picks = [
        ("helped", "screw", "mvtec_ad1:screw:train/good/286.png", "medium_patch"),
        ("hurt", "wood", "mvtec_ad1:wood:train/good/232.png", "medium_patch"),
        ("unchanged", "grid", "mvtec_ad1:grid:train/good/076.png", "medium_patch"),
    ]
    # Load only needed categories for figures
    py_rng_fig = random.Random(2026)
    np_rng_fig = np.random.Generator(np.random.PCG64(2026))
    fig_masks = {}
    for c in PILOT_CATS:
        recs = sorted(val_by_cat[c], key=lambda x: str(x["sample_id"]))
        for r in recs:
            pil_orig = Image.open(AD1_DIR / r["image_path"]).convert("RGB")
            for kind in ("clean", "tiny_scar", "medium_patch"):
                cor_pil, mask_nat = _generate_source_res_fixture(pil_orig, kind, py_rng_fig, np_rng_fig)
                if (c, str(r["sample_id"]), kind) in {(x[1], x[2], x[3]) for x in ex_picks}:
                    fig_masks[(c, str(r["sample_id"]), kind)] = (cor_pil.resize((448, 448)), cv2.resize(mask_nat.astype(np.float32), (448, 448), interpolation=cv2.INTER_NEAREST))

    for tag, c, sid, kind in ex_picks:
        npz = np.load(ROOT_DIR / f"runs/phase6g/maps/primary_2026/{c}_maps.npz")
        sids_l, kinds_l = npz["sample_id"].tolist(), npz["kind"].tolist()
        j = next(idx for idx in range(len(sids_l)) if sids_l[idx] == sid and kinds_l[idx] == kind)
        cor_img, m448 = fig_masks[(c, sid, kind)]
        fig, axes = plt.subplots(1, 5, figsize=(16, 3.2))
        axes[0].imshow(cor_img); axes[0].contour(m448, levels=[0.5], colors="lime", linewidths=1); axes[0].set_title(f"{tag}: {c} ({kind})")
        axes[1].imshow(npz["map448_B1_SWIN_ONLY_NN"][j], cmap="inferno"); axes[1].set_title("B1 (Swin)")
        axes[2].imshow(npz["map448_FIXED_0010_NN"][j], cmap="inferno"); axes[2].set_title("FIXED_0010 (CNN@S2)")
        axes[3].imshow(npz["map448_ADAPTIVE_S2"][j], cmap="inferno"); axes[3].set_title("ADAPTIVE_S2")
        im4 = axes[4].imshow(npz["adaptive_alpha_28x28"][j], cmap="viridis", vmin=0.0, vmax=1.0); axes[4].set_title("Gate alpha_2 (28x28)")
        plt.colorbar(im4, ax=axes[4], fraction=0.046, pad=0.04)
        for ax in axes:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(fig_dir / f"phase6h_{tag}_{c}.png", dpi=150)
        plt.close(fig)

    summary_out = {
        "gate_only_macro": gate_macro.reset_index().to_dict(orient="records"),
        "variance_decomposition_clean": var_clean,
        "variance_decomposition_all": var_all,
        "clean_vs_corrupt_nonmask_alpha_corr_mean": {k: round(float(np.mean(v)), 4) for k, v in clean_vs_corrupt_nonmask_corrs.items()},
        "delta_alpha_distributions": da_stats,
        "branch_choice_proxy_analysis": bc_summary,
        "medium_defect_regression_analysis": mr_summary,
    }
    (docs_dir / "phase6h_summary.json").write_text(json.dumps(summary_out, indent=2), encoding="utf-8")
    print(json.dumps(summary_out, indent=2))


if __name__ == "__main__":
    main()

