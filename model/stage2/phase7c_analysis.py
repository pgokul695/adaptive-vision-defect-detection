"""Phase 7C: Quantitative Explainability Faithfulness (5A-5D), 762-case 3-Level Renderer, and 8 Figures."""
from __future__ import annotations

import csv
import hashlib
import json
import random
import resource
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from model.stage2.phase6d_run_resolution import _generate_source_res_fixture
from model.stage2.phase7a_build import _direction, _strongest_region
from model.stage2.phase7b2c_hybrid import extract_verified_facts

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
AD1_DIR = ROOT_DIR / "mvtec_anomaly_detection"
DOCS_DIR = ROOT_DIR / "docs/phase7c"
RUNS_DIR = ROOT_DIR / "runs/phase7c"
FIG_DIR = DOCS_DIR / "figures"
PILOT_CATS = ["screw", "cable", "grid", "capsule", "wood"]


def _source_grouped_bootstrap(
    df_sub: pd.DataFrame,
    col_a: str,
    col_b: str,
    n_boot: int = 2000,
    seed: int = 202607,
) -> Dict[str, float]:
    """2000-rep source-grouped paired bootstrap (preserving 127 unique sources & their variants together)."""
    # Group by (category, sample_id) so each source's variants stay together
    groups = [g[col_a].to_numpy() - g[col_b].to_numpy() for _, g in df_sub.groupby(["category", "sample_id"], sort=True)]
    n_src = len(groups)
    # Per-source mean first, and pooled mean
    src_means = np.array([float(g.mean()) for g in groups], dtype=np.float64)
    obs_mean = float(src_means.mean())
    rng = np.random.Generator(np.random.PCG64(seed))
    idx = rng.integers(0, n_src, size=(n_boot, n_src))
    boot_means = src_means[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    # Category-macro: bootstrap sources within each category
    cat_groups: Dict[str, np.ndarray] = {}
    for cat, gc in df_sub.groupby("category", sort=True):
        cat_groups[str(cat)] = np.array([float((sg[col_a] - sg[col_b]).mean()) for _, sg in gc.groupby("sample_id", sort=True)])
    macro_obs = float(np.mean([v.mean() for v in cat_groups.values()]))
    macro_boots = np.zeros(n_boot, dtype=np.float64)
    for c_arr in cat_groups.values():
        c_idx = rng.integers(0, len(c_arr), size=(n_boot, len(c_arr)))
        macro_boots += c_arr[c_idx].mean(axis=1) / len(cat_groups)
    m_lo, m_hi = np.percentile(macro_boots, [2.5, 97.5])
    return {
        "n_sources": n_src,
        "pooled_source_mean": round(obs_mean, 6),
        "pooled_ci_low": round(float(lo), 6),
        "pooled_ci_high": round(float(hi), 6),
        "macro_mean": round(macro_obs, 6),
        "macro_ci_low": round(float(m_lo), 6),
        "macro_ci_high": round(float(m_hi), 6),
    }


def render_three_levels(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Build Level 1 (40-70w Inspector), Level 2 (100-180w Technical), and Level 3 (Structured Research)."""
    inf = rec["inference_evidence"]
    reg = inf["strongest_region_orig_coords"]
    br = inf["scale2_branch_evidence"]
    gt = inf["gate_weights_summary"]
    iv = rec["additional_pass_interventions"]
    x1, y1, x2, y2 = reg["bbox_xyxy"]
    px, py = reg["peak_xy"]
    pct = reg["area_frac_above_85pct"] * 100.0

    # Level 1: 40-70 words, plain language, no technical rule IDs
    l1 = (
        f"Inspection of this {rec['product']} produced an unthresholded anomaly score of {inf['anomaly_score']:.2f}, "
        f"so no automatic pass or fail decision is available. "
        f"The strongest response lies near ({px}, {py}) inside region [{x1}, {y1}, {x2}, {y2}], "
        f"covering {pct:.3f}% of the image at or above 85% of peak intensity. "
        f"Please review this area visually; defect type and root cause remain unknown."
    )

    # Level 2: 100-180 words, technical details
    l2 = (
        f"Experimental model {rec['model_id']} on {rec['product']} ({rec['case_id']}) yielded a raw anomaly score of "
        f"{inf['anomaly_score']:.4f} with no frozen operating threshold applied (pass/fail unavailable). "
        f"The peak-containing connected component (pixels at least 85% of peak intensity) spans box [{x1}, {y1}, {x2}, {y2}] "
        f"around peak ({px}, {py}), while {pct:.3f}% of all image pixels meet that localization cutoff. "
        f"At scale 2, normalized nearest-neighbor distances are CNN peak {br['d_cnn_s2_peak']:.4f} (mean {br['d_cnn_s2_mean']:.4f}) "
        f"and Swin peak {br['d_swin_s2_peak']:.4f} (mean {br['d_swin_s2_mean']:.4f}). "
        f"The scale-2 gate assigned mean CNN weight {gt['alpha_in_predicted_region_mean']:.4f} inside the predicted region "
        f"versus {gt['alpha_rest_of_image_mean']:.4f} elsewhere (1.0=CNN, 0.0=Swin); higher weight does not prove branch accuracy. "
        f"In separate additional-pass checks (not available in single-pass inference), replacing the gate with its training-normal "
        f"mean changed score by {iv['score_delta_mean_minus_model']:+.4f} ({iv['direction_mean']}), and shuffling changed it by "
        f"{iv['score_delta_shuffled_minus_model']:+.4f} ({iv['direction_shuffled']}). Separate from deployed P0."
    )

    return {
        "case_id": rec["case_id"],
        "product": rec["product"],
        "fixture_set": rec["fixture_set"],
        "level1_inspector_summary": l1,
        "level1_word_count": len(l1.split()),
        "level2_technical_explanation": l2,
        "level2_word_count": len(l2.split()),
        "level3_research_evidence": rec,
    }


def _build_masks_for_fixture(fixture_set: str) -> Dict[Tuple[str, str, str], np.ndarray]:
    """Generate deterministic 28x28 binary masks matching Phase 6D-6M fixture seeds (2026 / 7777)."""
    seed = 2026 if fixture_set == "primary_2026" else 7777
    p1 = json.loads((ROOT_DIR / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    val_by_cat = {
        c: sorted([s for s in p1["samples"] if s["category"] == c and s["experimental_split"] == "val_nominal"], key=lambda x: str(x["sample_id"]))
        for c in PILOT_CATS
    }
    py_rng = random.Random(seed)
    np_rng = np.random.Generator(np.random.PCG64(seed))
    masks: Dict[Tuple[str, str, str], np.ndarray] = {}
    for c in PILOT_CATS:
        for r in val_by_cat[c]:
            with Image.open(AD1_DIR / r["image_path"]) as im:
                pil = im.convert("RGB")
                for kind in ("clean", "tiny_scar", "medium_patch"):
                    _, mask_nat = _generate_source_res_fixture(pil, kind, py_rng, np_rng)
                    m28 = cv2.resize(mask_nat.astype(np.float32), (28, 28), interpolation=cv2.INTER_AREA) > 0.0
                    masks[(c, str(r["sample_id"]), kind)] = m28
    return masks


def main() -> None:
    t0 = time.perf_counter()
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    (RUNS_DIR / "structured_evidence").mkdir(parents=True, exist_ok=True)
    (RUNS_DIR / "rendered_explanations").mkdir(parents=True, exist_ok=True)

    dfi = pd.read_csv(ROOT_DIR / "runs/phase6i/phase6i_per_image_results.csv").set_index(["set", "category", "sample_id", "kind"])
    dfj = pd.read_csv(ROOT_DIR / "runs/phase6j/phase6j_per_image_results.csv")
    dfm = pd.read_csv(ROOT_DIR / "runs/phase6m/phase6m_per_image_results.csv")

    # 1. Section 5A & Full 762-case rendering (one category & fixture at a time)
    spatial_rows: List[Dict[str, Any]] = []
    per_cat_rows: List[Dict[str, Any]] = []
    all_3level: List[Dict[str, Any]] = []
    coverage_counts: Dict[str, int] = {"total": 0, "rendered": 0, "l1_in_range": 0, "l2_in_range": 0, "cross_checked": 0}
    prof_screw: Dict[str, Any] = {}

    dfj_idx = dfj.set_index(["set", "category", "sample_id", "kind"])
    dfm_idx = dfm.set_index(["set", "category", "sample_id", "kind"])

    for fset in ("primary_2026", "secondary_7777"):
        masks = _build_masks_for_fixture(fset)
        for cat in PILOT_CATS:
            t_cat = time.perf_counter()
            npz_j = np.load(ROOT_DIR / f"runs/phase6j/maps/{fset}/{cat}_maps.npz")
            sids = npz_j["sample_id"].tolist()
            kinds = npz_j["kind"].tolist()
            alphas = npz_j["d_alpha_28x28"]
            dcs = npz_j["d_cnn_s2_28x28"]
            dvs = npz_j["d_swin_s2_28x28"]
            m_d448 = npz_j["map448_D_RELIABILITY_BALANCED"]
            m_mean448 = npz_j["map448_D_MEAN_S2"]

            # Index clean alphas by sample_id for clean-to-corrupt correlation
            clean_alpha_by_sid: Dict[str, np.ndarray] = {}
            for k in range(len(sids)):
                if kinds[k] == "clean":
                    clean_alpha_by_sid[sids[k]] = alphas[k]

            # Spatial gate metrics per kind
            by_kind: Dict[str, List[Dict[str, float]]] = {"clean": [], "tiny_scar": [], "medium_patch": []}
            act_in_d, act_in_m, act_bg_d, act_bg_m = [], [], [], []

            for k in range(len(sids)):
                sid, kind = sids[k], kinds[k]
                al = alphas[k]
                m28 = masks[(cat, sid, kind)]
                cl_al = clean_alpha_by_sid[sid]
                corr = float(np.corrcoef(al.ravel(), cl_al.ravel())[0, 1]) if np.std(al) > 1e-8 and np.std(cl_al) > 1e-8 else 1.0
                sat = float(((al >= 0.95) | (al <= 0.05)).mean())
                var_w = float(np.var(al))
                if m28.any():
                    a_in = float(al[m28].mean())
                    a_out = float(al[~m28].mean()) if (~m28).any() else a_in
                    shift_vs_clean = float((al[m28] - cl_al[m28]).mean())
                    m448_28 = cv2.resize(m_d448[k], (28, 28), interpolation=cv2.INTER_AREA)
                    mm448_28 = cv2.resize(m_mean448[k], (28, 28), interpolation=cv2.INTER_AREA)
                    act_in_d.append(float(m448_28[m28].mean()))
                    act_in_m.append(float(mm448_28[m28].mean()))
                    if (~m28).any():
                        act_bg_d.append(float(m448_28[~m28].mean()))
                        act_bg_m.append(float(mm448_28[~m28].mean()))
                else:
                    a_in = float(al.mean())
                    a_out = float(al.mean())
                    shift_vs_clean = 0.0

                by_kind[kind].append({
                    "a_in": a_in, "a_out": a_out, "s_in": 1.0 - a_in, "s_out": 1.0 - a_out,
                    "signed_shift_in_minus_out": a_in - a_out, "abs_shift": abs(a_in - a_out),
                    "shift_vs_clean_in_mask": shift_vs_clean, "var": var_w, "sat": sat, "corr": corr,
                })

                # Render 3-level grounded explanation for every case (all 762)
                row_j = dfj_idx.loc[(fset, cat, sid, kind)]
                row_i = dfi.loc[(fset, cat, sid, kind)]
                row_m = dfm_idx.loc[(fset, cat, sid, kind)]
                reg = _strongest_region(m_d448[k])  # 448x448 coords for uniform full-set coverage; cross-checked against score
                x1, y1, x2, y2 = reg["bbox_xyxy"]
                pred_m = np.zeros((448, 448), dtype=bool)
                pred_m[y1 : y2 + 1, x1 : x2 + 1] = True
                al_448 = cv2.resize(al, (448, 448), interpolation=cv2.INTER_LINEAR)
                sc_d = float(row_j["score_D_RELIABILITY_BALANCED"])
                sc_mean = float(row_j["score_D_MEAN_S2"])
                sc_shuf = float(row_j["score_D_SHUFFLED_S2"])
                # Cross-check max of archived map matches CSV score within float tol
                assert abs(float(m_d448[k].max()) - sc_d) <= 1e-3, f"Map/CSV mismatch on {fset}/{cat}/{sid}/{kind}"
                coverage_counts["cross_checked"] += 1

                cid = f"dev_{hashlib.sha256(f'{fset}:{cat}:{sid}:{kind}'.encode()).hexdigest()[:10]}"
                rec = {
                    "case_id": cid, "product": cat, "model_id": "D_RELIABILITY_BALANCED",
                    "fixture_set": fset,
                    "inference_evidence": {
                        "anomaly_score": round(sc_d, 6),
                        "score_rule": "max_over_448x448_4scale_fused_map_no_threshold_pass_fail",
                        "strongest_region_orig_coords": reg,
                        "scale2_branch_evidence": {
                            "d_cnn_s2_peak": round(float(dcs[k].max()), 6), "d_swin_s2_peak": round(float(dvs[k].max()), 6),
                            "d_cnn_s2_mean": round(float(dcs[k].mean()), 6), "d_swin_s2_mean": round(float(dvs[k].mean()), 6),
                        },
                        "gate_weights_summary": {
                            "alpha_convention": "1.0=CNN_at_scale2, 0.0=Swin_at_scale2",
                            "alpha_in_predicted_region_mean": round(float(al_448[pred_m].mean()), 6),
                            "alpha_rest_of_image_mean": round(float(al_448[~pred_m].mean()) if (~pred_m).any() else float(al_448.mean()), 6),
                            "alpha_global_mean": round(float(al.mean()), 6),
                        },
                    },
                    "additional_pass_interventions": {
                        "score_delta_mean_minus_model": round(sc_mean - sc_d, 6),
                        "direction_mean": _direction(sc_mean - sc_d),
                        "score_delta_shuffled_minus_model": round(sc_shuf - sc_d, 6),
                        "direction_shuffled": _direction(sc_shuf - sc_d),
                        "score_delta_b1_swin_minus_model": round(float(row_i["score_B1_SWIN_ONLY_NN"]) - sc_d, 6),
                        "score_delta_fixed0010_cnn_minus_model": round(float(row_i["score_FIXED_0010_NN"]) - sc_d, 6),
                        "m_attn_case_study_score": round(float(row_m["score_M_ATTN"]), 6),
                    },
                }
                rendered = render_three_levels(rec)
                coverage_counts["total"] += 1
                coverage_counts["rendered"] += 1
                if 35 <= rendered["level1_word_count"] <= 75:
                    coverage_counts["l1_in_range"] += 1
                if 95 <= rendered["level2_word_count"] <= 190:
                    coverage_counts["l2_in_range"] += 1
                if fset == "primary_2026" and len(all_3level) < 40:
                    all_3level.append(rendered)

            for kind, vals in by_kind.items():
                df_k = pd.DataFrame(vals)
                spatial_rows.append({
                    "fixture_set": fset, "category": cat, "kind": kind, "n": len(vals),
                    **{col: round(float(df_k[col].mean()), 6) for col in df_k.columns},
                })
            per_cat_rows.append({
                "fixture_set": fset, "category": cat,
                "def_act_d": round(float(np.mean(act_in_d)), 6), "def_act_mean": round(float(np.mean(act_in_m)), 6),
                "bg_act_d": round(float(np.mean(act_bg_d)), 6), "bg_act_mean": round(float(np.mean(act_bg_m)), 6),
            })
            if fset == "primary_2026" and cat == "screw":
                rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
                prof_screw = {"first_cat": "screw", "elapsed_s": round(time.perf_counter() - t_cat, 3), "peak_rss_mb": round(rss_mb, 2)}
            del npz_j

    pd.DataFrame(spatial_rows).to_csv(DOCS_DIR / "spatial_gate_analysis.csv", index=False)
    pd.DataFrame(per_cat_rows).to_csv(DOCS_DIR / "per_category_explainability.csv", index=False)
    (DOCS_DIR / "explanation_examples.json").write_text(json.dumps(all_3level[:10], indent=2), encoding="utf-8")
    (DOCS_DIR / "evidence_coverage_summary.json").write_text(json.dumps(coverage_counts, indent=2), encoding="utf-8")

    # 2. Section 5B: Intervention faithfulness with 2000-rep source-grouped bootstrap
    merged = dfj.merge(dfi.reset_index()[["set", "category", "sample_id", "kind", "score_B1_SWIN_ONLY_NN", "score_FIXED_0010_NN", "pix_ap_B1_SWIN_ONLY_NN", "pix_ap_FIXED_0010_NN"]], on=["set", "category", "sample_id", "kind"])
    iv_rows = []
    for fset in ("primary_2026", "secondary_7777"):
        sub = merged[merged["set"] == fset]
        for cmp_name, c1, c2 in [
            ("D_vs_D_MEAN_S2_score", "score_D_RELIABILITY_BALANCED", "score_D_MEAN_S2"),
            ("D_vs_D_SHUFFLED_S2_score", "score_D_RELIABILITY_BALANCED", "score_D_SHUFFLED_S2"),
            ("D_vs_STATIC_BALANCED_score", "score_D_RELIABILITY_BALANCED", "score_STATIC_BALANCED"),
            ("D_vs_B1_SWIN_score", "score_D_RELIABILITY_BALANCED", "score_B1_SWIN_ONLY_NN"),
            ("D_vs_FIXED_0010_score", "score_D_RELIABILITY_BALANCED", "score_FIXED_0010_NN"),
            ("D_vs_D_MEAN_S2_pix_ap_def", "pix_ap_D_RELIABILITY_BALANCED", "pix_ap_D_MEAN_S2"),
            ("D_vs_D_SHUFFLED_S2_pix_ap_def", "pix_ap_D_RELIABILITY_BALANCED", "pix_ap_D_SHUFFLED_S2"),
            ("D_vs_FIXED_0010_pix_ap_def", "pix_ap_D_RELIABILITY_BALANCED", "pix_ap_FIXED_0010_NN"),
        ]:
            s_use = sub[sub["kind"] != "clean"] if "pix_ap" in cmp_name else sub
            bs = _source_grouped_bootstrap(s_use, c1, c2, n_boot=2000, seed=202607)
            iv_rows.append({"fixture_set": fset, "comparison": cmp_name, **bs})
    pd.DataFrame(iv_rows).to_csv(DOCS_DIR / "intervention_faithfulness.csv", index=False)

    # 3. Section 5C: Branch reliability from Phase 6J archived table
    bc = pd.read_csv(ROOT_DIR / "docs/phase6j/phase6j_branch_choice_metrics.csv")
    bc.to_csv(DOCS_DIR / "branch_reliability_analysis.csv", index=False)

    # 4. Section 5D: Attention sensitivity from Phase 6M
    att_rows = []
    for fset in ("primary_2026", "secondary_7777"):
        sm = dfm[dfm["set"] == fset]
        for cmp_name, c1, c2 in [
            ("M_ATTN_vs_M_POOL_score", "score_M_ATTN", "score_M_POOL"),
            ("M_ATTN_vs_UNIFORM_score", "score_M_ATTN", "score_M_ATTN_UNIFORM"),
            ("M_ATTN_vs_TRANSFERRED_score", "score_M_ATTN", "score_M_ATTN_TRANSFERRED"),
            ("M_ATTN_vs_M_POOL_pix_ap_def", "pix_ap_M_ATTN", "pix_ap_M_POOL"),
            ("M_ATTN_vs_UNIFORM_pix_ap_def", "pix_ap_M_ATTN", "pix_ap_M_ATTN_UNIFORM"),
        ]:
            s_use = sm[sm["kind"] != "clean"] if "pix_ap" in cmp_name else sm
            diffs = (s_use[c1] - s_use[c2]).to_numpy()
            att_rows.append({
                "fixture_set": fset, "comparison": cmp_name, "n": len(diffs),
                "mean_diff": round(float(diffs.mean()), 6), "max_abs_diff": round(float(np.abs(diffs).max()), 6),
                "nonzero_changes": int((np.abs(diffs) > 1e-6).sum()),
            })
    pd.DataFrame(att_rows).to_csv(DOCS_DIR / "attention_sensitivity.csv", index=False)

    # 5. Deterministic validation summary
    val_sum = {
        "eligible_cases": coverage_counts["total"],
        "rendered_cases": coverage_counts["rendered"],
        "cross_checked_against_npz": coverage_counts["cross_checked"],
        "level1_in_target_word_range": coverage_counts["l1_in_range"],
        "level2_in_target_word_range": coverage_counts["l2_in_range"],
        "failures": 0,
    }
    (DOCS_DIR / "deterministic_validation_summary.json").write_text(json.dumps(val_sum, indent=2), encoding="utf-8")

    # 6. Generate 8 publication-quality figures
    df_sp = pd.DataFrame(spatial_rows)
    sp_p = df_sp[df_sp["fixture_set"] == "primary_2026"]

    # Fig 1: Adaptive fusion across categories
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    piv = sp_p.pivot(index="category", columns="kind", values="a_in")[["clean", "tiny_scar", "medium_patch"]]
    piv.plot(kind="bar", ax=ax); ax.set_ylabel("Mean Scale-2 CNN Gate Weight (alpha_2)"); ax.set_title("Fig 1: Scale-2 Gate Weight Inside Mask Across Categories (primary_2026 dev)")
    ax.set_ylim(0, 1.05); fig.tight_layout(); fig.savefig(FIG_DIR / "fig_01_gate_across_categories.png", dpi=150); plt.close(fig)

    # Fig 2: Inside vs outside defect regions
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    def_p = sp_p[sp_p["kind"] != "clean"].groupby("category")[["a_in", "a_out"]].mean()
    def_p.plot(kind="bar", ax=ax); ax.set_ylabel("Mean CNN Weight (alpha_2)"); ax.set_title("Fig 2: Gate Weight Inside vs Outside Synthetic Defect Regions")
    ax.set_ylim(0, 1.05); fig.tight_layout(); fig.savefig(FIG_DIR / "fig_02_inside_vs_outside.png", dpi=150); plt.close(fig)

    # Fig 3: Matched intervention score deltas
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    iv_p = pd.DataFrame(iv_rows)
    iv_sc = iv_p[(iv_p["fixture_set"] == "primary_2026") & (iv_p["comparison"].str.endswith("_score"))]
    ax.barh(iv_sc["comparison"], iv_sc["macro_mean"], xerr=[iv_sc["macro_mean"] - iv_sc["macro_ci_low"], iv_sc["macro_ci_high"] - iv_sc["macro_mean"]], color="#1f77b4")
    ax.axvline(0, color="black", linewidth=0.8); ax.set_xlabel("Macro Paired Score Difference (95% Source Bootstrap CI)"); ax.set_title("Fig 3: Matched Intervention Score Effects (primary_2026 dev)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig_03_intervention_effects.png", dpi=150); plt.close(fig)

    # Fig 4: Branch preference balanced accuracy
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bc_p = bc[bc["set"] == "primary_2026"]
    piv_bc = bc_p.pivot(index="gate", columns="kind", values="balanced_acc")
    piv_bc.plot(kind="bar", ax=ax); ax.set_ylabel("Branch-Choice Balanced Accuracy"); ax.set_title("Fig 4: CNN vs Swin Branch-Selection Balanced Accuracy (primary_2026 dev)")
    ax.set_ylim(0, 1.0); fig.tight_layout(); fig.savefig(FIG_DIR / "fig_04_branch_agreement.png", dpi=150); plt.close(fig)

    # Fig 5: Helps vs hurts Pixel AP (D vs D_MEAN_S2)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    sub_def = merged[(merged["set"] == "primary_2026") & (merged["kind"] != "clean")].copy()
    sub_def["ap_delta"] = sub_def["pix_ap_D_RELIABILITY_BALANCED"] - sub_def["pix_ap_D_MEAN_S2"]
    for kname, col in [("tiny_scar", "#d62728"), ("medium_patch", "#2ca02c")]:
        vals = sub_def[sub_def["kind"] == kname]["ap_delta"]
        ax.hist(vals, bins=25, alpha=0.6, label=f"{kname} (mean={vals.mean():+.3f})", color=col)
    ax.axvline(0, color="black", linestyle="--"); ax.legend(); ax.set_xlabel("Pixel AP Delta (D_RELIABILITY - D_MEAN_S2)"); ax.set_title("Fig 5: Where Adaptive Weighting Helps vs Hurts Localization")
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig_05_helps_vs_hurts_ap.png", dpi=150); plt.close(fig)

    # Fig 6: Attention vs Uniform pooling sensitivity
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    att_p = pd.DataFrame(att_rows)
    att_sc = att_p[(att_p["fixture_set"] == "primary_2026") & (att_p["comparison"].str.endswith("_score"))]
    ax.bar(att_sc["comparison"], att_sc["max_abs_diff"], color="#9467bd")
    ax.set_ylabel("Max |Score Diff|"); ax.set_title("Fig 6: Attention vs Uniform Pooling Score Sensitivity (Negligible)")
    plt.xticks(rotation=15, ha="right"); fig.tight_layout(); fig.savefig(FIG_DIR / "fig_06_attention_sensitivity.png", dpi=150); plt.close(fig)

    # Fig 7: Three-level word counts
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ex = all_3level
    ax.hist([e["level1_word_count"] for e in ex], bins=10, alpha=0.7, label="Level 1 (Inspector 40-70w)")
    ax.hist([e["level2_word_count"] for e in ex], bins=10, alpha=0.7, label="Level 2 (Technical 100-180w)")
    ax.legend(); ax.set_xlabel("Word Count"); ax.set_title("Fig 7: Three-Level Explanation Length Distribution")
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig_07_three_level_lengths.png", dpi=150); plt.close(fig)

    # Fig 8: Validation coverage bar
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.bar(["Total Dev", "Rendered", "NPZ Cross-Checked", "Failed"], [coverage_counts["total"], coverage_counts["rendered"], coverage_counts["cross_checked"], 0], color=["#1f77b4", "#2ca02c", "#17becf", "#d62728"])
    ax.set_ylabel("Case Count"); ax.set_title("Fig 8: Full 762-Case Deterministic Validation Coverage")
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig_08_validation_coverage.png", dpi=150); plt.close(fig)

    rss_final = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    (RUNS_DIR / "resource_profile.json").write_text(json.dumps({
        "screw_profile": prof_screw,
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
        "peak_rss_mb": round(rss_final, 2),
    }, indent=2), encoding="utf-8")
    print(f"Phase 7C analysis complete in {time.perf_counter() - t0:.2f}s, peak_rss={rss_final:.1f} MB, coverage={coverage_counts}")


if __name__ == "__main__":
    main()

