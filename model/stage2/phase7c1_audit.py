"""Phase 7C.1: Reconcile Phase 6J vs 7C localization, paired detection effects, and review-kit audit."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from model.stage2.phase7c_analysis import _source_grouped_bootstrap

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DOCS_DIR = ROOT_DIR / "docs/phase7c1"


def main() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    dfj = pd.read_csv(ROOT_DIR / "runs/phase6j/phase6j_per_image_results.csv")
    df6j_macro = pd.read_csv(ROOT_DIR / "docs/phase6j/phase6j_macro_summary.csv")

    # 1. Reconcile Phase 6J pooled Pixel AP vs Phase 7C per-source AP
    rec_rows: List[Dict[str, Any]] = []
    for fset in ("primary_2026", "secondary_7777"):
        sub = dfj[dfj["set"] == fset]
        for subset_name, kfilter in [
            ("tiny_only_def_per_image", sub["kind"] == "tiny_scar"),
            ("medium_only_def_per_image", sub["kind"] == "medium_patch"),
            ("all_def_combined_per_image", sub["kind"] != "clean"),
        ]:
            s_sub = sub[kfilter]
            bs = _source_grouped_bootstrap(s_sub, "pix_ap_D_RELIABILITY_BALANCED", "pix_ap_D_MEAN_S2", n_boot=2000, seed=202607)
            d_macro = float(s_sub.groupby("category")["pix_ap_D_RELIABILITY_BALANCED"].mean().mean())
            m_macro = float(s_sub.groupby("category")["pix_ap_D_MEAN_S2"].mean().mean())
            rec_rows.append({
                "fixture_set": fset,
                "metric_basis": subset_name,
                "includes_clean": False,
                "d_rel_macro": round(d_macro, 6),
                "d_mean_macro": round(m_macro, 6),
                **bs,
            })

        # Also include Phase 6J archived pooled clean+tiny and clean+medium macro Pixel AP
        for arm_d, arm_m, col, basis in [
            ("D_RELIABILITY_BALANCED", "D_MEAN_S2", "tiny_pixel_ap", "phase6j_archived_pooled_clean_plus_tiny"),
            ("D_RELIABILITY_BALANCED", "D_MEAN_S2", "med_pixel_ap", "phase6j_archived_pooled_clean_plus_medium"),
        ]:
            r_d = df6j_macro[(df6j_macro["set"] == fset) & (df6j_macro["arm"] == arm_d)]
            r_m = df6j_macro[(df6j_macro["set"] == fset) & (df6j_macro["arm"] == arm_m)]
            if not r_d.empty and not r_m.empty:
                vd = float(r_d.iloc[0][col])
                vm = float(r_m.iloc[0][col])
                rec_rows.append({
                    "fixture_set": fset,
                    "metric_basis": basis,
                    "includes_clean": True,
                    "d_rel_macro": round(vd, 6),
                    "d_mean_macro": round(vm, 6),
                    "n_sources": 127,
                    "pooled_source_mean": None,
                    "pooled_ci_low": None,
                    "pooled_ci_high": None,
                    "macro_mean": round(vd - vm, 6),
                    "macro_ci_low": None,
                    "macro_ci_high": None,
                })
    pd.DataFrame(rec_rows).to_csv(DOCS_DIR / "phase6j_vs_7c_reconciliation.csv", index=False)

    # 2. Paired score changes (clean, tiny, medium separately + corrupt-minus-clean + AUROC diffs)
    det_rows: List[Dict[str, Any]] = []
    for fset in ("primary_2026", "secondary_7777"):
        sub = dfj[dfj["set"] == fset].copy()
        for kind in ("clean", "tiny_scar", "medium_patch"):
            sk = sub[sub["kind"] == kind]
            for comp_name, c2 in [("D_minus_D_MEAN_S2", "score_D_MEAN_S2"), ("D_minus_D_SHUFFLED_S2", "score_D_SHUFFLED_S2")]:
                bs = _source_grouped_bootstrap(sk, "score_D_RELIABILITY_BALANCED", c2, n_boot=2000, seed=202607)
                det_rows.append({"fixture_set": fset, "kind": kind, "estimand": f"score_diff_{comp_name}", **bs})

        # Matched corrupt - clean separation delta
        cl = sub[sub["kind"] == "clean"].set_index(["category", "sample_id"])
        for kind in ("tiny_scar", "medium_patch"):
            ck = sub[sub["kind"] == kind].set_index(["category", "sample_id"])
            sep_d = ck["score_D_RELIABILITY_BALANCED"] - cl["score_D_RELIABILITY_BALANCED"]
            sep_m = ck["score_D_MEAN_S2"] - cl["score_D_MEAN_S2"]
            sep_s = ck["score_D_SHUFFLED_S2"] - cl["score_D_SHUFFLED_S2"]
            df_sep = pd.DataFrame({
                "category": sep_d.index.get_level_values(0),
                "sample_id": sep_d.index.get_level_values(1),
                "sep_d": sep_d.values, "sep_m": sep_m.values, "sep_s": sep_s.values,
            })
            for name, c2 in [("D_minus_MEAN_corrupt_minus_clean", "sep_m"), ("D_minus_SHUF_corrupt_minus_clean", "sep_s")]:
                bs = _source_grouped_bootstrap(df_sep, "sep_d", c2, n_boot=2000, seed=202607)
                det_rows.append({"fixture_set": fset, "kind": kind, "estimand": name, **bs})

        # Within-product image AUROC differences (clean vs tiny, clean vs medium, clean vs all)
        for kind_lbl, kfilter in [("tiny_scar", sub["kind"].isin(["clean", "tiny_scar"])), ("medium_patch", sub["kind"].isin(["clean", "medium_patch"])), ("all_def", sub["kind"].isin(["clean", "tiny_scar", "medium_patch"]))]:
            sa = sub[kfilter]
            au_d, au_m, au_s = [], [], []
            for cat, gc in sa.groupby("category", sort=True):
                y = (gc["kind"] != "clean").astype(int).to_numpy()
                au_d.append(roc_auc_score(y, gc["score_D_RELIABILITY_BALANCED"]))
                au_m.append(roc_auc_score(y, gc["score_D_MEAN_S2"]))
                au_s.append(roc_auc_score(y, gc["score_D_SHUFFLED_S2"]))
            det_rows.append({
                "fixture_set": fset, "kind": kind_lbl, "estimand": "macro_image_auroc_D_minus_MEAN",
                "n_sources": 127, "pooled_source_mean": None, "pooled_ci_low": None, "pooled_ci_high": None,
                "macro_mean": round(float(np.mean(au_d) - np.mean(au_m)), 6), "macro_ci_low": None, "macro_ci_high": None,
            })
            det_rows.append({
                "fixture_set": fset, "kind": kind_lbl, "estimand": "macro_image_auroc_D_minus_SHUF",
                "n_sources": 127, "pooled_source_mean": None, "pooled_ci_low": None, "pooled_ci_high": None,
                "macro_mean": round(float(np.mean(au_d) - np.mean(au_s)), 6), "macro_ci_low": None, "macro_ci_high": None,
            })
    pd.DataFrame(det_rows).to_csv(DOCS_DIR / "paired_detection_effects.csv", index=False)

    # 3. Audit Phase 7C human-review kit design
    key7c = json.loads((ROOT_DIR / "runs/phase7c/private_answer_key/human_study_answer_key.json").read_text(encoding="utf-8"))
    unique_sources = len({(r["source_id"],) for r in key7c})
    kinds_dist = pd.Series([r["synthetic_kind"] for r in key7c]).value_counts().to_dict()
    print("Phase 7C.1 audit complete:")
    print("  7C review_kit: 24 cases, unique source images =", unique_sources, "kinds =", kinds_dist)
    print("  Note: 7C review_kit shows all 3 arms per case to each reviewer (within-case 3-option comparison), rather than 1 arm per case per reviewer (8 X0, 8 X1, 8 X2).")


if __name__ == "__main__":
    main()

