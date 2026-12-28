"""Phase 6F: CPU-only analysis of archived Phase 6D & 6E development artifacts."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
PILOT_CATS = ["screw", "cable", "grid", "capsule", "wood"]
ARMS = ["B0_CNN_ONLY_NN", "B1_SWIN_ONLY_NN", "FIXED_0010_NN"]


def _fast_auroc(y: np.ndarray, s: np.ndarray) -> float:
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def _auroc_for_subset(sub: pd.DataFrame, col: str) -> float:
    y = (sub["kind"] != "clean").astype(int).values
    return float(roc_auc_score(y, sub[col].values))


def _paired_boot_auroc_diff(
    df: pd.DataFrame,
    col_hi: str,
    col_lo: str,
    subset_kinds: tuple[str, ...],
    n_boot: int = 2000,
    seed: int = 606,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    sub_all = df[df["kind"].isin(subset_kinds)].copy()
    sub_all["y"] = (sub_all["kind"] != "clean").astype(np.int32)
    cat_sources = {c: sorted(sub_all[sub_all["category"] == c]["sample_id"].unique().tolist()) for c in PILOT_CATS}
    # Pre-extract numpy arrays per (category, source_id) for fast bootstrap
    arr_cs = {}
    for c in PILOT_CATS:
        sc_df = sub_all[sub_all["category"] == c]
        arr_cs[c] = [
            (
                sc_df[sc_df["sample_id"] == sid]["y"].values,
                sc_df[sc_df["sample_id"] == sid][col_hi].values,
                sc_df[sc_df["sample_id"] == sid][col_lo].values,
            )
            for sid in cat_sources[c]
        ]

    # Point estimates by category
    cat_deltas = {}
    for c in PILOT_CATS:
        y_c = np.concatenate([t[0] for t in arr_cs[c]])
        hi_c = np.concatenate([t[1] for t in arr_cs[c]])
        lo_c = np.concatenate([t[2] for t in arr_cs[c]])
        cat_deltas[c] = float(_fast_auroc(y_c, hi_c) - _fast_auroc(y_c, lo_c))
    macro_pt = float(np.mean(list(cat_deltas.values())))

    # 2,000 paired bootstrap replicates within category, keeping all source variants together
    boot_macro = []
    boot_loco = {drop_c: [] for drop_c in PILOT_CATS}
    for _ in range(n_boot):
        c_vals = {}
        for c in PILOT_CATS:
            items = arr_cs[c]
            idxs = rng.integers(0, len(items), size=len(items))
            y_b = np.concatenate([items[i][0] for i in idxs])
            hi_b = np.concatenate([items[i][1] for i in idxs])
            lo_b = np.concatenate([items[i][2] for i in idxs])
            c_vals[c] = float(_fast_auroc(y_b, hi_b) - _fast_auroc(y_b, lo_b))
        boot_macro.append(float(np.mean(list(c_vals.values()))))
        for drop_c in PILOT_CATS:
            boot_loco[drop_c].append(float(np.mean([v for k, v in c_vals.items() if k != drop_c])))

    return {
        "point_macro_delta": round(macro_pt, 6),
        "ci95": [round(float(np.quantile(boot_macro, 0.025)), 6), round(float(np.quantile(boot_macro, 0.975)), 6)],
        "per_category_delta": {c: round(v, 6) for c, v in cat_deltas.items()},
        "loco": {
            drop_c: {
                "point": round(float(np.mean([v for k, v in cat_deltas.items() if k != drop_c])), 6),
                "ci95": [round(float(np.quantile(boot_loco[drop_c], 0.025)), 6), round(float(np.quantile(boot_loco[drop_c], 0.975)), 6)],
            }
            for drop_c in PILOT_CATS
        },
    }


def main() -> None:
    out_dir = ROOT_DIR / "docs/phase6f"
    out_dir.mkdir(parents=True, exist_ok=True)

    df6d = pd.read_csv(ROOT_DIR / "runs/phase6d/per_image_resolution_results.csv")
    df6e = pd.read_csv(ROOT_DIR / "runs/phase6e/per_image_density_results.csv")
    cat6d = pd.read_csv(ROOT_DIR / "docs/phase6d/phase6d_per_category_results.csv")
    cat6e = pd.read_csv(ROOT_DIR / "docs/phase6e/phase6e_per_category_results.csv")

    # 1. Verify 6D -> 6E exact identity on A_4096 at 448
    assert len(df6d) == len(df6e) == 381
    assert df6d[["category", "sample_id", "kind"]].equals(df6e[["category", "sample_id", "kind"]])
    max_score_diff_6d_6e = {}
    for arm in ARMS:
        diff = float(np.max(np.abs(df6d[f"score_448_{arm}"].values - df6e[f"score_A_4096_{arm}"].values)))
        max_score_diff_6d_6e[arm] = diff
        assert diff < 1e-4, f"6D->6E score mismatch for {arm}: {diff}"

    # 2. B - C and C - A image AUROC (all, clean+tiny, clean+medium) with 2,000 paired bootstrap replicates
    bc_ca_results: Dict[str, Any] = {}
    for arm in ARMS:
        bc_ca_results[arm] = {}
        for comp_name, b_hi, b_lo in [("B_minus_C", "B_16384", "C_4096_rand"), ("C_minus_A", "C_4096_rand", "A_4096")]:
            bc_ca_results[arm][comp_name] = {}
            for sub_name, kinds in [("all", ("clean", "tiny_scar", "medium_patch")), ("clean_tiny", ("clean", "tiny_scar")), ("clean_medium", ("clean", "medium_patch"))]:
                bc_ca_results[arm][comp_name][sub_name] = _paired_boot_auroc_diff(
                    df6e, f"score_{b_hi}_{arm}", f"score_{b_lo}_{arm}", kinds, n_boot=2000, seed=606
                )

    # 3. FIXED_0010 vs B1 at B_16384 and C_4096_rand
    f_vs_b1 = {}
    for bk in ("B_16384", "C_4096_rand"):
        sub_cat = cat6e[cat6e["bank"] == bk]
        b1_c = sub_cat[sub_cat["arm"] == "B1_SWIN_ONLY_NN"].set_index("category")
        f_c = sub_cat[sub_cat["arm"] == "FIXED_0010_NN"].set_index("category")
        pooled_tiny_ap_diff = float((f_c["tiny_pixel_ap"] - b1_c["tiny_pixel_ap"]).mean())
        pooled_med_ap_diff = float((f_c["med_pixel_ap"] - b1_c["med_pixel_ap"]).mean())
        pooled_aupro05_diff = float((f_c["all_aupro_0_05"] - b1_c["all_aupro_0_05"]).mean())
        auroc_boot = _paired_boot_auroc_diff(df6e, f"score_{bk}_FIXED_0010_NN", f"score_{bk}_B1_SWIN_ONLY_NN", ("clean", "tiny_scar", "medium_patch"), n_boot=2000, seed=607)

        # Per-source AP bootstrap for tiny and medium (pre-indexed numpy arrays)
        rng = np.random.default_rng(608)
        cat_sources = {c: sorted(df6e[df6e["category"] == c]["sample_id"].unique().tolist()) for c in PILOT_CATS}
        t_df = df6e[df6e["kind"] == "tiny_scar"].set_index(["category", "sample_id"])
        m_df = df6e[df6e["kind"] == "medium_patch"].set_index(["category", "sample_id"])
        t_diffs_c = {
            c: np.array([t_df.loc[(c, s), f"pix_ap_{bk}_FIXED_0010_NN"] - t_df.loc[(c, s), f"pix_ap_{bk}_B1_SWIN_ONLY_NN"] for s in cat_sources[c]], dtype=np.float64)
            for c in PILOT_CATS
        }
        m_diffs_c = {
            c: np.array([m_df.loc[(c, s), f"pix_ap_{bk}_FIXED_0010_NN"] - m_df.loc[(c, s), f"pix_ap_{bk}_B1_SWIN_ONLY_NN"] for s in cat_sources[c]], dtype=np.float64)
            for c in PILOT_CATS
        }
        bt_tiny, bt_med = [], []
        for _ in range(2000):
            dt_c, dm_c = [], []
            for c in PILOT_CATS:
                idxs = rng.integers(0, len(cat_sources[c]), size=len(cat_sources[c]))
                dt_c.append(float(t_diffs_c[c][idxs].mean()))
                dm_c.append(float(m_diffs_c[c][idxs].mean()))
            bt_tiny.append(float(np.mean(dt_c)))
            bt_med.append(float(np.mean(dm_c)))

        f_vs_b1[bk] = {
            "category_macro_pooled_tiny_ap_delta": round(pooled_tiny_ap_diff, 6),
            "category_macro_pooled_med_ap_delta": round(pooled_med_ap_diff, 6),
            "category_macro_aupro05_delta": round(pooled_aupro05_diff, 6),
            "image_auroc_delta_boot": auroc_boot,
            "per_source_tiny_ap_delta_boot": {"mean": round(float(np.mean(bt_tiny)), 6), "ci95": [round(float(np.quantile(bt_tiny, 0.025)), 6), round(float(np.quantile(bt_tiny, 0.975)), 6)]},
            "per_source_med_ap_delta_boot": {"mean": round(float(np.mean(bt_med)), 6), "ci95": [round(float(np.quantile(bt_med, 0.025)), 6), round(float(np.quantile(bt_med, 0.975)), 6)]},
        }

    # 4. Per-source AP wins/losses/ties (±1e-4) and label-aware oracle-choice diagnostic at B_16384
    wlt_rows = []
    oracle_diag = {}
    for kind in ("tiny_scar", "medium_patch"):
        sub = df6e[df6e["kind"] == kind].copy()
        ap_f = sub["pix_ap_B_16384_FIXED_0010_NN"].values
        ap_b1 = sub["pix_ap_B_16384_B1_SWIN_ONLY_NN"].values
        diff = ap_f - ap_b1
        for c in PILOT_CATS:
            cm = sub["category"].values == c
            dc = diff[cm]
            wlt_rows.append({
                "kind": kind, "category": c, "n": int(cm.sum()),
                "fixed0010_wins": int((dc > 1e-4).sum()),
                "b1_wins": int((dc < -1e-4).sum()),
                "ties": int((np.abs(dc) <= 1e-4).sum()),
                "mean_fixed0010_ap": round(float(ap_f[cm].mean()), 6),
                "mean_b1_ap": round(float(ap_b1[cm].mean()), 6),
                "mean_oracle_ap": round(float(np.maximum(ap_f[cm], ap_b1[cm]).mean()), 6),
            })
        mean_f_all = float(ap_f.mean())
        mean_b1_all = float(ap_b1.mean())
        mean_oracle_all = float(np.maximum(ap_f, ap_b1).mean())
        oracle_diag[kind] = {
            "mean_fixed0010_per_source_ap": round(mean_f_all, 6),
            "mean_b1_per_source_ap": round(mean_b1_all, 6),
            "best_single_arm_mean_ap": round(max(mean_f_all, mean_b1_all), 6),
            "oracle_per_image_better_arm_mean_ap": round(mean_oracle_all, 6),
            "oracle_gain_over_best_single_arm": round(mean_oracle_all - max(mean_f_all, mean_b1_all), 6),
        }

    # 5. No-training two-output baseline (B1 score + FIXED_0010 map) & top clean FP / disagreement IDs
    clean_b1 = df6e[df6e["kind"] == "clean"].sort_values("score_B_16384_B1_SWIN_ONLY_NN", ascending=False)
    top_clean_fp = clean_b1.head(5)[["category", "sample_id", "score_B_16384_B1_SWIN_ONLY_NN", "score_B_16384_FIXED_0010_NN"]].to_dict(orient="records")

    def_sub = df6e[df6e["kind"] != "clean"].copy()
    def_sub["ap_diff_f_minus_b1"] = def_sub["pix_ap_B_16384_FIXED_0010_NN"] - def_sub["pix_ap_B_16384_B1_SWIN_ONLY_NN"]
    top_f_over_b1 = def_sub.sort_values("ap_diff_f_minus_b1", ascending=False).head(3)[["category", "sample_id", "kind", "pix_ap_B_16384_FIXED_0010_NN", "pix_ap_B_16384_B1_SWIN_ONLY_NN", "ap_diff_f_minus_b1"]].to_dict(orient="records")
    top_b1_over_f = def_sub.sort_values("ap_diff_f_minus_b1", ascending=True).head(3)[["category", "sample_id", "kind", "pix_ap_B_16384_FIXED_0010_NN", "pix_ap_B_16384_B1_SWIN_ONLY_NN", "ap_diff_f_minus_b1"]].to_dict(orient="records")

    report = {
        "max_score_diff_6d_vs_6e_A4096": max_score_diff_6d_6e,
        "missing_artifacts_note": "2D per-image prediction maps were freed per category in Phase 6E to bound host RAM; therefore pooled-pixel bootstrap CIs and new per-image disagreement map figures require GPU inference and are omitted.",
        "b_minus_c_and_c_minus_a_auroc": bc_ca_results,
        "fixed0010_vs_b1": f_vs_b1,
        "wins_losses_ties_B16384": wlt_rows,
        "oracle_choice_diagnostic_B16384": oracle_diag,
        "two_output_baseline_disagreements": {
            "top5_clean_b1_scores": top_clean_fp,
            "top3_fixed0010_over_b1_ap": top_f_over_b1,
            "top3_b1_over_fixed0010_ap": top_b1_over_f,
        },
    }
    (out_dir / "phase6f_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.DataFrame(wlt_rows).to_csv(out_dir / "phase6f_wins_losses_ties.csv", index=False)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

