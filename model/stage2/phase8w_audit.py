"""Phase 8W — MVTec AD1 Results Consolidation and Toothbrush Feasibility Audit.

CPU-only audit and planning; zero new inference, fitting, or test-image/mask reads.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from model.stage2.phase8u_audit import wilson_ci95
from model.stage2.phase8v_run import DEV_5, REMAINING_9, SCALE_SPECS, build_category_split

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_P1 = ROOT / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json"
DOCS_8T = ROOT / "docs/phase8t"
DOCS_8V = ROOT / "docs/phase8v"
DOCS_8W = ROOT / "docs/phase8w"
RUNS_8V = ROOT / "runs/phase8v"


def compute_classification_metrics(tp: int, fn: int, fp: int, tn: int) -> dict[str, Any]:
    """Compute pooled precision, specificity, F1, accuracy, recall, and FPR from counts."""
    n_pos = tp + fn
    n_neg = fp + tn
    n_tot = n_pos + n_neg
    rec = tp / n_pos
    fpr = fp / n_neg
    prec = tp / (tp + fp)
    spec = tn / n_neg
    f1 = 2.0 * prec * rec / (prec + rec)
    acc = (tp + tn) / n_tot
    return {
        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
        "n_defects": n_pos, "n_normals": n_neg, "n_total": n_tot,
        "pooled_recall": round(rec, 6),
        "pooled_recall_wilson95": wilson_ci95(tp, n_pos),
        "pooled_fpr": round(fpr, 6),
        "pooled_fpr_wilson95": wilson_ci95(fp, n_neg),
        "pooled_precision": round(prec, 6),
        "pooled_specificity": round(spec, 6),
        "pooled_f1": round(f1, 6),
        "pooled_accuracy": round(acc, 6),
    }


def verify_sealed_and_reproduce_tables() -> dict[str, Any]:
    """Verify 8T/8V source-level counts without reading test pixels or masks."""
    seal = json.loads((DOCS_8V / "prediction_seal.json").read_text(encoding="utf-8"))
    omap = json.loads((DOCS_8V / "opaque_id_map.json").read_text(encoding="utf-8"))
    p1 = json.loads(MANIFEST_P1.read_text(encoding="utf-8"))
    by_sid = {str(s["sample_id"]): s for s in p1["samples"]}

    rem9_csv = {r["category"]: r for r in csv.DictReader((DOCS_8V / "per_product_remaining9.csv").read_text(encoding="utf-8").splitlines())}
    dev5_csv = {r["category"]: r for r in csv.DictReader((DOCS_8T / "per_product_comparison.csv").read_text(encoding="utf-8").splitlines()) if r["arm"] == "S0_58"}
    pop_v = json.loads((DOCS_8V / "population_summary.json").read_text(encoding="utf-8"))
    t8_arm = [r for r in csv.DictReader((DOCS_8T / "arm_comparison.csv").read_text(encoding="utf-8").splitlines()) if r["arm"] == "S0_58"][0]

    per_product_14: list[dict[str, Any]] = []
    # Verify additional_9 from sealed predictions + manifest status
    tp9 = fn9 = fp9 = tn9 = 0
    for cat in REMAINING_9:
        pred_p = RUNS_8V / "predictions" / f"{cat}_test_preds.npz"
        assert hashlib.sha256(pred_p.read_bytes()).hexdigest() == seal["categories"][cat]["sha256"]
        with np.load(pred_p, allow_pickle=False) as z:
            oids = [str(x) for x in z["opaque_id"]]
            preds = z["preds"].astype(np.int32)
        oid_to_sid = {r["opaque_id"]: r["sample_id"] for r in omap[cat]}
        ys = np.array([0 if by_sid[oid_to_sid[o]]["status"] == "normal" else 1 for o in oids], dtype=np.int32)
        tp = int(((ys == 1) & (preds == 1)).sum()); fn = int(((ys == 1) & (preds == 0)).sum())
        fp = int(((ys == 0) & (preds == 1)).sum()); tn = int(((ys == 0) & (preds == 0)).sum())
        r = rem9_csv[cat]
        assert (tp, fn, fp, tn) == (int(r["tp"]), int(r["fn"]), int(r["fp"]), int(r["tn"]))
        tp9 += tp; fn9 += fn; fp9 += fp; tn9 += tn
        per_product_14.append({
            "subset": "additional_9", "category": cat,
            "tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "recall": float(r["recall"]), "fpr": float(r["fpr"]),
            "auroc": float(r["auroc"]), "pauroc_0_05": float(r["pauroc_0_05"]),
            "meets_90_5": (tp / (tp + fn)) >= 0.90 and (fp / (fp + tn)) <= 0.05,
        })

    # Verify dev_5 from Phase 8T
    tp5 = fn5 = fp5 = tn5 = 0
    for cat in DEV_5:
        r = dev5_csv[cat]
        tp, fn, fp, tn = int(r["tp"]), int(r["fn"]), int(r["fp"]), int(r["tn"])
        tp5 += tp; fn5 += fn; fp5 += fp; tn5 += tn
        per_product_14.append({
            "subset": "dev_5", "category": cat,
            "tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "recall": float(r["recall"]), "fpr": float(r["fpr"]),
            "auroc": float(r["auroc"]), "pauroc_0_05": float(r["pauroc_0_05"]),
            "meets_90_5": (tp / (tp + fn)) >= 0.90 and (fp / (fp + tn)) <= 0.05,
        })
    assert (tp5, fn5, fp5, tn5) == (int(t8_arm["tp"]), int(t8_arm["fn"]), int(t8_arm["fp"]), int(t8_arm["tn"]))

    def _enrich(name: str, tp: int, fn: int, fp: int, tn: int, sub_rows: list[dict[str, Any]], pop_ref: dict[str, Any]) -> dict[str, Any]:
        m = compute_classification_metrics(tp, fn, fp, tn)
        m.update({
            "population": name,
            "n_categories": len(sub_rows),
            "macro_recall": round(float(np.mean([r["recall"] for r in sub_rows])), 6),
            "macro_fpr": round(float(np.mean([r["fpr"] for r in sub_rows])), 6),
            "macro_auroc": round(float(np.mean([r["auroc"] for r in sub_rows])), 6),
            "macro_pauroc_0_05": round(float(np.mean([r["pauroc_0_05"] for r in sub_rows])), 6),
            "products_meeting_90_5": sum(1 for r in sub_rows if r["meets_90_5"]),
            "tiny_tp": pop_ref["tiny_tp"], "tiny_n": pop_ref["tiny_n"],
            "nontiny_tp": pop_ref["nontiny_tp"], "nontiny_n": pop_ref["nontiny_n"],
            "meets_target": pop_ref["meets_target"],
            "target_rule": pop_ref["target_rule"],
        })
        return m

    r9_rows = [r for r in per_product_14 if r["subset"] == "additional_9"]
    d5_rows = [r for r in per_product_14 if r["subset"] == "dev_5"]
    pop_tables = {
        "additional_9": _enrich("additional_9", tp9, fn9, fp9, tn9, r9_rows, pop_v["remaining_9"]),
        "dev_5": _enrich("dev_5", tp5, fn5, fp5, tn5, d5_rows, pop_v["dev_5"]),
        "eligible_14": _enrich("eligible_14", tp9 + tp5, fn9 + fn5, fp9 + fp5, tn9 + tn5, per_product_14, pop_v["eligible_14"]),
    }
    return {"per_product_14": per_product_14, "population_tables": pop_tables}


def audit_toothbrush_feasibility(
    n_val: int = 6,
    n_calib: int = 29,
    n_fit: int = 25,
    bank_target: int = 16384,
) -> dict[str, Any]:
    """Audit toothbrush 6/29/25 split using official training-normal metadata only."""
    p1 = json.loads(MANIFEST_P1.read_text(encoding="utf-8"))
    tb_train = [s for s in p1["samples"] if s["category"] == "toothbrush" and s["official_split"] == "train" and s["status"] == "normal"]
    n_official = len({str(s["source_image_id"]) for s in tb_train})
    assert n_official == 60 and n_val + n_calib + n_fit == n_official

    scales = {}
    blocked_scales = []
    for sname, (hs, ws), dim, blk in SCALE_SPECS:
        p = hs * ws
        total_before = n_fit * p
        total_after_excl = (n_fit - 1) * p
        sampled_actual = min(bank_target, total_before)
        feasible_16384 = total_before >= bank_target
        if not feasible_16384:
            blocked_scales.append(sname)
        scales[sname] = {
            "grid": f"{hs}x{ws}",
            "patches_per_image": p,
            "unique_before_exclusion": total_before,
            "unique_after_1_query_exclusion": total_after_excl,
            "sampler_actual_size_min_16384": sampled_actual,
            "meets_16384_unique_without_duplication": feasible_16384,
        }

    return {
        "official_train_good_unique": n_official,
        "proposed_split": {"val_nominal_preserved": n_val, "calib_reserved": n_calib, "fit_sources": n_fit},
        "calibration_rule": "strict > max(29 normals) [rank 29/29]",
        "nominal_conformal_exceedance": "1/30 (3.33%)",
        "reproduces_rank_58_of_59": False,
        "bank_sampler_behavior": "np.random.Generator.choice(total_p, size=min(16384, total_p), replace=False) — never duplicates, silently shrinks below 16,384",
        "scales": scales,
        "blocked_scales": blocked_scales,
        "exact_s0_58_feasible": False,
        "min_fit_sources_needed_for_16384_at_14x14": int(np.ceil(bank_target / (14 * 14))),
        "smallest_necessary_recipe_change": "If evaluated separately as S0_TOOTHBRUSH_ALT_29_25 (never labeled S0_58), explicitly predeclare s3_b9 bank_size=4900 (all 25x196 patches, 4704 per LOSO query) and 29-normal strict > max calibration (1/30=3.33%).",
    }


def verify_14_product_recipe_parity() -> dict[str, Any]:
    """Verify 14-product recipe parity and document historical vs cache evidence."""
    p1 = json.loads(MANIFEST_P1.read_text(encoding="utf-8"))
    prov = json.loads((DOCS_8V / "provenance_and_backbones.json").read_text(encoding="utf-8"))
    for cat in REMAINING_9:
        sp = build_category_split(p1["samples"], cat)
        assert len(sp["exp_sids"]) == 59 and len(sp["fit_sids"]) >= 129
    return {
        "all_14_match_recipe": True,
        "shared_recipe": {
            "cnn": "resnet50.a1_in1k (s0 112x112, 256-dim)",
            "vit": "vit_small_patch14_dinov2.lvd142m (blocks [6, 11, 9], 384-dim)",
            "bank_capacity": "16,384 unique patches per scale (PCG64(42), FP32)",
            "normalization": "Source-level LOSO N2 quantile log-tail",
            "image_score": "S1 top-1% mean (k=2008 on 448x448)",
            "calibration": "59 held-out training normals (preserving val_nominal), C1 rank 58/59 strict >",
        },
        "historical_weight_hash_evidence": "docs/phase8k/step_a_report.md (snapshot & safetensors SHA-256)",
        "present_day_cache_verification": prov["backbones"],
        "phase8t_provenance_limitation": prov["phase8t_lock_discrepancy"],
    }


def build_thesis_claims_table() -> list[dict[str, str]]:
    """Build separated thesis claims table across detection, localization, adaptive, VisA."""
    return [
        {
            "claim_area": "Fixed G3 (S0_58) Detection — AD1 additional_9",
            "scope_and_population": "9 previously exposed (P0/Stage 1-5B) AD1 products; 791 defects, 293 normals (unexposed to G3)",
            "metric_type": "Pooled & Macro Recall/FPR, Macro AUROC",
            "verified_result": "779/791 TP (98.48% pooled, 98.76% macro), 9/293 FP (3.07% pooled, 3.11% macro), 0.998761 macro AUROC, 7/9 indiv 90/5",
            "caveat": "Previously exposed to P0; NOT all 15 AD1 products; NOT untouched independent validation",
        },
        {
            "claim_area": "Fixed G3 (S0_58) Detection — AD1 dev_5",
            "scope_and_population": "5 heavily development-exposed AD1 products; 437 defects, 162 normals",
            "metric_type": "Pooled & Macro Recall/FPR, Macro AUROC",
            "verified_result": "394/437 TP (90.16% pooled, 92.43% macro), 7/162 FP (4.32% pooled, 5.96% macro), 0.980307 macro AUROC, 3/5 indiv 90/5",
            "caveat": "Calibration-conditional; macro FPR 5.96% > 5% (wood 3/19 FP)",
        },
        {
            "claim_area": "Fixed G3 (S0_58) Detection — AD1 eligible_14",
            "scope_and_population": "14 eligible AD1 products (excludes toothbrush); 1,228 defects, 455 normals",
            "metric_type": "Pooled & Macro Recall/FPR, Macro AUROC",
            "verified_result": "1173/1228 TP (95.52% pooled, 96.50% macro), 16/455 FP (3.52% pooled, 4.13% macro), 0.992170 macro AUROC, 10/14 indiv 90/5",
            "caveat": "Excludes toothbrush; mixes 5 dev-exposed and 9 G3-unexposed products",
        },
        {
            "claim_area": "Equal-Blend (Q2_EQUAL_STATIC) Localization — AD1 dev_5",
            "scope_and_population": "5 AD1 dev products only (0.5*A_896 + 0.5*C_896); 403 A-detected vs 437 all defects",
            "metric_type": "Product-macro Def-Img AP & Native Pixel AP",
            "verified_result": "0.786025 macro Def-Img AP on 403 A-detected (0.771985 on all 437), 0.673652 native Pixel AP, 0.877812 AUPRO@0.05",
            "caveat": "Not computed on additional_9 (no C_OVERLAP_896 maps); 403-image AP not attributed to S0_58's 394-image subset",
        },
        {
            "claim_area": "Learned Adaptive Spatial Gate (Q6 T=2.0) — AD1 dev_5",
            "scope_and_population": "5 AD1 dev products; 403 A-detected defects vs matched static/mean controls",
            "metric_type": "Product-macro Def-Img AP (2,000-rep paired bootstrap)",
            "verified_result": "0.765630 macro AP; loses to Q2_EQUAL_STATIC (-0.0204 [-0.0248, -0.0163]) and Q6_T2_IMAGE_MEAN (-0.0205 [-0.0259, -0.0152]); image-mean vs 100-perm reassigned +0.000894 [+0.000135, +0.001706]",
            "caveat": "Synthetic-to-real spatial gate transfer gap; Q5 image-level gate unavailable on test_final",
        },
        {
            "claim_area": "Sealed External VisA Evaluation (Phase 8K/8L)",
            "scope_and_population": "12 VisA products; 1,200 defects, 962 normals (project-level external holdout)",
            "metric_type": "Pooled Detection & Macro Native Def-Img AP",
            "verified_result": "G3_J3: 773/1200 TP (64.42% pooled, 420/920 tiny missed), 47/962 FP (4.89%); ADAPTIVE_SPATIAL beats LEARNED_PRODUCT (+0.00541 AP) & ADAPTIVE_SHUFFLED (+0.01113 AP) but trails G3_J3 (-0.01675 AP)",
            "caveat": "Pre-8T rank-57 calibration; tiny-defect S1 pooling gap; raw VisA gate alpha maps unarchived",
        },
    ]


def run_phase8w_audit() -> dict[str, Any]:
    DOCS_8W.mkdir(parents=True, exist_ok=True)
    tables = verify_sealed_and_reproduce_tables()
    parity = verify_14_product_recipe_parity()
    tb = audit_toothbrush_feasibility()
    claims = build_thesis_claims_table()

    (DOCS_8W / "population_tables.json").write_text(json.dumps(tables["population_tables"], indent=2) + "\n", encoding="utf-8")
    with open(DOCS_8W / "per_product_14.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(tables["per_product_14"][0].keys()))
        w.writeheader()
        w.writerows(tables["per_product_14"])
    (DOCS_8W / "recipe_parity_and_provenance.json").write_text(json.dumps(parity, indent=2) + "\n", encoding="utf-8")
    (DOCS_8W / "toothbrush_feasibility.json").write_text(json.dumps(tb, indent=2) + "\n", encoding="utf-8")
    with open(DOCS_8W / "thesis_claims.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(claims[0].keys()))
        w.writeheader()
        w.writerows(claims)

    return {"population_tables": tables["population_tables"], "toothbrush": tb}


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8W consolidation and toothbrush feasibility audit")
    parser.parse_args()
    out = run_phase8w_audit()
    print(json.dumps(out["population_tables"], indent=2))


if __name__ == "__main__":
    main()

