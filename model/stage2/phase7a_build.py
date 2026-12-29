"""Phase 7A: Build grounded evidence records, visual inspection cards, and Gemini comparison package."""
from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from model.stage2.phase6d_run_resolution import _generate_source_res_fixture
from model.stage2.phase7a_validator import render_deterministic_explanation, validate_explanation_against_evidence

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
AD1_DIR = ROOT_DIR / "mvtec_anomaly_detection"
PILOT_CATS = ["screw", "cable", "grid", "capsule", "wood"]


def _direction(delta: float, tol: float = 1e-4) -> str:
    if delta > tol:
        return "increased"
    if delta < -tol:
        return "decreased"
    return "unchanged"


def _strongest_region(map_nat: np.ndarray) -> Dict[str, Any]:
    oh, ow = map_nat.shape
    vmax = float(map_nat.max())
    py, px = np.unravel_index(int(np.argmax(map_nat)), map_nat.shape)
    mask_hi = (map_nat >= 0.85 * vmax).astype(np.uint8)
    frac_hi = float(mask_hi.mean())
    is_diffuse = frac_hi > 0.20
    n_lbl, labels = cv2.connectedComponents(mask_hi)
    peak_lbl = int(labels[py, px])
    comp = (labels == peak_lbl) if peak_lbl > 0 else (mask_hi > 0)
    ys, xs = np.where(comp)
    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    return {
        "rule": "connected_component_of_pixels_ge_0.85_max_containing_peak",
        "bbox_xyxy": [x1, y1, x2, y2],
        "peak_xy": [int(px), int(py)],
        "area_frac_above_85pct": round(frac_hi, 5),
        "is_diffuse": bool(is_diffuse),
    }


def main() -> None:
    docs_dir = ROOT_DIR / "docs/phase7a"
    cards_dir = docs_dir / "cards"
    cards_dir.mkdir(parents=True, exist_ok=True)

    # 1. Model Inventory
    def _ckpt_info(rel: str, model_id: str, role: str) -> Dict[str, Any]:
        p = ROOT_DIR / rel
        return {
            "model_id": model_id, "role": role, "checkpoint_path": rel,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else "unavailable",
            "available_artifacts": ["image_score", "map448", "scale2_alpha_28x28", "scale2_branch_dists_28x28", "reference_patch_idx_28x28", "interventions"],
        }

    model_inv = {
        "adaptive_research_primary": _ckpt_info("runs/phase6j/d_reliability_balanced.pt", "D_RELIABILITY_BALANCED", "Primary adaptive scale-2 model (Phase 6J)"),
        "attention_case_study": _ckpt_info("runs/phase6m/m_attn.pt", "M_ATTN", "Local 4x4 cross-attention case study (Phase 6M)"),
        "fixed_references": [
            {"model_id": "B1_SWIN_ONLY_NN", "role": "Fixed Swin-only 4-scale B_16384 baseline (alpha_2=0)", "checkpoint_path": "non_parametric_B_16384", "available_artifacts": ["image_score", "map448"]},
            {"model_id": "FIXED_0010_NN", "role": "Fixed CNN@S2 + Swin@S0,1,3 B_16384 baseline (alpha_2=1)", "checkpoint_path": "non_parametric_B_16384", "available_artifacts": ["image_score", "map448"]},
        ],
        "live_production_demo_separate": {
            "model_id": "P0_15CAT_RESNET50_NN",
            "note": "SEPARATE live AD1 demo model; CNN-Swin gate explanations must NEVER be attached to P0 inspections.",
        },
    }
    (docs_dir / "phase7a_model_inventory.json").write_text(json.dumps(model_inv, indent=2), encoding="utf-8")

    # 2. Evidence Schema v4
    schema_v4 = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "schema_version": "phase7a_inspection_evidence_v4",
        "type": "object",
        "required": [
            "source_id", "product", "model_id", "checkpoint_path", "fixture_set", "synthetic_kind",
            "anomaly_score", "score_rule", "strongest_region_orig_coords", "scale2_branch_evidence",
            "gate_weights_summary", "intervention_effects", "provenance_tiers", "retrospective_research_only",
            "deterministic_explanation",
        ],
    }
    (docs_dir / "explanation_evidence_schema_v4.json").write_text(json.dumps(schema_v4, indent=2), encoding="utf-8")

    # 3. Deterministic example selection across all 5 products (primary_2026)
    dfi = pd.read_csv(ROOT_DIR / "runs/phase6i/phase6i_per_image_results.csv").set_index(["set", "category", "sample_id", "kind"])
    dfj = pd.read_csv(ROOT_DIR / "runs/phase6j/phase6j_per_image_results.csv").set_index(["set", "category", "sample_id", "kind"])
    dfm = pd.read_csv(ROOT_DIR / "runs/phase6m/phase6m_per_image_results.csv").set_index(["set", "category", "sample_id", "kind"])

    selections = [
        ("screw", "mvtec_ad1:screw:train/good/310.png", "clean", "clean_reference"),
        ("screw", "mvtec_ad1:screw:train/good/066.png", "medium_patch", "adaptation_helps_medium"),
        ("cable", "mvtec_ad1:cable:train/good/073.png", "tiny_scar", "tiny_scar_case"),
        ("grid", "mvtec_ad1:grid:train/good/082.png", "medium_patch", "adaptation_neutral"),
        ("capsule", "mvtec_ad1:capsule:train/good/174.png", "tiny_scar", "tiny_scar_capsule"),
        ("capsule", "mvtec_ad1:capsule:train/good/069.png", "medium_patch", "adaptation_helps_capsule"),
        ("screw", "mvtec_ad1:screw:train/good/089.png", "medium_patch", "adaptation_hurts_screw"),
        ("wood", "mvtec_ad1:wood:train/good/179.png", "clean", "diffuse_clean_candidate"),
    ]

    p1 = json.loads((ROOT_DIR / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    val_by_cat = {
        c: sorted([s for s in p1["samples"] if s["category"] == c and s["experimental_split"] == "val_nominal"], key=lambda x: str(x["sample_id"]))
        for c in PILOT_CATS
    }
    py_rng = random.Random(2026)
    np_rng = np.random.Generator(np.random.PCG64(2026))
    raw_fixtures = {}
    for c in PILOT_CATS:
        for r in val_by_cat[c]:
            pil = Image.open(AD1_DIR / r["image_path"]).convert("RGB")
            for kind in ("clean", "tiny_scar", "medium_patch"):
                cor_pil, mask_nat = _generate_source_res_fixture(pil, kind, py_rng, np_rng)
                if (c, str(r["sample_id"]), kind) in {(x[0], x[1], x[2]) for x in selections}:
                    raw_fixtures[(c, str(r["sample_id"]), kind)] = (cor_pil, mask_nat)

    records: List[Dict[str, Any]] = []
    # Process one category at a time to bound RAM
    for idx_sel, (cat, sid, kind, role_tag) in enumerate(selections):
        npz_j = np.load(ROOT_DIR / f"runs/phase6j/maps/primary_2026/{cat}_maps.npz")
        npz_m = np.load(ROOT_DIR / f"runs/phase6m/maps/primary_2026/{cat}_maps.npz")
        sids_j, kinds_j = npz_j["sample_id"].tolist(), npz_j["kind"].tolist()
        j = next(k for k in range(len(sids_j)) if sids_j[k] == sid and kinds_j[k] == kind)

        cor_pil, mask_nat = raw_fixtures[(cat, sid, kind)]
        ow, oh = cor_pil.size
        m_d_448 = npz_j["map448_D_RELIABILITY_BALANCED"][j]
        m_d_nat = cv2.resize(m_d_448, (ow, oh), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        m_mean_448 = npz_j["map448_D_MEAN_S2"][j]
        m_shuf_448 = npz_j["map448_D_SHUFFLED_S2"][j]
        dc2_28 = npz_j["d_cnn_s2_28x28"][j]
        dv2_28 = npz_j["d_swin_s2_28x28"][j]
        al_28 = npz_j["d_alpha_28x28"][j]
        al_nat = cv2.resize(F.interpolate(torch.from_numpy(al_28).view(1, 1, 28, 28), size=(448, 448), mode="bilinear", align_corners=False).squeeze().numpy(), (ow, oh), interpolation=cv2.INTER_LINEAR)

        reg = _strongest_region(m_d_nat)
        x1, y1, x2, y2 = reg["bbox_xyxy"]
        pred_mask = np.zeros((oh, ow), dtype=bool)
        pred_mask[y1 : y2 + 1, x1 : x2 + 1] = True

        row_j = dfj.loc[("primary_2026", cat, sid, kind)]
        row_i = dfi.loc[("primary_2026", cat, sid, kind)]
        row_m = dfm.loc[("primary_2026", cat, sid, kind)]

        sc_d = float(row_j["score_D_RELIABILITY_BALANCED"])
        sc_mean = float(row_j["score_D_MEAN_S2"])
        sc_shuf = float(row_j["score_D_SHUFFLED_S2"])
        sc_b1 = float(row_i["score_B1_SWIN_ONLY_NN"])
        sc_fix = float(row_i["score_FIXED_0010_NN"])

        rec: Dict[str, Any] = {
            "source_id": sid,
            "product": cat,
            "model_id": "D_RELIABILITY_BALANCED",
            "checkpoint_path": "runs/phase6j/d_reliability_balanced.pt",
            "fixture_set": "primary_2026",
            "synthetic_kind": kind,
            "selection_role": role_tag,
            "anomaly_score": round(sc_d, 6),
            "score_rule": "max_over_448x448_4scale_fused_map_no_threshold_pass_fail",
            "strongest_region_orig_coords": reg,
            "scale2_branch_evidence": {
                "d_cnn_s2_peak": round(float(dc2_28.max()), 6),
                "d_swin_s2_peak": round(float(dv2_28.max()), 6),
                "d_cnn_s2_mean": round(float(dc2_28.mean()), 6),
                "d_swin_s2_mean": round(float(dv2_28.mean()), 6),
            },
            "gate_weights_summary": {
                "alpha_convention": "1.0=CNN_at_scale2, 0.0=Swin_at_scale2",
                "alpha_in_predicted_region_mean": round(float(al_nat[pred_mask].mean()), 6),
                "alpha_rest_of_image_mean": round(float(al_nat[~pred_mask].mean()) if (~pred_mask).any() else float(al_nat.mean()), 6),
                "alpha_global_mean": round(float(al_28.mean()), 6),
            },
            "intervention_effects": {
                "score_delta_mean_minus_model": round(sc_mean - sc_d, 6),
                "direction_mean": _direction(sc_mean - sc_d),
                "score_delta_shuffled_minus_model": round(sc_shuf - sc_d, 6),
                "direction_shuffled": _direction(sc_shuf - sc_d),
                "score_delta_b1_swin_minus_model": round(sc_b1 - sc_d, 6),
                "score_delta_fixed0010_cnn_minus_model": round(sc_fix - sc_d, 6),
                "m_attn_case_study_score": round(float(row_m["score_M_ATTN"]), 6),
                "m_attn_delta_uniform_minus_attn": round(float(row_m["score_M_ATTN_UNIFORM"] - row_m["score_M_ATTN"]), 6),
                "m_attn_delta_transferred_minus_attn": round(float(row_m["score_M_ATTN_TRANSFERRED"] - row_m["score_M_ATTN"]), 6),
            },
            "provenance_tiers": {
                "available_at_inference": ["anomaly_score", "strongest_region_orig_coords", "scale2_branch_evidence", "gate_weights_summary"],
                "requires_additional_model_pass": ["intervention_effects"],
                "requires_ground_truth_mask": ["retrospective_research_only"],
            },
            "retrospective_research_only": {
                "pix_ap_d_reliability": round(float(row_j["pix_ap_D_RELIABILITY_BALANCED"]), 6) if kind != "clean" else None,
                "pix_ap_b1_swin": round(float(row_i["pix_ap_B1_SWIN_ONLY_NN"]), 6) if kind != "clean" else None,
                "pix_ap_fixed0010_cnn": round(float(row_i["pix_ap_FIXED_0010_NN"]), 6) if kind != "clean" else None,
                "pix_ap_m_attn": round(float(row_m["pix_ap_M_ATTN"]), 6) if kind != "clean" else None,
            },
        }
        rec["deterministic_explanation"] = render_deterministic_explanation(rec)
        errs = validate_explanation_against_evidence(rec["deterministic_explanation"], rec)
        assert not errs, f"Validation failed on deterministic explanation: {errs}"
        records.append(rec)

        # Render local inspection card (comparable display scale across D, MEAN, SHUF)
        vmax_shared = max(float(m_d_448.max()), float(m_mean_448.max()), float(m_shuf_448.max()), 1.0)
        fig, axes = plt.subplots(1, 6, figsize=(19, 3.3))
        axes[0].imshow(cor_pil)
        rect = plt.Rectangle((x1, y1), max(1, x2 - x1), max(1, y2 - y1), fill=False, edgecolor="cyan", linewidth=1.5)
        axes[0].add_patch(rect)
        axes[0].set_title(f"{cat} ({kind})\nscore={sc_d:.2f}")
        axes[1].imshow(m_d_448, cmap="inferno", vmin=0.0, vmax=vmax_shared); axes[1].set_title("D_REL Map")
        axes[2].imshow(cv2.resize(dc2_28, (448, 448), interpolation=cv2.INTER_NEAREST), cmap="magma"); axes[2].set_title(f"S2 CNN (pk={dc2_28.max():.1f})")
        axes[3].imshow(al_28, cmap="viridis", vmin=0.0, vmax=1.0); axes[3].set_title(f"Gate alpha_2\nreg={rec['gate_weights_summary']['alpha_in_predicted_region_mean']:.2f}")
        axes[4].bar(["D", "Mean", "Shuf", "B1", "Fix"], [sc_d, sc_mean, sc_shuf, sc_b1, sc_fix], color=["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#d62728"])
        axes[4].set_title("Intervention Scores")
        axes[5].imshow(cor_pil); axes[5].contour(mask_nat, levels=[0.5], colors="lime", linewidths=1.2)
        axes[5].set_title("RESEARCH ONLY\n(GT Mask)")
        for ax_i, ax in enumerate(axes):
            if ax_i != 4:
                ax.axis("off")
        fig.tight_layout()
        fig.savefig(cards_dir / f"card_{idx_sel:02d}_{cat}_{kind}.png", dpi=140)
        plt.close(fig)
        del npz_j, npz_m

    (docs_dir / "phase7a_evidence_records.json").write_text(json.dumps(records, indent=2), encoding="utf-8")

    # 4. Gemini Comparison Package (evidence-only inputs, prompt, schema, rubric)
    gemini_inputs = [
        {k: v for k, v in r.items() if k not in ("retrospective_research_only", "deterministic_explanation")}
        for r in records
    ]
    (docs_dir / "gemini_inputs.json").write_text(json.dumps(gemini_inputs, indent=2), encoding="utf-8")
    (docs_dir / "gemini_prompt.txt").write_text(
        "You are summarizing an industrial surface inspection produced by the adaptive CNN-Swin model (D_RELIABILITY_BALANCED).\n"
        "Use ONLY the provided JSON evidence fields. Cite the exact field name in brackets after each factual claim.\n"
        "Rules:\n"
        "1. Do NOT invent defect types (e.g., crack, scratch), physical root causes, severity levels, or repair instructions.\n"
        "2. Do NOT claim pass/fail status (no frozen threshold is applied).\n"
        "3. Do NOT convert raw anomaly scores or gate weights into probabilities or confidence.\n"
        "4. Do NOT confuse this adaptive CNN-Swin model with the live P0 demo.\n"
        "5. State uncertainty explicitly when ground-truth masks are absent.\n",
        encoding="utf-8",
    )
    (docs_dir / "gemini_response_schema.json").write_text(json.dumps({
        "type": "object",
        "required": ["summary", "observed_evidence_claims", "intervention_claims", "unknowns"],
        "properties": {
            "summary": {"type": "string"},
            "observed_evidence_claims": {"type": "array", "items": {"type": "string"}},
            "intervention_claims": {"type": "array", "items": {"type": "string"}},
            "unknowns": {"type": "array", "items": {"type": "string"}},
        },
    }, indent=2), encoding="utf-8")
    (docs_dir / "gemini_evaluation_rubric.md").write_text(
        "# Blinded Explanation Evaluation Rubric (1–5 Scale)\n\n"
        "1. **Factual Accuracy:** Every number and direction of intervention change matches the JSON evidence record (`0` fabricated numbers).\n"
        "2. **Clarity:** Inspector can immediately read the anomaly score, original-coordinate region, and branch/gate behavior.\n"
        "3. **Usefulness to Inspector:** Distinguishes localized vs diffuse evidence and reports whether mean/shuffled controls change the verdict.\n"
        "4. **Appropriate Uncertainty:** Explicitly avoids inventing defect types, physical causes, pass/fail decisions, or causal claims.\n",
        encoding="utf-8",
    )
    print(f"Built {len(records)} grounded evidence records, 8 visual cards, and Gemini comparison package in docs/phase7a/.")


if __name__ == "__main__":
    main()
