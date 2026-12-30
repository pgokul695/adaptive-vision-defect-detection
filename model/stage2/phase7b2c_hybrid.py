"""Phase 7B.2C: Hybrid explanation prototype (verified local facts + optional mocked plain-language writer)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from model.stage2.phase7b1_validator import render_deterministic_structured, structured_to_blinded_text
from model.stage2.phase7b2a_validator import EvidenceGroundingValidatorV2

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
SANITIZED_PATH = ROOT_DIR / "docs/phase7b2/sanitized_inputs.json"


@dataclass(frozen=True)
class VerifiedFact:
    evidence_id: str
    tier: str  # "inference_evidence" | "additional_pass_interventions" | "uncertainty"
    label: str
    statement: str


def extract_verified_facts(rec: Dict[str, Any]) -> List[VerifiedFact]:
    """Extract all measured facts deterministically with stable evidence IDs and zero technical rule IDs."""
    inf = rec["inference_evidence"]
    reg = inf["strongest_region_orig_coords"]
    br = inf["scale2_branch_evidence"]
    gt = inf["gate_weights_summary"]
    iv = rec["additional_pass_interventions"]

    x1, y1, x2, y2 = reg["bbox_xyxy"]
    px, py = reg["peak_xy"]
    pct_whole = reg["area_frac_above_85pct"] * 100.0

    facts = [
        VerifiedFact(
            evidence_id="E1_PRODUCT_SCORE",
            tier="inference_evidence",
            label="Product & Anomaly Score",
            statement=(
                f"Inspected {rec['product']} ({rec['case_id']}) with experimental model {rec['model_id']}. "
                f"The raw anomaly score is {inf['anomaly_score']:.4f}; no image-level pass/fail decision threshold is available."
            ),
        ),
        VerifiedFact(
            evidence_id="E2_LOCALIZATION",
            tier="inference_evidence",
            label="Strongest Region & Area",
            statement=(
                f"The peak-containing region (pixels at least 85% of the map's peak score) spans box [{x1}, {y1}, {x2}, {y2}] "
                f"with peak at ({px}, {py}). Across the entire image, {pct_whole:.3f}% of pixels meet at least 85% of the peak score."
            ),
        ),
        VerifiedFact(
            evidence_id="E3_BRANCH_EVIDENCE",
            tier="inference_evidence",
            label="Scale-2 CNN & Swin Distances",
            statement=(
                f"At scale 2, normalized nearest-neighbor distances are CNN peak {br['d_cnn_s2_peak']:.4f} "
                f"(mean {br['d_cnn_s2_mean']:.4f}) and Swin peak {br['d_swin_s2_peak']:.4f} (mean {br['d_swin_s2_mean']:.4f})."
            ),
        ),
        VerifiedFact(
            evidence_id="E4_ADAPTIVE_FUSION",
            tier="inference_evidence",
            label="Scale-2 Adaptive Gate Weights",
            statement=(
                f"At scale 2 only (1.0=CNN, 0.0=Swin), mean CNN weight is {gt['alpha_in_predicted_region_mean']:.4f} inside "
                f"the predicted region versus {gt['alpha_rest_of_image_mean']:.4f} elsewhere (global mean {gt['alpha_global_mean']:.4f}). "
                f"A higher gate weight does not by itself prove better detection."
            ),
        ),
        VerifiedFact(
            evidence_id="E5_INTERVENTIONS",
            tier="additional_pass_interventions",
            label="Additional-Pass Interventions",
            statement=(
                f"In separate additional-pass checks (not available in single-pass inference), replacing the adaptive gate with its "
                f"training-normal mean changed the raw score by {iv['score_delta_mean_minus_model']:+.4f} ({iv['direction_mean']}), "
                f"and shuffling gate maps changed it by {iv['score_delta_shuffled_minus_model']:+.4f} ({iv['direction_shuffled']})."
            ),
        ),
        VerifiedFact(
            evidence_id="E6_UNCERTAINTY",
            tier="uncertainty",
            label="Limitations & Model Separation",
            statement=(
                "Pass/fail status, defect type, physical root cause, and ground-truth accuracy are unavailable. "
                "This experimental CNN-Swin model is separate from the deployed P0 pipeline."
            ),
        ),
    ]
    return facts


def render_hybrid_local_prose(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministic inspector-facing prose rendered locally from verified facts (NOT Gemini)."""
    facts = extract_verified_facts(rec)
    prose = "\n".join(f"- **{f.label}** [{f.evidence_id}]: {f.statement}" for f in facts)
    return {
        "case_id": rec["case_id"],
        "generator": "HYBRID_LOCAL_DETERMINISTIC_NOT_GEMINI",
        "facts": [asdict(f) for f in facts],
        "inspector_prose": prose,
    }


class MockedGeminiWritingInterface:
    """Offline mocked writing interface: organizes verified facts into plain language, guarded by validator v2."""

    def __init__(self, writer_fn: Optional[Callable[[List[VerifiedFact]], Dict[str, Any]]] = None) -> None:
        self.writer_fn = writer_fn
        self.validator = EvidenceGroundingValidatorV2()

    def compose(self, rec: Dict[str, Any]) -> Dict[str, Any]:
        facts = extract_verified_facts(rec)
        if self.writer_fn is None:
            return render_hybrid_local_prose(rec)
        candidate = self.writer_fn(facts)
        v = self.validator.validate(candidate, rec)
        if not v["valid"]:
            local = render_hybrid_local_prose(rec)
            local["mocked_writer_rejected"] = True
            local["rejection_errors"] = v["errors"]
            return local
        return {
            "case_id": rec["case_id"],
            "generator": "MOCKED_GEMINI_WRITER_VALIDATED",
            "facts": [asdict(f) for f in facts],
            "structured": candidate,
        }


def build_phase7b2c_prototype(
    docs_dir: Path = ROOT_DIR / "docs/phase7b2c",
    runs_dir: Path = ROOT_DIR / "runs/phase7b2c",
) -> List[Dict[str, Any]]:
    docs_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)
    cases: List[Dict[str, Any]] = json.loads(SANITIZED_PATH.read_text(encoding="utf-8"))

    side_by_side: List[Dict[str, Any]] = []
    for rec in cases:
        t0_struct = render_deterministic_structured(rec)
        t0_text = structured_to_blinded_text(t0_struct)
        hybrid = render_hybrid_local_prose(rec)
        side_by_side.append({
            "case_id": rec["case_id"],
            "product": rec["product"],
            "t0_deterministic_text": t0_text,
            "hybrid_local_deterministic_text": hybrid["inspector_prose"],
            "generator_label": hybrid["generator"],
            "facts": hybrid["facts"],
        })

    (docs_dir / "hybrid_explanations_8cases.json").write_text(json.dumps(side_by_side, indent=2), encoding="utf-8")
    (runs_dir / "hybrid_outputs.json").write_text(json.dumps(side_by_side, indent=2), encoding="utf-8")
    return side_by_side

