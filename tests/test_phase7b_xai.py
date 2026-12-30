"""Phase 7B tests: leak-free allowlist, strengthened validator (all 8 failure modes), and dry-run runner."""
from __future__ import annotations

import copy
import json
from pathlib import Path

from model.stage2.phase7b_runner import build_offline_package
from model.stage2.phase7b_validator import (
    check_no_answer_leakage,
    render_deterministic_explanation,
    sanitize_evidence_record,
    validate_explanation_against_evidence,
)

ROOT_DIR = Path(__file__).resolve().parent.parent


def _sample_sanitized() -> dict:
    raw = json.loads((ROOT_DIR / "docs/phase7a/phase7a_evidence_records.json").read_text(encoding="utf-8"))[1]
    return sanitize_evidence_record(raw, case_id="case_deadbeef")


def test_allowlist_removes_all_leakage_and_matches_both_renderers():
    preview = build_offline_package()
    assert preview["external_calls_executed"] == 0
    assert preview["total_planned_requests"] == 8

    san_list = json.loads((ROOT_DIR / "docs/phase7b/sanitized_inputs.json").read_text(encoding="utf-8"))
    assert len(san_list) == 8
    for san in san_list:
        assert check_no_answer_leakage(san) == []
        det = render_deterministic_explanation(san)
        assert validate_explanation_against_evidence(det, san) == []


def test_eight_failure_modes_positive_and_negative():
    san = _sample_sanitized()
    good = render_deterministic_explanation(san)
    assert validate_explanation_against_evidence(good, san) == []

    # 1. Wrong number, units, or score direction
    assert validate_explanation_against_evidence("Score was 99.99 [anomaly_score].", san)
    assert validate_explanation_against_evidence("Region bbox is in mm units.", san)
    assert validate_explanation_against_evidence("Replacing with the mean gate increased the score.", san)

    # 2. Claiming a decision changed when only the score changed
    assert validate_explanation_against_evidence("The mean intervention caused the decision changed outcome.", san)

    # 3. Treating raw distance or gate weight as confidence
    assert validate_explanation_against_evidence("The model has 95.0% confidence in this score.", san)

    # 4. Inventing defect type, severity, physical cause, or repair advice
    assert validate_explanation_against_evidence("A surface crack caused by tool wear requires repair.", san)

    # 5. Calling an attention map Grad-CAM or attention rollout
    assert validate_explanation_against_evidence("The Swin attention rollout highlights the box.", san)

    # 6. Describing CNN-Swin fusion for a P0 inspection
    p0_san = copy.deepcopy(san)
    p0_san["model_id"] = "P0_15CAT_RESNET50_NN"
    assert validate_explanation_against_evidence("The CNN-Swin adaptive gate alpha_2 selected CNN.", p0_san)

    # 7. Claiming no anomaly was detected without a frozen decision
    assert validate_explanation_against_evidence("No anomaly was detected on this part.", san)

    # 8. Citing a real evidence field that does not support the sentence
    assert validate_explanation_against_evidence("The raw anomaly score is 26.6906 [anomaly_score].", san)
    assert validate_explanation_against_evidence("Peak CNN distance is 9.5727 [nonexistent_field].", san)

