"""Phase 7B.2C offline tests: hybrid prototype, mocked writer rejection, semantics, and ledger preservation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from model.stage2.phase7b1_validator import render_deterministic_structured
from model.stage2.phase7b2a_validator import EvidenceGroundingValidatorV2
from model.stage2.phase7b2c_hybrid import (
    MockedGeminiWritingInterface,
    build_phase7b2c_prototype,
    extract_verified_facts,
    render_hybrid_local_prose,
)

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_hybrid_prototype_all_8_cases_and_no_technical_rule_ids(tmp_path):
    out = build_phase7b2c_prototype(docs_dir=tmp_path / "docs", runs_dir=tmp_path / "runs")
    assert len(out) == 8
    for item in out:
        assert item["generator_label"] == "HYBRID_LOCAL_DETERMINISTIC_NOT_GEMINI"
        prose = item["hybrid_local_deterministic_text"]
        assert "connected_component_of_pixels_ge_0.85_max_containing_peak" not in prose
        assert "max_over_448x448_4scale_fused_map_no_threshold_pass_fail" not in prose
        assert "additional-pass" in prose.lower()
        assert "deployed p0" in prose.lower()
        assert len(item["facts"]) == 6


def test_mocked_writer_rejects_bad_claims_and_accepts_grounded(tmp_path):
    rec = json.loads((ROOT_DIR / "docs/phase7b2/sanitized_inputs.json").read_text())[0]

    # 1. Grounded mocked writer passes
    good_iface = MockedGeminiWritingInterface(writer_fn=lambda facts: render_deterministic_structured(rec))
    res_good = good_iface.compose(rec)
    assert res_good["generator"] == "MOCKED_GEMINI_WRITER_VALIDATED"

    # 2. Unsupported causal / weight-equals-improvement claim falls back to local deterministic
    def _bad_causal(facts):
        s = render_deterministic_structured(rec)
        s["adaptive_fusion_explanation"] = "Higher weight means better detection; crack caused by tool wear."
        return s

    res_bad = MockedGeminiWritingInterface(writer_fn=_bad_causal).compose(rec)
    assert res_bad["generator"] == "HYBRID_LOCAL_DETERMINISTIC_NOT_GEMINI"
    assert res_bad["mocked_writer_rejected"] is True

    # 3. Missing threshold / P0 confusion rejected by v2
    v2 = EvidenceGroundingValidatorV2()
    bad_p0 = render_deterministic_structured(rec)
    bad_p0["uncertainty_and_limitations"] = "The deployed P0 bank passed inspection with 90% confidence."
    assert v2.validate(bad_p0, rec)["valid"] is False

    # 4. Negated disclaimer accepted by v2
    ok_neg = render_deterministic_structured(rec)
    ok_neg["uncertainty_and_limitations"] = "Scores do not represent confidence or probability."
    assert v2.validate(ok_neg, rec)["valid"] is True


def test_historical_hashes_and_ledger_unchanged():
    lock_sha = hashlib.sha256((ROOT_DIR / "docs/phase7b2/phase7b2_protocol_lock.json").read_bytes()).hexdigest()
    assert lock_sha == "ae88e187c70b4c11106263fa46e3836ae7d5549ea79bb6cc7e3d42a5baea1133"
    ledger = json.loads((ROOT_DIR / "runs/phase7b2/attempt_ledger.json").read_text())
    assert ledger["total_reserved"] == 2
    assert set(ledger["attempts"].keys()) == {
        "gemini-3.5-flash-lite::case_9b7c55a9",
        "gemini-helium::case_9b7c55a9",
    }

