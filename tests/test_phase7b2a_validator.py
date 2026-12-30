"""Phase 7B.2A tests: versioned validator v2 (boundary >= vs >, clause-level disclaimers) and execution-block checks."""
from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import pytest

from model.stage2.phase7b1_validator import EvidenceGroundingValidator, render_deterministic_structured
from model.stage2.phase7b2_runner import (
    PersistentAttemptLedger,
    check_preflight_passed,
    execute_phase7b2_stage,
)
from model.stage2.phase7b2a_validator import EvidenceGroundingValidatorV2

ROOT_DIR = Path(__file__).resolve().parent.parent


def _case0() -> dict:
    return json.loads((ROOT_DIR / "docs/phase7b2/sanitized_inputs.json").read_text())[0]


def test_v2_ge85_boundary_and_confidence_disclaimers():
    rec = _case0()
    v2 = EvidenceGroundingValidatorV2()
    base = render_deterministic_structured(rec)
    assert v2.validate(base, rec)["valid"] is True

    # 1. "at least 85% of the peak score" -> supported
    ok_ge = copy.deepcopy(base)
    ok_ge["localization_explanation"] = (
        "The strongest region includes pixels at least 85% of the peak score [strongest_region_orig_coords]."
    )
    assert v2.validate(ok_ge, rec)["valid"] is True

    # 2. "above 85% of the peak score" -> boundary mismatch
    bad_gt = copy.deepcopy(base)
    bad_gt["localization_explanation"] = (
        "The strongest region includes pixels above 85% of the peak score [strongest_region_orig_coords]."
    )
    res_gt = v2.validate(bad_gt, rec)
    assert res_gt["valid"] is False
    assert any("Boundary mismatch" in e for e in res_gt["errors"])

    # 3. "85% of the image is defective" -> unsupported
    bad_def = copy.deepcopy(base)
    bad_def["localization_explanation"] = "85% of the image is defective [strongest_region_orig_coords]."
    assert v2.validate(bad_def, rec)["valid"] is False

    # 4. "85% confidence" -> unsupported
    bad_conf = copy.deepcopy(base)
    bad_conf["uncertainty_and_limitations"] = "The model reports 85% confidence."
    assert v2.validate(bad_conf, rec)["valid"] is False

    # 5. "The score is not a probability" -> valid disclaimer
    ok_disc = copy.deepcopy(base)
    ok_disc["uncertainty_and_limitations"] = "The score is not a probability."
    assert v2.validate(ok_disc, rec)["valid"] is True

    # 6. "The score is not a probability, but the model is 85% confident" -> unsupported
    bad_mixed = copy.deepcopy(base)
    bad_mixed["uncertainty_and_limitations"] = "The score is not a probability, but the model is 85% confident."
    assert v2.validate(bad_mixed, rec)["valid"] is False

    # 7. Negated disclaimer followed by a separate unsupported claim -> unsupported
    bad_two_sent = copy.deepcopy(base)
    bad_two_sent["uncertainty_and_limitations"] = (
        "Scores do not represent confidence. However, there is high probability of a defect."
    )
    assert v2.validate(bad_two_sent, rec)["valid"] is False


def test_original_v1_preserved_and_execution_remains_blocked(tmp_path):
    rec = _case0()
    raw_fl = json.loads((ROOT_DIR / "runs/phase7b2/raw_responses/gemini-3.5-flash-lite/case_9b7c55a9.json").read_text())
    v1 = EvidenceGroundingValidator()
    v1_res = v1.validate(raw_fl["parsed"], rec)
    assert v1_res["valid"] is False
    assert len(v1_res["errors"]) == 3

    # Copy current docs/runs to tmp_path and verify execution remains blocked with mocked providers
    docs_cp = tmp_path / "docs"
    runs_cp = tmp_path / "runs"
    shutil.copytree(ROOT_DIR / "docs/phase7b2", docs_cp)
    shutil.copytree(ROOT_DIR / "runs/phase7b2", runs_cp)

    # Ledger state: >=1 attempted (1 before Helium diagnostic, 2 after), Flash-Lite case_9b7c55a9 cannot be repeated
    ledger_before = PersistentAttemptLedger(runs_cp / "attempt_ledger.json", max_total=16, max_per_model=8)
    prev_reserved = ledger_before.summary()["total_reserved"]
    assert prev_reserved >= 1
    assert ledger_before.reserve("gemini-3.5-flash-lite", "case_9b7c55a9") is False

    class _FailIfCalled:
        def __init__(self):
            self.calls = 0
        def generate(self, r):
            self.calls += 1
            raise AssertionError("Should not be called!")

    mock_provs = {"gemini-3.5-flash-lite": _FailIfCalled(), "gemini-helium": _FailIfCalled()}

    # Stage 2 remains blocked
    assert check_preflight_passed(runs_cp)["passed"] is False
    with pytest.raises(RuntimeError, match="PREFLIGHT_STOP_RULE"):
        execute_phase7b2_stage("remaining", providers_override=mock_provs, docs_dir=docs_cp, runs_dir=runs_cp)

    # Restarting preserves ledger & cap, and Flash-Lite case_9b7c55a9 cannot be repeated
    ledger_restarted = PersistentAttemptLedger(runs_cp / "attempt_ledger.json", max_total=16, max_per_model=8)
    assert ledger_restarted.summary()["total_reserved"] == prev_reserved
    assert mock_provs["gemini-3.5-flash-lite"].calls == 0
    assert mock_provs["gemini-helium"].calls == 0

