"""Phase 7B.2B tests: _strongest_region cutoff/component semantics and single Helium diagnostic guarantees."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from model.stage2.phase7a_build import _strongest_region
from model.stage2.phase7b1_providers import GeminiExplanationProvider
from model.stage2.phase7b1_runner import PROMPT_TEXT, RESPONSE_SCHEMA
from model.stage2.phase7b1_validator import EvidenceGroundingValidator, render_deterministic_structured
from model.stage2.phase7b2_runner import (
    PREFLIGHT_CASE_ID,
    PersistentAttemptLedger,
    check_preflight_passed,
    execute_phase7b2_stage,
    make_phase7b2_registry,
)
from model.stage2.phase7b2a_validator import EvidenceGroundingValidatorV2

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_strongest_region_exact_cutoff_and_disconnected_component():
    # 10x10 map (100 pixels), vmax=10.0, cutoff=8.5
    m = np.zeros((10, 10), dtype=np.float32)
    # Peak component at (2,2) with peak 10.0 and an exact-cutoff pixel 8.5 at (2,3)
    m[2, 2] = 10.0
    m[2, 3] = 8.5
    # Second disconnected high-scoring region at (8,8), (8,9) with 9.0
    m[8, 8] = 9.0
    m[8, 9] = 9.0

    reg = _strongest_region(m)
    assert reg["peak_xy"] == [2, 2]
    # bbox covers ONLY the peak component ([2,2] to [3,2]), including the exact 8.5 pixel (>=)
    assert reg["bbox_xyxy"] == [2, 2, 3, 2]
    # area_frac_above_85pct counts ALL 4 qualifying pixels across the whole 100-px image (4/100 = 0.04)
    assert reg["area_frac_above_85pct"] == 0.04


def test_helium_diagnostic_guarantees_and_stage2_still_blocked(tmp_path):
    docs_cp = tmp_path / "docs"
    runs_cp = tmp_path / "runs"
    shutil.copytree(ROOT_DIR / "docs/phase7b2", docs_cp)
    shutil.copytree(ROOT_DIR / "runs/phase7b2", runs_cp)

    ledger = PersistentAttemptLedger(runs_cp / "attempt_ledger.json", max_total=16, max_per_model=8)
    assert ledger.summary()["total_reserved"] >= 1
    assert ledger.reserve("gemini-3.5-flash-lite", PREFLIGHT_CASE_ID) is False

    # Simulate single diagnostic Helium call on a fresh ledger slot (case_88307939 if PREFLIGHT_CASE_ID already reserved)
    test_cid = PREFLIGHT_CASE_ID if ledger.reserve("gemini-helium", PREFLIGHT_CASE_ID) else "case_88307939"
    if test_cid == "case_88307939":
        assert ledger.reserve("gemini-helium", test_cid) is True
    assert ledger.summary()["total_reserved"] >= 2

    san0 = json.loads((docs_cp / "sanitized_inputs.json").read_text())[0]
    hel_resp = render_deterministic_structured(san0)
    raw_rec = {
        "status": "ok",
        "finish_reason": "FinishReason.STOP",
        "model_id": "gemini-helium",
        "parsed": hel_resp,
        "valid": True,
        "case_id": PREFLIGHT_CASE_ID,
    }
    p_hel = runs_cp / "raw_responses/gemini-helium" / f"{PREFLIGHT_CASE_ID}.json"
    p_hel.parent.mkdir(parents=True, exist_ok=True)
    p_hel.write_text(json.dumps(raw_rec, indent=2), encoding="utf-8")

    # Both validators score the same raw Helium response offline
    v1 = EvidenceGroundingValidator()
    v2 = EvidenceGroundingValidatorV2()
    assert v1.validate(raw_rec["parsed"], san0)["valid"] is True
    assert v2.validate(raw_rec["parsed"], san0)["valid"] is True

    # Even a successful Helium diagnostic CANNOT unlock Stage 2 because Flash-Lite preflight failed
    pf = check_preflight_passed(runs_cp, PREFLIGHT_CASE_ID)
    assert pf["passed"] is False
    with pytest.raises(RuntimeError, match="PREFLIGHT_STOP_RULE"):
        execute_phase7b2_stage("remaining", docs_dir=docs_cp, runs_dir=runs_cp)

    # Confirm Helium dry-run payload matches frozen settings
    reg = make_phase7b2_registry()
    payload = GeminiExplanationProvider(reg.get("gemini-helium"), PROMPT_TEXT, RESPONSE_SCHEMA, timeout_s=90.0).build_request_payload(san0)
    assert payload["model"] == "gemini-helium"
    assert payload["config"]["thinking_level"] == "MINIMAL"
    assert payload["config"]["max_output_tokens"] == 2048
    assert payload["config"]["timeout_s"] == 90.0
    assert payload["config"]["http_retry_attempts"] == 1

