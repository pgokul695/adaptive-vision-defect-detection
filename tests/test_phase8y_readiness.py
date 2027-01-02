"""Unit tests for Phase 8Y human study readiness & response validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from model.stage2.phase8y_readiness import (
    COMP_FIELDS,
    KEY_V2,
    LIKERT_FIELDS,
    OMITTED_IN_X0,
    REVIEWERS,
    analyze_phase8a_responses,
)


def _make_valid_payload(rid: str, key_rows: list[dict]) -> dict:
    resps = []
    for r in key_rows:
        item = {"case_id": r["case_id"]}
        for lf in LIKERT_FIELDS:
            item[lf] = 4
        for cf in COMP_FIELDS:
            item[cf] = "not_specified" if cf in OMITTED_IN_X0 else "ans"
        resps.append(item)
    return {"reviewer_id": rid, "responses": resps}


def test_response_validation_roundtrip_and_error_cases(tmp_path: Path) -> None:
    key_rows = json.loads(KEY_V2.read_text(encoding="utf-8"))
    files = {}
    for rid in REVIEWERS:
        p = tmp_path / f"phase8a_responses_{rid}.json"
        p.write_text(json.dumps(_make_valid_payload(rid, key_rows)), encoding="utf-8")
        files[rid] = p

    res = analyze_phase8a_responses(files, KEY_V2)
    assert res["total_ratings"] == 72
    assert res["inter_rater_agreement_computable"] is False

    # Reviewer ID mismatch
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(_make_valid_payload("R2", key_rows)), encoding="utf-8")
    with pytest.raises(ValueError, match="Reviewer ID mismatch"):
        analyze_phase8a_responses({"R1": bad}, KEY_V2)

    # Duplicate case_id
    dup_payload = _make_valid_payload("R1", key_rows)
    dup_payload["responses"].append(dup_payload["responses"][0])
    dup = tmp_path / "dup.json"
    dup.write_text(json.dumps(dup_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        analyze_phase8a_responses({"R1": dup}, KEY_V2)

    # Incomplete responses
    inc_payload = _make_valid_payload("R1", key_rows)
    inc_payload["responses"] = inc_payload["responses"][:-1]
    inc = tmp_path / "inc.json"
    inc.write_text(json.dumps(inc_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="Incomplete"):
        analyze_phase8a_responses({"R1": inc}, KEY_V2)

