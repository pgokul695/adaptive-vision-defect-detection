"""Phase 7C offline tests: isolated ledger states, semantics, blinding, HTML key isolation, and archive hashes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from model.stage2.phase7a_build import _strongest_region
from model.stage2.phase7b1_validator import render_deterministic_structured
from model.stage2.phase7b2_runner import PersistentAttemptLedger, check_preflight_passed
from model.stage2.phase7b2a_validator import EvidenceGroundingValidatorV2
from model.stage2.phase7c_human_analysis import analyze_human_ratings

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_isolated_ledger_states(tmp_path):
    # 1. Empty ledger
    l0 = PersistentAttemptLedger(tmp_path / "empty.json", max_total=16, max_per_model=8)
    assert l0.summary()["total_reserved"] == 0

    # 2. One attempted request & failed preflight
    r1 = tmp_path / "runs1"
    l1 = PersistentAttemptLedger(r1 / "ledger.json", max_total=16, max_per_model=8)
    assert l1.reserve("gemini-3.5-flash-lite", "case_9b7c55a9") is True
    l1.mark_finished("gemini-3.5-flash-lite", "case_9b7c55a9", "ok")
    assert check_preflight_passed(r1, "case_9b7c55a9")["passed"] is False

    # 3. Two attempted requests & duplicate across restart
    assert l1.reserve("gemini-helium", "case_9b7c55a9") is True
    l1_restarted = PersistentAttemptLedger(r1 / "ledger.json", max_total=16, max_per_model=8)
    assert l1_restarted.summary()["total_reserved"] == 2
    assert l1_restarted.reserve("gemini-3.5-flash-lite", "case_9b7c55a9") is False

    # 4. Exhausted budget & interrupted request
    l_cap = PersistentAttemptLedger(tmp_path / "cap.json", max_total=2, max_per_model=1)
    assert l_cap.reserve("gemini-3.5-flash-lite", "c1") is True  # stays reserved_in_flight (interrupted)
    assert l_cap.reserve("gemini-3.5-flash-lite", "c2") is False  # per-model cap=1
    assert l_cap.reserve("gemini-helium", "c1") is True
    assert l_cap.reserve("gemini-helium", "c2") is False  # total cap=2


def test_phase7c_review_kit_isolation_and_blank_ratings():
    kit_dir = ROOT_DIR / "runs/phase7c/review_kit"
    key_file = ROOT_DIR / "runs/phase7c/private_answer_key/human_study_answer_key.json"
    html = (kit_dir / "review_interface.html").read_text(encoding="utf-8")
    cases = json.loads((kit_dir / "review_cases.json").read_text(encoding="utf-8"))
    keys = json.loads(key_file.read_text(encoding="utf-8"))

    assert len(cases) == 24
    assert len(keys) == 24
    # Private answer key must NOT appear in client-side HTML
    assert "human_study_answer_key" not in html
    assert "X0_NUMERICAL_REPORT" not in html
    assert "X1_DETERMINISTIC_BASELINE" not in html
    assert "X2_HYBRID_GROUNDED" not in html

    # Blank rating sheet returns PENDING_HUMAN_RATINGS
    res = analyze_human_ratings(ROOT_DIR / "docs/phase7c/blank_rating_sheet.csv", key_file)
    assert res["status"] == "PENDING_HUMAN_RATINGS"
    assert res["submitted_rows"] == 0


def test_phase7c_archive_hashes_and_semantics():
    lock = json.loads((ROOT_DIR / "docs/phase7c/phase7c_protocol_lock.json").read_text(encoding="utf-8"))
    for rel, expected in lock["input_hashes"].items():
        actual = hashlib.sha256((ROOT_DIR / rel).read_bytes()).hexdigest()
        assert actual == expected, f"Archive hash changed for {rel}"

    # Verify >= vs > and connected component vs whole image
    m = np.zeros((8, 8), dtype=np.float32)
    m[1, 1] = 10.0
    m[1, 2] = 8.5  # exact cutoff
    m[6, 6] = 9.0  # disconnected
    reg = _strongest_region(m)
    assert reg["bbox_xyxy"] == [1, 1, 2, 1]
    assert reg["area_frac_above_85pct"] == round(3 / 64, 5)

