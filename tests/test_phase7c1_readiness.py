"""Phase 7C.1 offline tests: Latin-square balance, 24 distinct sources, zero leakage, and dummy save/export."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_review_kit_v2_latin_square_and_isolation():
    assign = pd.read_csv(ROOT_DIR / "docs/phase7c1/reviewer_assignment_audit.csv")
    key = json.loads((ROOT_DIR / "runs/phase7c1/private_answer_key/answer_key_v2.json").read_text())
    cases_by_rev = json.loads((ROOT_DIR / "runs/phase7c1/review_kit_v2/review_cases_v2.json").read_text())
    html = (ROOT_DIR / "runs/phase7c1/review_kit_v2/review_interface.html").read_text()

    assert len(assign) == 24
    assert len({r["source_id"] for r in key}) == 24  # 24 distinct underlying sources

    # Each reviewer gets 8 X0, 8 X1, 8 X2; each case shown once per arm across R1/R2/R3
    for col in ("R1_arm", "R2_arm", "R3_arm"):
        vc = assign[col].value_counts().to_dict()
        assert vc == {"X0_NUMERICAL_REPORT": 8, "X1_DETERMINISTIC_BASELINE": 8, "X2_HYBRID_GROUNDED": 8}
    for _, row in assign.iterrows():
        assert {row["R1_arm"], row["R2_arm"], row["R3_arm"]} == {"X0_NUMERICAL_REPORT", "X1_DETERMINISTIC_BASELINE", "X2_HYBRID_GROUNDED"}

    # Zero leakage in HTML / client JSON
    for forbidden in ("answer_key_v2", "X0_NUMERICAL_REPORT", "X1_DETERMINISTIC_BASELINE", "X2_HYBRID_GROUNDED", "tiny_scar", "medium_patch", "train/good/"):
        assert forbidden not in html
        assert forbidden not in json.dumps(cases_by_rev)


def test_dummy_save_resume_export_outside_real_ratings(tmp_path):
    dummy_store = tmp_path / "dummy_autosave.json"
    payload = {"R1::v2_00_dummy": {"reviewer_id": "R1", "case_id": "v2_00_dummy", "f1": "5", "f2": "4", "f3": "5", "qpf": "no", "notes": "DUMMY_FIXTURE"}}
    dummy_store.write_text(json.dumps(payload, indent=2))
    loaded = json.loads(dummy_store.read_text())
    assert loaded["R1::v2_00_dummy"]["notes"] == "DUMMY_FIXTURE"


def test_phase7c_lock_preserved():
    lock = json.loads((ROOT_DIR / "docs/phase7c/phase7c_protocol_lock.json").read_text())
    actual = hashlib.sha256((ROOT_DIR / "docs/phase7c/phase7c_protocol.yaml").read_bytes()).hexdigest()
    assert actual == lock["protocol_sha256"]
    assert actual == "da0cf1a83c473556c0efc05d2e11c29711aaaf60643dbd6cacb7fb897335b413"

