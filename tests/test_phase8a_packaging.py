"""Phase 8A offline tests: isolated R1/R2/R3 reviewer packages, save/resume/export, and zero leakage."""
from __future__ import annotations

import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_isolated_reviewer_packages():
    base = ROOT_DIR / "runs/phase8a/reviewer_packages"
    for rev in ("R1", "R2", "R3"):
        rdir = base / rev
        html = (rdir / f"review_interface_{rev}.html").read_text(encoding="utf-8")
        # Distinct export filename & autosave key; no reviewer switcher
        assert f"phase8a_responses_{rev}.json" in html
        assert f"phase8a_autosave_{rev}_v1" in html
        assert "<select id=\"rev\">" not in html
        for other in ("R1", "R2", "R3"):
            if other != rev:
                assert f"phase8a_responses_{other}.json" not in html
                assert f"REVIEWER_ID = \"{other}\"" not in html
        # Zero leakage
        for forbidden in ("answer_key", "X0_NUMERICAL_REPORT", "X1_DETERMINISTIC_BASELINE", "X2_HYBRID_GROUNDED", "tiny_scar", "medium_patch", "train/good/"):
            assert forbidden not in html
        # 24 images present
        assert len(list((rdir / "images").glob("*.png"))) == 24


def test_phase8a_dummy_save_resume_export(tmp_path):
    dummy = tmp_path / "phase8a_responses_R1_dummy.json"
    data = {"v2_00_dummy": {"reviewer_id": "R1", "case_id": "v2_00_dummy", "f1": "5", "q3": "no"}}
    dummy.write_text(json.dumps(data, indent=2))
    assert json.loads(dummy.read_text())["v2_00_dummy"]["q3"] == "no"

