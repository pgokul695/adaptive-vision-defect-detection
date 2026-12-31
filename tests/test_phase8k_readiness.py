from pathlib import Path
import yaml


ROOT = Path(__file__).resolve().parents[1]


def test_phase8k_readiness_deliverables_and_draft():
    docs = ROOT / "docs/phase8k"
    required = [
        "phase8j_closure_and_chronology.md",
        "dataset_exposure_and_eligibility.md",
        "visa_split_and_source_plan.md",
        "frozen_model_and_control_inventory.md",
        "statistical_analysis_plan.md",
        "compute_and_storage_estimate.md",
        "phase8k_visa_protocol_draft.yaml",
        "reproduction_and_approval_checklist.md",
    ]
    for name in required:
        assert (docs / name).is_file(), f"Missing Phase 8K deliverable: {name}"

    draft = yaml.safe_load((docs / "phase8k_visa_protocol_draft.yaml").read_text())
    assert draft["status"] == "DRAFT_PENDING_LOCAL_MANIFEST"
    assert draft["dataset"]["manifest_sha256"] == "PENDING_LOCAL_MANIFEST"
    assert len(draft["dataset"]["categories"]) == 12

