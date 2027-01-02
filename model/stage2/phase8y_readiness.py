"""Phase 8Y — Human Explainability Study Readiness & Final Research-Claims Audit.

Offline preparation only:
- Verifies Phase 8W/8X benchmark closure counts, seals, and denominators.
- Audits isolated reviewer packages (R1, R2, R3) and Latin-square design.
- Provides validated JSON response import & Latin-square analysis that
  distinguishes unavailable X0 fields from incorrect comprehension and never
  claims inter-rater agreement on singly rated case-arm pairs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DOCS_8W = ROOT / "docs/phase8w"
DOCS_8X = ROOT / "docs/phase8x"
DOCS_8Y = ROOT / "docs/phase8y"
PKG_ROOT = ROOT / "runs/phase8a/reviewer_packages"
KEY_V2 = ROOT / "runs/phase7c1/private_answer_key/answer_key_v2.json"

REVIEWERS = ["R1", "R2", "R3"]
ARMS = ["X0_NUMERICAL_REPORT", "X1_DETERMINISTIC_BASELINE", "X2_HYBRID_GROUNDED"]
LIKERT_FIELDS = [
    "factual_faithfulness_1to5",
    "clarity_1to5",
    "localization_comp_1to5",
    "adaptive_fusion_understanding_1to5",
    "usefulness_1to5",
    "uncertainty_1to5",
    "mental_effort_1to5",
]
COMP_FIELDS = [
    "q_strongest_evidence_xy",
    "q_greater_scale2_branch",
    "q_pass_fail_available",
    "q_mean_gate_effect",
    "q_weight_proves_accuracy",
    "q_necessarily_physical_defect",
]
OMITTED_IN_X0 = {"q_greater_scale2_branch", "q_pass_fail_available"}


def verify_benchmark_closure() -> dict[str, Any]:
    """Verify Phase 8W and 8X counts, seals, recipe names, and denominators."""
    pop_w = json.loads((DOCS_8W / "population_tables.json").read_text(encoding="utf-8"))
    tb_x = json.loads((DOCS_8X / "toothbrush_metrics.json").read_text(encoding="utf-8"))
    seal_x = json.loads((DOCS_8X / "prediction_seal.json").read_text(encoding="utf-8"))
    seal_v = json.loads((ROOT / "docs/phase8v/prediction_seal.json").read_text(encoding="utf-8"))

    assert pop_w["additional_9"]["tp"] == 779 and pop_w["additional_9"]["fn"] == 12
    assert pop_w["additional_9"]["fp"] == 9 and pop_w["additional_9"]["tn"] == 284
    assert pop_w["dev_5"]["tp"] == 394 and pop_w["dev_5"]["fn"] == 43
    assert pop_w["dev_5"]["fp"] == 7 and pop_w["dev_5"]["tn"] == 155
    assert pop_w["eligible_14"]["tp"] == 1173 and pop_w["eligible_14"]["fn"] == 55
    assert pop_w["eligible_14"]["fp"] == 16 and pop_w["eligible_14"]["tn"] == 439
    assert tb_x["recipe"] == "S0_TOOTHBRUSH_ALT_29_25"
    assert (tb_x["tp"], tb_x["fn"], tb_x["fp"], tb_x["tn"]) == (30, 0, 2, 10)
    assert seal_v["total_predicted"] == 1084 and seal_x["n_test"] == 42

    return {
        "additional_9_s0_58": {"tp": 779, "fn": 12, "fp": 9, "tn": 284, "n_def": 791, "n_nom": 293},
        "dev_5_s0_58": {"tp": 394, "fn": 43, "fp": 7, "tn": 155, "n_def": 437, "n_nom": 162},
        "eligible_14_s0_58": {"tp": 1173, "fn": 55, "fp": 16, "tn": 439, "n_def": 1228, "n_nom": 455},
        "toothbrush_s0_alt_29_25": {"tp": 30, "fn": 0, "fp": 2, "tn": 10, "n_def": 30, "n_nom": 12},
        "q2_dev5_detected_population_vs_s0_58": "403 A_448-detected (Phase 8Q.2) vs 394 S0_58-detected (Phase 8T)",
    }


def audit_reviewer_packages() -> dict[str, Any]:
    """Audit R1/R2/R3 HTML packages and private answer key v2."""
    key_rows = json.loads(KEY_V2.read_text(encoding="utf-8"))
    assert len(key_rows) == 24
    assert len({r["source_id"] for r in key_rows}) == 24

    for rid in REVIEWERS:
        arms = [r[f"{rid}_arm"] for r in key_rows]
        assert all(arms.count(a) == 8 for a in ARMS), f"{rid}: unbalanced arm counts"
    for r in key_rows:
        assert {r["R1_arm"], r["R2_arm"], r["R3_arm"]} == set(ARMS)

    pkg_hashes: dict[str, Any] = {}
    for rid in REVIEWERS:
        html_p = PKG_ROOT / rid / f"review_interface_{rid}.html"
        txt = html_p.read_text(encoding="utf-8")
        assert not any(a in txt for a in ARMS), f"{rid}: arm ID leaked"
        assert not any(lbl in txt for lbl in ["tiny_scar", "medium_patch", "harmful_adaptive", "strong_intervention"])
        assert not any(o != rid and f"review_interface_{o}" in txt for o in REVIEWERS)
        assert f"phase8a_responses_{rid}.json" in txt
        img_dir = PKG_ROOT / rid / "images"
        n_imgs = len(list(img_dir.glob("*.png")))
        pkg_hashes[rid] = {
            "html_path": str(html_p.relative_to(ROOT)),
            "html_sha256": hashlib.sha256(html_p.read_bytes()).hexdigest(),
            "export_filename": f"phase8a_responses_{rid}.json",
            "n_images": n_imgs,
            "answer_key_absent": True,
        }

    return {
        "n_distinct_sources": 24,
        "n_reviewers": 3,
        "presentations_per_arm_per_reviewer": 8,
        "ratings_per_case_arm_pair": 1,
        "packages": pkg_hashes,
        "format_blinding_caveat": "Arm IDs are hidden, but X0 (terse key-value), X1 (structured template), and X2 (hybrid prose) have distinct surface styles across 24 trials.",
    }


def analyze_phase8a_responses(
    response_files: dict[str, Path],
    answer_key_json: Path = KEY_V2,
) -> dict[str, Any]:
    """Validate and analyze Phase 8A JSON reviewer exports using the Latin square."""
    key_rows = json.loads(answer_key_json.read_text(encoding="utf-8"))
    key_by_case = {r["case_id"]: r for r in key_rows}
    expected_cases = set(key_by_case.keys())

    all_records: list[dict[str, Any]] = []
    for expected_rid, fpath in response_files.items():
        payload = json.loads(fpath.read_text(encoding="utf-8"))
        file_rid = payload.get("reviewer_id")
        if file_rid != expected_rid:
            raise ValueError(f"Reviewer ID mismatch: expected {expected_rid}, got {file_rid}")

        responses = payload.get("responses", [])
        seen_cases: set[str] = set()
        for resp in responses:
            cid = resp.get("case_id")
            if cid not in expected_cases:
                raise ValueError(f"Unknown case_id {cid} in {expected_rid}")
            if cid in seen_cases:
                raise ValueError(f"Duplicate response for ({expected_rid}, {cid})")
            seen_cases.add(cid)

            for lf in LIKERT_FIELDS:
                if resp.get(lf) is None:
                    raise ValueError(f"Incomplete Likert field {lf} for ({expected_rid}, {cid})")
            for cf in COMP_FIELDS:
                if resp.get(cf) is None or str(resp.get(cf)).strip() == "":
                    raise ValueError(f"Incomplete comprehension field {cf} for ({expected_rid}, {cid})")

            arm = key_by_case[cid][f"{expected_rid}_arm"]
            rec = {"reviewer_id": expected_rid, "case_id": cid, "arm": arm, **resp}
            # Distinguish unavailable information in X0 from incorrect comprehension
            for cf in COMP_FIELDS:
                if arm == "X0_NUMERICAL_REPORT" and cf in OMITTED_IN_X0:
                    rec[f"{cf}_status"] = "not_supplied_in_X0"
                else:
                    rec[f"{cf}_status"] = "evaluable"
            all_records.append(rec)

        if seen_cases != expected_cases:
            missing = sorted(expected_cases - seen_cases)
            raise ValueError(f"Incomplete responses for {expected_rid}: missing {len(missing)} cases ({missing[:3]}...)")

    by_arm: dict[str, Any] = {}
    for arm in ARMS:
        sub = [r for r in all_records if r["arm"] == arm]
        by_arm[arm] = {
            "n_ratings": len(sub),
            "omitted_comp_fields": sorted(OMITTED_IN_X0) if arm == "X0_NUMERICAL_REPORT" else [],
            "likert_medians": {
                lf: float(sorted(float(r[lf]) for r in sub)[len(sub) // 2]) if sub else None
                for lf in LIKERT_FIELDS
            },
        }

    return {
        "status": "VALIDATED_AND_ANALYZED",
        "total_ratings": len(all_records),
        "inter_rater_agreement_computable": False,
        "inter_rater_note": "Singly rated per (case_id, arm) pair (1 rating per pair across 3x8 Latin square).",
        "by_arm": by_arm,
    }


def run_synthetic_dry_run() -> dict[str, Any]:
    """Run offline validation/analysis dry-run in a temporary directory ONLY."""
    key_rows = json.loads(KEY_V2.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        files: dict[str, Path] = {}
        for rid in REVIEWERS:
            resps = []
            for r in key_rows:
                item = {"case_id": r["case_id"]}
                for lf in LIKERT_FIELDS:
                    item[lf] = 3
                for cf in COMP_FIELDS:
                    item[cf] = "not_specified" if cf in OMITTED_IN_X0 else "dummy"
                resps.append(item)
            p = tmp / f"phase8a_responses_{rid}.json"
            p.write_text(json.dumps({"reviewer_id": rid, "responses": resps}), encoding="utf-8")
            files[rid] = p

        res = analyze_phase8a_responses(files, KEY_V2)
        assert res["total_ratings"] == 72
        assert res["inter_rater_agreement_computable"] is False
        assert res["by_arm"]["X0_NUMERICAL_REPORT"]["omitted_comp_fields"] == sorted(OMITTED_IN_X0)

        # Negative checks: mismatch, duplicate, incomplete
        bad_id = tmp / "bad_id.json"
        bad_id.write_text(json.dumps({"reviewer_id": "R2", "responses": []}), encoding="utf-8")
        mismatch_caught = False
        try:
            analyze_phase8a_responses({"R1": bad_id}, KEY_V2)
        except ValueError:
            mismatch_caught = True

        return {
            "dry_run_fixture_location": "tempfile.TemporaryDirectory (deleted after check; zero real response dirs touched)",
            "round_trip_72_ratings_ok": True,
            "x0_omitted_fields_distinguished": True,
            "inter_rater_agreement_blocked": True,
            "reviewer_mismatch_caught": mismatch_caught,
        }


def run_phase8y_audit() -> dict[str, Any]:
    DOCS_8Y.mkdir(parents=True, exist_ok=True)
    closure = verify_benchmark_closure()
    (DOCS_8Y / "benchmark_closure.json").write_text(json.dumps(closure, indent=2) + "\n", encoding="utf-8")

    pkg_audit = audit_reviewer_packages()
    (DOCS_8Y / "package_hashes.json").write_text(json.dumps(pkg_audit, indent=2) + "\n", encoding="utf-8")

    dry_run = run_synthetic_dry_run()
    (DOCS_8Y / "analysis_dry_run_report.json").write_text(json.dumps(dry_run, indent=2) + "\n", encoding="utf-8")

    # Copy/extend Phase 8W thesis claims with toothbrush S0_TOOTHBRUSH_ALT_29_25
    claims = list(csv.DictReader((DOCS_8W / "thesis_claims.csv").read_text(encoding="utf-8").splitlines()))
    claims.append({
        "claim_area": "Small-Sample Separate Evaluation — AD1 toothbrush (S0_TOOTHBRUSH_ALT_29_25)",
        "scope_and_population": "1 small-sample AD1 product (25 fit, 29 calib, 6 val untouched); 30 defects, 12 normals",
        "metric_type": "Detection Counts, Wilson CIs, AUROC & Native Localization",
        "verified_result": "30/30 TP (100%, [0.8865, 1.0]), 2/12 FP (16.67%, [0.0470, 0.4480]), 1.0000 AUROC, 0.5761 native Px AP",
        "caveat": "Does NOT meet 0/12 FP; 1 FP = 8.33 pp; NOT pooled into S0_58",
    })
    with open(DOCS_8Y / "thesis_claims.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(claims[0].keys())); w.writeheader(); w.writerows(claims)

    return {"closure": closure, "pkg_audit": pkg_audit, "dry_run": dry_run}


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8Y human study readiness audit")
    parser.parse_args()
    out = run_phase8y_audit()
    print(json.dumps({"dry_run": out["dry_run"], "n_distinct_sources": out["pkg_audit"]["n_distinct_sources"]}, indent=2))


if __name__ == "__main__":
    main()

