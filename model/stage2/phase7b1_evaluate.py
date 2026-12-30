"""Phase 7B.1: Automated evaluation and comparison report builder."""
from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DOCS_DIR = ROOT_DIR / "docs/phase7b1"
RUNS_DIR = ROOT_DIR / "runs/phase7b1"


def evaluate_phase7b1(docs_dir: Path = DOCS_DIR, runs_dir: Path = RUNS_DIR) -> Dict[str, Any]:
    sanitized: List[Dict[str, Any]] = json.loads((docs_dir / "sanitized_inputs.json").read_text(encoding="utf-8"))
    arms = [
        ("T0_DETERMINISTIC", "deterministic_local"),
        ("T1_GEMINI_HELIUM", "gemini-helium"),
        ("T2_GEMINI_HYDROGEN", "gemini-4-hydrogen"),
    ]

    comparison_rows: List[Dict[str, Any]] = []
    validation_summary: Dict[str, Any] = {}

    for arm_name, mid in arms:
        arm_dir = runs_dir / "raw_responses" / mid
        case_records: List[Dict[str, Any]] = []
        if arm_dir.is_dir():
            for s in sanitized:
                cf = arm_dir / f"{s['case_id']}.json"
                if cf.is_file():
                    case_records.append(json.loads(cf.read_text(encoding="utf-8")))

        if not case_records:
            row = {
                "arm": arm_name,
                "model_id": mid,
                "status": "PENDING_EXTERNAL_EXECUTION",
                "attempted_requests": 0,
                "successful_responses": 0,
                "schema_compliance_rate": None,
                "grounding_pass_rate": None,
                "unsupported_claims_total": None,
                "critical_contradictions": None,
                "mean_words": None,
                "mean_latency_s": None,
                "median_latency_s": None,
                "latency_range_s": None,
                "input_tokens": 0,
                "output_tokens": 0,
                "thinking_tokens": 0,
                "quota_failures": 0,
                "truncated_outputs": 0,
                "deterministic_fallback_count": 0,
            }
            comparison_rows.append(row)
            validation_summary[arm_name] = {"status": "PENDING_EXTERNAL_EXECUTION", "cases": []}
            continue

        attempted = len(case_records)
        ok_recs = [r for r in case_records if r.get("status") == "ok"]
        valid_recs = [r for r in case_records if r.get("valid") is True]
        latencies = [float(r.get("latency_s", 0.0)) for r in case_records]
        word_counts = []
        for r in ok_recs:
            p = r.get("parsed") or {}
            txt = " ".join(str(p.get(k) or "") for k in p if k not in ("case_id", "supporting_evidence_ids"))
            word_counts.append(len(txt.split()))

        in_tok = sum(int((r.get("usage") or {}).get("input_tokens") or 0) for r in case_records)
        out_tok = sum(int((r.get("usage") or {}).get("output_tokens") or 0) for r in case_records)
        thk_tok = sum(int((r.get("usage") or {}).get("thinking_tokens") or 0) for r in case_records)
        q_fail = sum(1 for r in case_records if "quota" in str(r.get("status", "")))

        row = {
            "arm": arm_name,
            "model_id": mid,
            "status": "COMPLETE" if attempted == len(sanitized) else "INCOMPLETE",
            "attempted_requests": attempted,
            "successful_responses": len(ok_recs),
            "schema_compliance_rate": round(len(ok_recs) / attempted, 4),
            "grounding_pass_rate": round(len(valid_recs) / attempted, 4),
            "unsupported_claims_total": sum(len(r.get("validation_errors", [])) for r in case_records),
            "critical_contradictions": sum(1 for r in case_records if not r.get("valid", False)),
            "mean_words": round(statistics.mean(word_counts), 1) if word_counts else 0.0,
            "mean_latency_s": round(statistics.mean(latencies), 4),
            "median_latency_s": round(statistics.median(latencies), 4),
            "latency_range_s": f"{min(latencies):.4f}-{max(latencies):.4f}",
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "thinking_tokens": thk_tok,
            "quota_failures": q_fail,
            "truncated_outputs": sum(1 for r in case_records if r.get("status") in ("malformed_json", "truncated_max_tokens")),
            "deterministic_fallback_count": 0 if mid == "deterministic_local" else (attempted - len(valid_recs)),
        }
        comparison_rows.append(row)
        validation_summary[arm_name] = {
            "status": row["status"],
            "cases": [
                {
                    "case_id": r["case_id"],
                    "status": r.get("status"),
                    "valid": r.get("valid"),
                    "validation_errors": r.get("validation_errors", []),
                    "manual_review_flags": r.get("manual_review_flags", []),
                }
                for r in case_records
            ],
        }

    with (docs_dir / "model_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(comparison_rows[0].keys()))
        w.writeheader()
        w.writerows(comparison_rows)

    (docs_dir / "grounding_validation_results.json").write_text(json.dumps(validation_summary, indent=2), encoding="utf-8")
    return {"comparison": comparison_rows, "validation": validation_summary}

