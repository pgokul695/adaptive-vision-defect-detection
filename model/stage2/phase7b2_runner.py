"""Phase 7B.2: Controlled low-reasoning (MINIMAL/2048) runner with persistent attempt ledger & strict preflight gate."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
import random
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from model.stage2.phase7b1_providers import (
    DeterministicExplanationProvider,
    ExplanationAuditLogger,
    ExplanationModelRegistry,
    GeminiExplanationProvider,
    ModelSpec,
    QuotaAwareModelRouter,
)
from model.stage2.phase7b1_runner import PROMPT_TEXT, RESPONSE_SCHEMA
from model.stage2.phase7b1_validator import (
    EvidenceGroundingValidator,
    check_no_answer_leakage,
    structured_to_blinded_text,
)

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
PHASE7B1_SANITIZED = ROOT_DIR / "docs/phase7b1/sanitized_inputs.json"
PHASE7B1_PRIVATE_KEY = ROOT_DIR / "runs/phase7b1/blinded_answer_key_private.json"
DOCS_DIR = ROOT_DIR / "docs/phase7b2"
RUNS_DIR = ROOT_DIR / "runs/phase7b2"

PREFLIGHT_CASE_ID = "case_9b7c55a9"
VALIDATOR_VERSION = "phase7b1_4layer_v1"


def _sha256(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def build_operational_cache_key(
    model_id: str,
    thinking_level: Optional[str],
    max_output_tokens: int,
    prompt_sha: str,
    evidence: Dict[str, Any],
    schema_sha: str,
    validator_version: str = VALIDATOR_VERSION,
) -> str:
    payload = json.dumps({
        "model_id": model_id,
        "thinking_level": thinking_level,
        "max_output_tokens": max_output_tokens,
        "prompt_sha": prompt_sha,
        "evidence_sha": _sha256(json.dumps(evidence, sort_keys=True)),
        "schema_sha": schema_sha,
        "validator_version": validator_version,
    }, sort_keys=True)
    return _sha256(payload)


class PersistentAttemptLedger:
    """File-locked persistent attempt ledger reserving attempts BEFORE dispatch."""

    def __init__(self, ledger_path: Path, max_total: int = 16, max_per_model: int = 8) -> None:
        self.ledger_path = ledger_path
        self.lock_path = ledger_path.with_suffix(".lock")
        self.max_total = max_total
        self.max_per_model = max_per_model
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.ledger_path.is_file():
            self._write_raw({"attempts": {}, "total_reserved": 0})

    def _read_raw(self) -> Dict[str, Any]:
        return json.loads(self.ledger_path.read_text(encoding="utf-8"))

    def _write_raw(self, data: Dict[str, Any]) -> None:
        tmp = self.ledger_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(self.ledger_path)

    def reserve(self, model_id: str, case_id: str) -> bool:
        """Atomically reserve an attempt slot before dispatch. Returns False if already attempted or budget full."""
        with self.lock_path.open("w", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                data = self._read_raw()
                key = f"{model_id}::{case_id}"
                if key in data["attempts"]:
                    return False
                model_count = sum(1 for k in data["attempts"] if k.startswith(f"{model_id}::"))
                if model_count >= self.max_per_model or data["total_reserved"] >= self.max_total:
                    return False
                data["attempts"][key] = {"model_id": model_id, "case_id": case_id, "state": "reserved_in_flight"}
                data["total_reserved"] = len(data["attempts"])
                self._write_raw(data)
                return True
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def mark_finished(self, model_id: str, case_id: str, status: str) -> None:
        with self.lock_path.open("w", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                data = self._read_raw()
                key = f"{model_id}::{case_id}"
                if key in data["attempts"]:
                    data["attempts"][key]["state"] = status
                self._write_raw(data)
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def summary(self) -> Dict[str, Any]:
        data = self._read_raw()
        return {"total_reserved": data["total_reserved"], "attempts": data["attempts"]}


def check_preflight_passed(runs_dir: Path, preflight_case_id: str = PREFLIGHT_CASE_ID) -> Dict[str, Any]:
    """Verify BOTH T1 and T2 passed preflight cleanly before allowing Stage 2."""
    reasons: List[str] = []
    for mid in ("gemini-3.5-flash-lite", "gemini-helium"):
        p = runs_dir / "raw_responses" / mid / f"{preflight_case_id}.json"
        if not p.is_file():
            reasons.append(f"{mid}: missing preflight record")
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        fr = str(r.get("finish_reason") or "")
        if r.get("status") != "ok":
            reasons.append(f"{mid}: status={r.get('status')}")
        elif "MAX_TOKENS" in fr.upper() or not fr:
            reasons.append(f"{mid}: invalid finish_reason={fr}")
        elif not r.get("valid"):
            reasons.append(f"{mid}: grounding validation failed ({r.get('validation_errors')})")
    return {"passed": len(reasons) == 0, "reasons": reasons}


def make_phase7b2_registry() -> ExplanationModelRegistry:
    reg = ExplanationModelRegistry()
    reg._specs["gemini-3.5-flash-lite"] = ModelSpec(
        model_id="gemini-3.5-flash-lite", provider="gemini", status="ga_verified",
        free_tier_allowed=True, paid_tier=False, thinking_level="MINIMAL", max_output_tokens=2048, omit_temperature=True,
    )
    reg._specs["gemini-helium"] = ModelSpec(
        model_id="gemini-helium", provider="gemini", status="documented_candidate",
        free_tier_allowed=True, paid_tier=False, thinking_level="MINIMAL", max_output_tokens=2048, omit_temperature=True,
    )
    reg._specs["gemini-3.6-flash"] = ModelSpec(
        model_id="gemini-3.6-flash", provider="gemini", status="operational_fallback_candidate",
        free_tier_allowed=True, paid_tier=False, thinking_level="MINIMAL", max_output_tokens=2048, omit_temperature=True,
    )
    return reg


def evaluate_phase7b2(docs_dir: Path = DOCS_DIR, runs_dir: Path = RUNS_DIR) -> Dict[str, Any]:
    sanitized: List[Dict[str, Any]] = json.loads((docs_dir / "sanitized_inputs.json").read_text(encoding="utf-8"))
    arms = [
        ("T0_DETERMINISTIC", "deterministic_local"),
        ("T1_GEMINI_FLASH_LITE", "gemini-3.5-flash-lite"),
        ("T2_GEMINI_HELIUM_MINIMAL", "gemini-helium"),
    ]
    rows: List[Dict[str, Any]] = []
    val_summary: Dict[str, Any] = {}
    for arm_name, mid in arms:
        arm_dir = runs_dir / "raw_responses" / mid
        recs: List[Dict[str, Any]] = []
        if arm_dir.is_dir():
            for s in sanitized:
                cf = arm_dir / f"{s['case_id']}.json"
                if cf.is_file():
                    recs.append(json.loads(cf.read_text(encoding="utf-8")))
        if not recs:
            rows.append({
                "arm": arm_name, "model_id": mid, "status": "PENDING_EXTERNAL_EXECUTION",
                "attempted_requests": 0, "completed_generations": 0, "service_failures": 0,
                "timeouts": 0, "truncated_responses": 0, "parseable_json": 0,
                "schema_valid": 0, "grounding_valid": 0, "unassessable": 0,
                "mean_words": None, "mean_latency_s": None, "median_latency_s": None,
                "input_tokens": 0, "thinking_tokens": 0, "output_tokens": 0, "total_tokens": 0,
                "missing_usage_count": 0, "fallback_required": 0,
            })
            val_summary[arm_name] = {"status": "PENDING_EXTERNAL_EXECUTION", "cases": []}
            continue

        attempted = len(recs)
        ok_recs = [r for r in recs if r.get("status") == "ok"]
        valid_recs = [r for r in recs if r.get("valid") is True]
        lats = [float(r.get("latency_s", 0.0)) for r in recs]
        words = [
            len(" ".join(str((r.get("parsed") or {}).get(k) or "") for k in (r.get("parsed") or {}) if k not in ("case_id", "supporting_evidence_ids")).split())
            for r in ok_recs
        ]
        rows.append({
            "arm": arm_name, "model_id": mid,
            "status": "COMPLETE" if attempted == len(sanitized) else "INCOMPLETE",
            "attempted_requests": attempted,
            "completed_generations": len(ok_recs),
            "service_failures": sum(1 for r in recs if r.get("status") in ("transient_5xx", "error:ServerError")),
            "timeouts": sum(1 for r in recs if "Timeout" in str(r.get("status", ""))),
            "truncated_responses": sum(1 for r in recs if r.get("status") in ("truncated_max_tokens", "malformed_json")),
            "parseable_json": len(ok_recs),
            "schema_valid": len(ok_recs),
            "grounding_valid": len(valid_recs),
            "unassessable": attempted - len(ok_recs),
            "mean_words": round(statistics.mean(words), 1) if words else None,
            "mean_latency_s": round(statistics.mean(lats), 4) if lats else None,
            "median_latency_s": round(statistics.median(lats), 4) if lats else None,
            "input_tokens": sum(int((r.get("usage") or {}).get("input_tokens") or 0) for r in recs),
            "thinking_tokens": sum(int((r.get("usage") or {}).get("thinking_tokens") or 0) for r in recs),
            "output_tokens": sum(int((r.get("usage") or {}).get("output_tokens") or 0) for r in recs),
            "total_tokens": sum(int((r.get("usage") or {}).get("total_tokens") or 0) for r in recs),
            "missing_usage_count": sum(1 for r in recs if not r.get("usage")),
            "fallback_required": 0 if mid == "deterministic_local" else (attempted - len(valid_recs)),
        })
        val_summary[arm_name] = {
            "status": rows[-1]["status"],
            "cases": [{"case_id": r["case_id"], "status": r.get("status"), "valid": r.get("valid"), "errors": r.get("validation_errors", [])} for r in recs],
        }

    with (docs_dir / "model_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (docs_dir / "grounding_validation_results.json").write_text(json.dumps(val_summary, indent=2), encoding="utf-8")
    return {"comparison": rows, "validation": val_summary}


def build_phase7b2_offline(docs_dir: Path = DOCS_DIR, runs_dir: Path = RUNS_DIR) -> Dict[str, Any]:
    docs_dir.mkdir(parents=True, exist_ok=True)
    (runs_dir / "raw_responses").mkdir(parents=True, exist_ok=True)
    (runs_dir / "validated_responses").mkdir(parents=True, exist_ok=True)

    san_text = PHASE7B1_SANITIZED.read_text(encoding="utf-8")
    sanitized_inputs: List[Dict[str, Any]] = json.loads(san_text)
    for s in sanitized_inputs:
        assert check_no_answer_leakage(s) == []

    schema_text = json.dumps(RESPONSE_SCHEMA, indent=2)
    (docs_dir / "sanitized_inputs.json").write_text(san_text, encoding="utf-8")
    (docs_dir / "generation_prompt.txt").write_text(PROMPT_TEXT, encoding="utf-8")
    (docs_dir / "response_schema.json").write_text(schema_text, encoding="utf-8")
    if PHASE7B1_PRIVATE_KEY.is_file():
        (runs_dir / "private_answer_key.json").write_text(PHASE7B1_PRIVATE_KEY.read_text(encoding="utf-8"), encoding="utf-8")

    reg = make_phase7b2_registry()
    caps = {
        mid: {
            "model_id": s.model_id, "provider": s.provider, "status": s.status,
            "free_tier_allowed": s.free_tier_allowed, "thinking_level": s.thinking_level,
            "max_output_tokens": s.max_output_tokens, "omit_temperature": s.omit_temperature,
            "timeout_s": 90.0, "sdk_retry_attempts": 1,
        }
        for mid in ("deterministic_local", "gemini-3.5-flash-lite", "gemini-helium", "gemini-3.6-flash")
        for s in [reg.get(mid)]
    }
    caps_text = json.dumps(caps, indent=2)
    (docs_dir / "model_capabilities.json").write_text(caps_text, encoding="utf-8")

    # Run deterministic baseline T0_DETERMINISTIC
    validator = EvidenceGroundingValidator()
    det_provider = DeterministicExplanationProvider()
    providers = {
        "deterministic_local": det_provider,
        "gemini-3.5-flash-lite": GeminiExplanationProvider(reg.get("gemini-3.5-flash-lite"), PROMPT_TEXT, RESPONSE_SCHEMA, timeout_s=90.0),
        "gemini-helium": GeminiExplanationProvider(reg.get("gemini-helium"), PROMPT_TEXT, RESPONSE_SCHEMA, timeout_s=90.0),
    }
    logger = ExplanationAuditLogger(runs_dir / "execution_log.jsonl")
    router = QuotaAwareModelRouter(reg, providers, validator, logger=logger, max_total_attempts=16, cache_dir=runs_dir / "raw_responses")
    det_results = router.run_benchmark_arm("deterministic_local", sanitized_inputs)
    assert all(r["valid"] for r in det_results)

    val_det = runs_dir / "validated_responses/deterministic_local"
    val_det.mkdir(parents=True, exist_ok=True)
    for r in det_results:
        (val_det / f"{r['case_id']}.json").write_text(json.dumps(r["parsed"], indent=2), encoding="utf-8")

    # Initialize persistent attempt ledger
    PersistentAttemptLedger(runs_dir / "attempt_ledger.json", max_total=16, max_per_model=8)

    # Immutable protocol & lock (only immutable inputs hashed!)
    protocol = {
        "phase": "phase7b2",
        "arms": {
            "T0_DETERMINISTIC": "deterministic_local",
            "T1_GEMINI_FLASH_LITE": "gemini-3.5-flash-lite",
            "T2_GEMINI_HELIUM_MINIMAL": "gemini-helium",
        },
        "operational_fallback_priority": ["gemini-3.5-flash-lite", "gemini-helium", "gemini-3.6-flash", "deterministic_local"],
        "sdk": "google-genai==2.11.0",
        "thinking_level": "MINIMAL",
        "include_thoughts": False,
        "max_output_tokens": 2048,
        "omit_temperature": True,
        "timeout_s": 90.0,
        "sdk_retry_attempts": 1,
        "concurrency": 1,
        "preflight_case_id": PREFLIGHT_CASE_ID,
        "preflight_rule": "Both T1 and T2 must pass all 10 checks on case_9b7c55a9 before Stage 2.",
        "budget": {"flash_lite_max": 8, "helium_max": 8, "total_max": 16},
        "case_ids": [s["case_id"] for s in sanitized_inputs],
        "case_hashes_sha256": {s["case_id"]: _sha256(json.dumps(s, sort_keys=True)) for s in sanitized_inputs},
        "validator_version": VALIDATOR_VERSION,
        "prompt_sha256": _sha256(PROMPT_TEXT),
        "response_schema_sha256": _sha256(schema_text),
        "sanitized_inputs_sha256": _sha256(san_text),
        "model_capabilities_sha256": _sha256(caps_text),
    }
    proto_yaml = yaml.safe_dump(protocol, sort_keys=False)
    (docs_dir / "phase7b2_protocol.yaml").write_text(proto_yaml, encoding="utf-8")
    lock = {
        "protocol_sha256": _sha256(proto_yaml),
        "prompt_sha256": protocol["prompt_sha256"],
        "response_schema_sha256": protocol["response_schema_sha256"],
        "sanitized_inputs_sha256": protocol["sanitized_inputs_sha256"],
        "model_capabilities_sha256": protocol["model_capabilities_sha256"],
    }
    (docs_dir / "phase7b2_protocol_lock.json").write_text(json.dumps(lock, indent=2), encoding="utf-8")

    # Dry-run preview
    preview = {
        "mode": "DRY_RUN_STOPPED_AT_APPROVAL_GATE",
        "external_calls_executed": 0,
        "planned_preflight_requests": {"gemini-3.5-flash-lite": [PREFLIGHT_CASE_ID], "gemini-helium": [PREFLIGHT_CASE_ID], "total": 2},
        "planned_total_requests_if_preflight_passes_and_approved": {"gemini-3.5-flash-lite": 8, "gemini-helium": 8, "total": 16},
        "estimated_max_input_tokens_per_case": 1480,
        "estimated_max_output_tokens_per_case": 2048,
        "estimated_max_total_tokens_16_calls": 16 * (1480 + 2048),
        "sample_outgoing_requests": {
            "gemini-3.5-flash-lite": providers["gemini-3.5-flash-lite"].build_request_payload(sanitized_inputs[0]),
            "gemini-helium": providers["gemini-helium"].build_request_payload(sanitized_inputs[0]),
        },
    }
    (docs_dir / "dry_run_preview.json").write_text(json.dumps(preview, indent=2), encoding="utf-8")

    # Blinded 3-way review kit (mutable; excluded from immutable lock)
    ab_rng = random.Random(2026072)
    det_by_cid = {r["case_id"]: structured_to_blinded_text(r["parsed"]) for r in det_results}
    kit: List[Dict[str, Any]] = []
    key_rows: List[Dict[str, Any]] = []
    for s in sanitized_inputs:
        cid = s["case_id"]
        cands = [
            ("deterministic_local", det_by_cid[cid]),
            ("gemini-3.5-flash-lite", "[PENDING_EXTERNAL_EXECUTION]"),
            ("gemini-helium", "[PENDING_EXTERNAL_EXECUTION]"),
        ]
        ab_rng.shuffle(cands)
        kit.append({"case_id": cid, "evidence": s, "candidate_A": cands[0][1], "candidate_B": cands[1][1], "candidate_C": cands[2][1]})
        key_rows.append({"case_id": cid, "A": cands[0][0], "B": cands[1][0], "C": cands[2][0]})

    (docs_dir / "blinded_review_kit.json").write_text(json.dumps(kit, indent=2), encoding="utf-8")
    (runs_dir / "blinded_three_way_answer_key_private.json").write_text(json.dumps(key_rows, indent=2), encoding="utf-8")
    with (docs_dir / "blinded_rating_sheet.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        cols = ["case_id", "reviewer_id"]
        for cand in ("A", "B", "C"):
            cols.extend([
                f"{cand}_factual_1to5", f"{cand}_faithfulness_1to5", f"{cand}_localization_1to5",
                f"{cand}_fusion_1to5", f"{cand}_clarity_1to5", f"{cand}_usefulness_1to5",
                f"{cand}_uncertainty_1to5", f"{cand}_unsupported_claims_count",
            ])
        cols.extend(["preferred_A_B_C_tie", "reviewer_comments"])
        w.writerow(cols)
        for s in sanitized_inputs:
            w.writerow([s["case_id"]] + [""] * (len(cols) - 1))

    (runs_dir / "usage_summary.json").write_text(json.dumps({
        "external_calls_executed": 0,
        "deterministic_cases_completed": len(det_results),
        "t1_flash_lite_status": "PENDING_EXTERNAL_EXECUTION",
        "t2_helium_minimal_status": "PENDING_EXTERNAL_EXECUTION",
    }, indent=2), encoding="utf-8")
    evaluate_phase7b2(docs_dir, runs_dir)
    return preview


def execute_phase7b2_stage(
    stage: str,
    providers_override: Optional[Dict[str, Any]] = None,
    docs_dir: Path = DOCS_DIR,
    runs_dir: Path = RUNS_DIR,
) -> Dict[str, Any]:
    """Execute preflight (2 calls) or remaining (14 calls, ONLY if preflight passed)."""
    lock = json.loads((docs_dir / "phase7b2_protocol_lock.json").read_text(encoding="utf-8"))
    assert _sha256((docs_dir / "phase7b2_protocol.yaml").read_text(encoding="utf-8")) == lock["protocol_sha256"]
    san_text = (docs_dir / "sanitized_inputs.json").read_text(encoding="utf-8")
    assert _sha256(san_text) == lock["sanitized_inputs_sha256"]
    sanitized_inputs: List[Dict[str, Any]] = json.loads(san_text)

    if stage == "remaining":
        pf = check_preflight_passed(runs_dir, PREFLIGHT_CASE_ID)
        if not pf["passed"]:
            raise RuntimeError(f"PREFLIGHT_STOP_RULE: Refusing Stage 2 because preflight failed: {pf['reasons']}")

    reg = make_phase7b2_registry()
    validator = EvidenceGroundingValidator()
    providers = providers_override or {
        "gemini-3.5-flash-lite": GeminiExplanationProvider(reg.get("gemini-3.5-flash-lite"), PROMPT_TEXT, RESPONSE_SCHEMA, timeout_s=90.0),
        "gemini-helium": GeminiExplanationProvider(reg.get("gemini-helium"), PROMPT_TEXT, RESPONSE_SCHEMA, timeout_s=90.0),
    }
    ledger = PersistentAttemptLedger(runs_dir / "attempt_ledger.json", max_total=16, max_per_model=8)
    logger = ExplanationAuditLogger(runs_dir / "execution_log.jsonl")
    subset = sanitized_inputs[:1] if stage == "preflight" else sanitized_inputs

    out: Dict[str, Any] = {}
    preflight_aborted = False
    for mid in ("gemini-3.5-flash-lite", "gemini-helium"):
        if preflight_aborted:
            break
        arm_dir = runs_dir / "raw_responses" / mid
        val_dir = runs_dir / "validated_responses" / mid
        arm_dir.mkdir(parents=True, exist_ok=True)
        val_dir.mkdir(parents=True, exist_ok=True)
        arm_res: List[Dict[str, Any]] = []
        for rec in subset:
            cid = rec["case_id"]
            cf = arm_dir / f"{cid}.json"
            if not ledger.reserve(mid, cid):
                if cf.is_file():
                    arm_res.append(json.loads(cf.read_text(encoding="utf-8")))
                else:
                    arm_res.append({"case_id": cid, "model_id": mid, "status": "skipped_reserved_or_budget_full", "valid": False})
                continue
            res = providers[mid].generate(rec)
            if res.get("status") == "ok":
                val = validator.validate(res["parsed"], rec)
                res["valid"] = val["valid"]
                res["validation_errors"] = val["errors"]
                res["manual_review_flags"] = val["manual_review_flags"]
            else:
                res["valid"] = False
                res["validation_errors"] = [res.get("status", "error")]
            res["case_id"] = cid
            tmp = cf.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(res, indent=2), encoding="utf-8")
            tmp.replace(cf)
            if res["valid"] and res.get("parsed"):
                vtmp = (val_dir / f"{cid}.json.tmp")
                vtmp.write_text(json.dumps(res["parsed"], indent=2), encoding="utf-8")
                vtmp.replace(val_dir / f"{cid}.json")
            ledger.mark_finished(mid, cid, res.get("status", "error"))
            logger.log({"phase": "7b2", "stage": stage, "model_id": mid, "case_id": cid, "status": res.get("status"), "valid": res["valid"]})
            arm_res.append(res)
            if stage == "preflight" and not res["valid"]:
                preflight_aborted = True
                break
        out[mid] = arm_res
    evaluate_phase7b2(docs_dir, runs_dir)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 7B.2 dry-run & gated low-reasoning runner")
    parser.add_argument("--execute", action="store_true", help="Execute external Gemini requests (requires explicit approval).")
    parser.add_argument("--confirm-free-tier", action="store_true")
    parser.add_argument("--stage", choices=["preflight", "remaining"], default="preflight")
    args = parser.parse_args()

    if not args.execute:
        preview = build_phase7b2_offline()
        print(json.dumps({
            "status": "DRY_RUN_STOPPED_AT_APPROVAL_GATE",
            "external_calls_executed": 0,
            "planned_preflight": preview["planned_preflight_requests"],
            "planned_total_if_approved": preview["planned_total_requests_if_preflight_passes_and_approved"],
        }, indent=2))
        return
    if not args.confirm_free_tier:
        raise RuntimeError("Refusing external execution without --confirm-free-tier.")
    res = execute_phase7b2_stage(args.stage)
    print(json.dumps({"status": f"EXECUTED_{args.stage.upper()}", "results": res}, indent=2))


if __name__ == "__main__":
    main()
