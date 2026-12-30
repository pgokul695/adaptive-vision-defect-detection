"""Phase 7B.1: Multi-model offline package builder, protocol lock, and gated execution runner."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List

import yaml

from model.stage2.phase7b1_evaluate import evaluate_phase7b1
from model.stage2.phase7b1_providers import (
    DeterministicExplanationProvider,
    ExplanationAuditLogger,
    ExplanationModelRegistry,
    GeminiExplanationProvider,
    QuotaAwareModelRouter,
)
from model.stage2.phase7b1_validator import (
    EvidenceGroundingValidator,
    check_no_answer_leakage,
    sanitize_evidence_record,
    structured_to_blinded_text,
)

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
PHASE7A_RECORDS = ROOT_DIR / "docs/phase7a/phase7a_evidence_records.json"
DOCS_DIR = ROOT_DIR / "docs/phase7b1"
RUNS_DIR = ROOT_DIR / "runs/phase7b1"

PROMPT_TEXT = (
    "You are summarizing an industrial surface inspection from the adaptive CNN-Swin model (D_RELIABILITY_BALANCED).\n"
    "Use ONLY the provided sanitized JSON evidence. Cite exact evidence field names in brackets [field_name] for factual claims.\n"
    "Distinguish single-pass inference_evidence from additional_pass_interventions (which require extra passes).\n"
    "Address: inspection summary, spatial localization, CNN evidence, Transformer evidence, adaptive fusion behavior, "
    "intervention evidence, uncertainty/limitations, and suggested human inspection action.\n"
    "Keep the visible explanation concise (~80-150 words across fields).\n"
    "Strict Rules:\n"
    "1. Do NOT invent defect labels (crack, scratch, scar, etc.), severity, physical root causes, or repair/replace advice.\n"
    "2. Do NOT claim pass/fail, 'no anomaly detected', 'decision changed', or safe/certified for dispatch (no threshold applied).\n"
    "3. Do NOT treat raw distances or gate weights as confidence/probability, or claim higher gate weight proves correctness.\n"
    "4. Do NOT call any map Grad-CAM or Swin attention rollout, and do NOT claim attention proves causality.\n"
    "5. Do NOT confuse this CNN-Swin model with the separate P0 demo.\n"
    "6. Explicitly state when pass/fail status, defect type, and ground-truth accuracy are unavailable.\n"
)

RESPONSE_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": [
        "case_id",
        "inspection_summary",
        "localization_explanation",
        "cnn_evidence",
        "transformer_evidence",
        "adaptive_fusion_explanation",
        "intervention_explanation",
        "uncertainty_and_limitations",
        "suggested_inspection_action",
        "supporting_evidence_ids",
    ],
    "properties": {
        "case_id": {"type": "string"},
        "inspection_summary": {"type": "string"},
        "localization_explanation": {"type": "string"},
        "cnn_evidence": {"type": "string"},
        "transformer_evidence": {"type": "string"},
        "adaptive_fusion_explanation": {"type": "string"},
        "intervention_explanation": {"type": "string"},
        "uncertainty_and_limitations": {"type": "string"},
        "suggested_inspection_action": {"type": "string"},
        "supporting_evidence_ids": {"type": "array", "items": {"type": "string"}},
    },
}


def _sha256(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _detect_env_key_present() -> bool:
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        return True
    env_p = ROOT_DIR / ".env"
    if env_p.is_file():
        for line in env_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if s and not s.startswith("#") and (s.startswith("GEMINI_API_KEY=") or s.startswith("GOOGLE_API_KEY=")):
                val = s.split("=", 1)[1].strip().strip('"').strip("'")
                if val:
                    return True
    return False


def build_phase7b1_offline() -> Dict[str, Any]:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    (RUNS_DIR / "raw_responses").mkdir(parents=True, exist_ok=True)
    (RUNS_DIR / "validated_responses").mkdir(parents=True, exist_ok=True)

    raw_records: List[Dict[str, Any]] = json.loads(PHASE7A_RECORDS.read_text(encoding="utf-8"))
    rng = random.Random(7007)
    sanitized_inputs: List[Dict[str, Any]] = []
    private_key: List[Dict[str, Any]] = []

    for r in raw_records:
        cid = f"case_{rng.getrandbits(32):08x}"
        san = sanitize_evidence_record(r, case_id=cid)
        assert check_no_answer_leakage(san) == []
        sanitized_inputs.append(san)
        private_key.append({
            "case_id": cid,
            "source_id": r["source_id"],
            "product": r["product"],
            "synthetic_kind": r["synthetic_kind"],
            "selection_role": r["selection_role"],
        })

    san_json = json.dumps(sanitized_inputs, indent=2)
    schema_json = json.dumps(RESPONSE_SCHEMA, indent=2)
    (DOCS_DIR / "sanitized_inputs.json").write_text(san_json, encoding="utf-8")
    (DOCS_DIR / "generation_prompt.txt").write_text(PROMPT_TEXT, encoding="utf-8")
    (DOCS_DIR / "response_schema.json").write_text(schema_json, encoding="utf-8")
    (RUNS_DIR / "blinded_answer_key_private.json").write_text(json.dumps(private_key, indent=2), encoding="utf-8")

    # Model availability & capabilities
    registry = ExplanationModelRegistry()
    capabilities = {
        mid: {
            "model_id": spec.model_id,
            "provider": spec.provider,
            "status": spec.status,
            "free_tier_allowed": spec.free_tier_allowed,
            "thinking_level": spec.thinking_level,
            "max_output_tokens": spec.max_output_tokens,
            "omit_temperature": spec.omit_temperature,
            "supports_structured_json": spec.supports_structured_json,
        }
        for mid in registry.list_models()
        for spec in [registry.get(mid)]
    }
    (DOCS_DIR / "model_capabilities.json").write_text(json.dumps(capabilities, indent=2), encoding="utf-8")

    # Run offline deterministic baseline (T0_DETERMINISTIC)
    validator = EvidenceGroundingValidator()
    det_provider = DeterministicExplanationProvider()
    providers: Dict[str, Any] = {
        "deterministic_local": det_provider,
        "gemini-helium": GeminiExplanationProvider(registry.get("gemini-helium"), PROMPT_TEXT, RESPONSE_SCHEMA),
        "gemini-4-hydrogen": GeminiExplanationProvider(registry.get("gemini-4-hydrogen"), PROMPT_TEXT, RESPONSE_SCHEMA),
    }
    logger = ExplanationAuditLogger(RUNS_DIR / "execution_log.jsonl")
    router = QuotaAwareModelRouter(
        registry=registry,
        providers=providers,
        validator=validator,
        logger=logger,
        max_total_attempts=16,
        cache_dir=RUNS_DIR / "raw_responses",
    )
    det_results = router.run_benchmark_arm("deterministic_local", sanitized_inputs)
    assert all(r["valid"] for r in det_results), f"Deterministic baseline failed validation: {det_results}"

    # Write validated deterministic outputs
    val_det_dir = RUNS_DIR / "validated_responses/deterministic_local"
    val_det_dir.mkdir(parents=True, exist_ok=True)
    for r in det_results:
        (val_det_dir / f"{r['case_id']}.json").write_text(json.dumps(r["parsed"], indent=2), encoding="utf-8")

    # Dry-run preview (1 complete sanitized request per model)
    dry_run_preview = {
        "mode": "DRY_RUN_DEFAULT",
        "external_calls_executed": 0,
        "planned_benchmark_requests": {"gemini-helium": 8, "gemini-4-hydrogen": 8, "total": 16},
        "images_uploaded": 0,
        "sdk_retry_attempts_per_call": 1,
        "api_key_configured_in_env_or_dotenv": _detect_env_key_present(),
        "free_tier_project_verified_locally": False,
        "estimated_max_input_tokens_per_case": 900,
        "estimated_max_output_tokens_per_case": 1024,
        "estimated_max_total_tokens_16_calls": 16 * (900 + 1024),
        "sample_outgoing_requests": {
            "gemini-helium": providers["gemini-helium"].build_request_payload(sanitized_inputs[0]),
            "gemini-4-hydrogen": providers["gemini-4-hydrogen"].build_request_payload(sanitized_inputs[0]),
        },
    }
    (DOCS_DIR / "dry_run_preview.json").write_text(json.dumps(dry_run_preview, indent=2), encoding="utf-8")

    # Blinded 3-way review kit (A/B/C randomized per case; answer key kept strictly in runs/phase7b1/)
    ab_rng = random.Random(2026071)
    blinded_kit: List[Dict[str, Any]] = []
    blinded_key: List[Dict[str, Any]] = []
    det_by_cid = {r["case_id"]: structured_to_blinded_text(r["parsed"]) for r in det_results}

    for san in sanitized_inputs:
        cid = san["case_id"]
        cands = [
            ("deterministic_local", det_by_cid[cid]),
            ("gemini-helium", "[PENDING_APPROVED_EXTERNAL_EXECUTION]"),
            ("gemini-4-hydrogen", "[PENDING_APPROVED_EXTERNAL_EXECUTION]"),
        ]
        ab_rng.shuffle(cands)
        blinded_kit.append({
            "case_id": cid,
            "evidence": san,
            "candidate_A": cands[0][1],
            "candidate_B": cands[1][1],
            "candidate_C": cands[2][1],
        })
        blinded_key.append({
            "case_id": cid,
            "A": cands[0][0],
            "B": cands[1][0],
            "C": cands[2][0],
        })

    kit_json = json.dumps(blinded_kit, indent=2)
    (DOCS_DIR / "blinded_review_kit.json").write_text(kit_json, encoding="utf-8")
    (RUNS_DIR / "blinded_three_way_answer_key_private.json").write_text(json.dumps(blinded_key, indent=2), encoding="utf-8")

    with (DOCS_DIR / "blinded_rating_sheet.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        cols = ["case_id", "reviewer_id"]
        for cand in ("A", "B", "C"):
            cols.extend([
                f"{cand}_factual_1to5", f"{cand}_grounding_1to5", f"{cand}_spatial_1to5",
                f"{cand}_fusion_1to5", f"{cand}_clarity_1to5", f"{cand}_usefulness_1to5",
                f"{cand}_uncertainty_1to5", f"{cand}_unsupported_claims_count",
                f"{cand}_critical_contradiction_yes_no",
            ])
        cols.extend(["preferred_A_B_C_tie", "reviewer_comments"])
        w.writerow(cols)
        for san in sanitized_inputs:
            w.writerow([san["case_id"]] + [""] * (len(cols) - 1))

    # Protocol & lock
    protocol = {
        "phase": "phase7b1",
        "mode_a_arms": {
            "T0_DETERMINISTIC": "deterministic_local",
            "T1_GEMINI_HELIUM": "gemini-helium",
            "T2_GEMINI_HYDROGEN": "gemini-4-hydrogen",
        },
        "mode_b_fallback_chain": ["gemini-helium", "gemini-4-hydrogen", "gemini-3.5-flash-lite", "deterministic_local"],
        "sdk": "google-genai==2.11.0",
        "thinking_level": "HIGH",
        "max_output_tokens": 1024,
        "omit_temperature": True,
        "max_attempts_total": 16,
        "sdk_retry_attempts": 1,
        "case_ids": [s["case_id"] for s in sanitized_inputs],
        "free_tier_only": True,
        "images_uploaded": False,
        "prompt_sha256": _sha256(PROMPT_TEXT),
        "response_schema_sha256": _sha256(schema_json),
        "sanitized_inputs_sha256": _sha256(san_json),
        "blinded_kit_sha256": _sha256(kit_json),
    }
    proto_yaml = yaml.safe_dump(protocol, sort_keys=False)
    (DOCS_DIR / "phase7b1_protocol.yaml").write_text(proto_yaml, encoding="utf-8")
    lock = {
        "protocol_sha256": _sha256(proto_yaml),
        **{k: protocol[k] for k in ("prompt_sha256", "response_schema_sha256", "sanitized_inputs_sha256", "blinded_kit_sha256")},
    }
    (DOCS_DIR / "phase7b1_protocol_lock.json").write_text(json.dumps(lock, indent=2), encoding="utf-8")

    # Usage summary & evaluation
    usage_summary = {
        "external_calls_executed": 0,
        "deterministic_cases_completed": len(det_results),
        "gemini_helium_status": "PENDING_APPROVAL",
        "gemini_4_hydrogen_status": "PENDING_APPROVAL",
    }
    (RUNS_DIR / "usage_summary.json").write_text(json.dumps(usage_summary, indent=2), encoding="utf-8")
    evaluate_phase7b1(DOCS_DIR, RUNS_DIR)
    return dry_run_preview


def execute_phase7b1(stage: str) -> Dict[str, Any]:
    """Execute staged Mode A benchmark (preflight=case[0], remaining=all 8) using frozen lock & inputs."""
    lock = json.loads((DOCS_DIR / "phase7b1_protocol_lock.json").read_text(encoding="utf-8"))
    assert _sha256((DOCS_DIR / "phase7b1_protocol.yaml").read_text(encoding="utf-8")) == lock["protocol_sha256"]
    san_text = (DOCS_DIR / "sanitized_inputs.json").read_text(encoding="utf-8")
    assert _sha256(san_text) == lock["sanitized_inputs_sha256"]
    sanitized_inputs: List[Dict[str, Any]] = json.loads(san_text)

    registry = ExplanationModelRegistry()
    validator = EvidenceGroundingValidator()
    providers = {
        "deterministic_local": DeterministicExplanationProvider(),
        "gemini-helium": GeminiExplanationProvider(registry.get("gemini-helium"), PROMPT_TEXT, RESPONSE_SCHEMA),
        "gemini-4-hydrogen": GeminiExplanationProvider(registry.get("gemini-4-hydrogen"), PROMPT_TEXT, RESPONSE_SCHEMA),
    }
    logger = ExplanationAuditLogger(RUNS_DIR / "execution_log.jsonl")

    # Count existing external attempts already on disk so total across sessions never exceeds 16
    prior_attempts = 0
    for mid in ("gemini-helium", "gemini-4-hydrogen"):
        d = RUNS_DIR / "raw_responses" / mid
        if d.is_dir():
            prior_attempts += len(list(d.glob("*.json")))

    router = QuotaAwareModelRouter(
        registry=registry,
        providers=providers,
        validator=validator,
        logger=logger,
        max_total_attempts=max(0, 16 - prior_attempts),
        cache_dir=RUNS_DIR / "raw_responses",
    )

    subset = sanitized_inputs[:1] if stage == "preflight" else sanitized_inputs
    out_summary: Dict[str, Any] = {}
    for mid in ("gemini-helium", "gemini-4-hydrogen"):
        res_list = router.run_benchmark_arm(mid, subset)
        val_dir = RUNS_DIR / "validated_responses" / mid
        val_dir.mkdir(parents=True, exist_ok=True)
        for r in res_list:
            if r.get("valid") and r.get("parsed"):
                (val_dir / f"{r['case_id']}.json").write_text(json.dumps(r["parsed"], indent=2), encoding="utf-8")
        out_summary[mid] = [
            {
                "case_id": r["case_id"],
                "status": r.get("status"),
                "finish_reason": r.get("finish_reason"),
                "valid": r.get("valid"),
                "validation_errors": r.get("validation_errors", []),
                "latency_s": r.get("latency_s"),
                "usage": r.get("usage", {}),
                "model_version": r.get("model_version"),
            }
            for r in res_list
        ]

    # Refresh blinded_review_kit.json preserving frozen randomization order in blinded_three_way_answer_key_private.json
    key_list: List[Dict[str, Any]] = json.loads((RUNS_DIR / "blinded_three_way_answer_key_private.json").read_text(encoding="utf-8"))
    key_by_cid = {k["case_id"]: k for k in key_list}
    san_by_cid = {s["case_id"]: s for s in sanitized_inputs}

    def _display_text(mid: str, cid: str) -> str:
        cf = RUNS_DIR / "raw_responses" / mid / f"{cid}.json"
        if not cf.is_file():
            return "[PENDING_EXTERNAL_EXECUTION]"
        rec = json.loads(cf.read_text(encoding="utf-8"))
        if rec.get("status") == "ok" and rec.get("parsed"):
            return structured_to_blinded_text(rec["parsed"])
        return f"[MODEL_RESPONSE_UNAVAILABLE: {rec.get('status', 'error')}]"

    blinded_kit = []
    for san in sanitized_inputs:
        cid = san["case_id"]
        ak = key_by_cid[cid]
        blinded_kit.append({
            "case_id": cid,
            "evidence": san_by_cid[cid],
            "candidate_A": _display_text(ak["A"], cid),
            "candidate_B": _display_text(ak["B"], cid),
            "candidate_C": _display_text(ak["C"], cid),
        })
    (DOCS_DIR / "blinded_review_kit.json").write_text(json.dumps(blinded_kit, indent=2), encoding="utf-8")

    # Update usage summary & evaluation
    total_attempts_on_disk = sum(
        len(list((RUNS_DIR / "raw_responses" / m).glob("*.json")))
        for m in ("gemini-helium", "gemini-4-hydrogen")
        if (RUNS_DIR / "raw_responses" / m).is_dir()
    )
    (RUNS_DIR / "usage_summary.json").write_text(json.dumps({
        "external_calls_executed": total_attempts_on_disk,
        "deterministic_cases_completed": len(sanitized_inputs),
        "stage_completed": stage,
    }, indent=2), encoding="utf-8")
    evaluate_phase7b1(DOCS_DIR, RUNS_DIR)
    return out_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 7B.1 dry-run & gated multi-model runner")
    parser.add_argument("--execute", action="store_true", help="Execute external Gemini requests (requires explicit approval & free-tier confirmation).")
    parser.add_argument("--confirm-free-tier", action="store_true", help="Explicitly confirm Google AI Studio project is on the Free Tier.")
    parser.add_argument("--stage", choices=["preflight", "remaining"], default="preflight", help="Staged execution: preflight (case 0) or remaining (all 8).")
    args = parser.parse_args()

    if not args.execute:
        preview = build_phase7b1_offline()
        print(json.dumps({
            "status": "DRY_RUN_STOPPED_AT_APPROVAL_GATE",
            "external_calls_executed": 0,
            "planned_requests": preview["planned_benchmark_requests"],
            "api_key_configured_in_env_or_dotenv": preview["api_key_configured_in_env_or_dotenv"],
        }, indent=2))
        return
    if not args.confirm_free_tier:
        raise RuntimeError("Refusing external execution without --confirm-free-tier.")
    summary = execute_phase7b1(args.stage)
    print(json.dumps({"status": f"EXECUTED_{args.stage.upper()}", "summary": summary}, indent=2))


if __name__ == "__main__":
    main()

