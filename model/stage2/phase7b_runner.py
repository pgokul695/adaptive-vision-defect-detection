"""Phase 7B: Leak-free input builder, blinded A/B kit, and bounded dry-run Gemini runner."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List

from model.stage2.phase7b_validator import (
    check_no_answer_leakage,
    render_deterministic_explanation,
    sanitize_evidence_record,
    validate_explanation_against_evidence,
)

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
PHASE7A_RECORDS = ROOT_DIR / "docs/phase7a/phase7a_evidence_records.json"
PHASE7B_DIR = ROOT_DIR / "docs/phase7b"

FROZEN_MODEL_ID = "gemini-3.5-flash-lite"
FROZEN_FALLBACK_MODELS = ["gemini-2.5-flash-lite", "gemini-2.5-flash"]
FROZEN_GENERATION_PARAMS = {
    "temperature": 0.0,
    "top_p": 1.0,
    "max_output_tokens": 512,
    "response_mime_type": "application/json",
}

GEMINI_PROMPT_TEXT = (
    "You are summarizing an industrial surface inspection produced by the adaptive CNN-Swin model (D_RELIABILITY_BALANCED).\n"
    "Use ONLY the provided JSON evidence fields. Cite the exact field name in brackets [field_name] after each factual claim.\n"
    "Do NOT confuse single-pass inference_evidence with additional_pass_interventions.\n"
    "Strict Rules:\n"
    "1. Do NOT invent defect types (e.g., crack, scratch, scar), severity levels, physical root causes, or repair/replace advice.\n"
    "2. Do NOT claim pass/fail status, 'no anomaly detected', or 'decision changed' (no frozen threshold is applied).\n"
    "3. Do NOT convert raw anomaly scores or gate weights into probabilities or confidence.\n"
    "4. Do NOT call any map Grad-CAM or Swin attention rollout.\n"
    "5. Do NOT confuse this CNN-Swin model with the separate P0 demo.\n"
    "6. State uncertainty explicitly when ground-truth masks and operating thresholds are absent.\n"
)

GEMINI_RESPONSE_SCHEMA = {
    "type": "object",
    "required": ["summary", "observed_evidence_claims", "intervention_claims", "unknowns"],
    "properties": {
        "summary": {"type": "string"},
        "observed_evidence_claims": {"type": "array", "items": {"type": "string"}},
        "intervention_claims": {"type": "array", "items": {"type": "string"}},
        "unknowns": {"type": "array", "items": {"type": "string"}},
    },
}


def _sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def build_offline_package() -> Dict[str, Any]:
    """Build sanitized inputs, protocol lock, dry-run preview, and blinded A/B review kit."""
    PHASE7B_DIR.mkdir(parents=True, exist_ok=True)
    raw_records: List[Dict[str, Any]] = json.loads(PHASE7A_RECORDS.read_text(encoding="utf-8"))

    rng = random.Random(7007)
    sanitized_inputs: List[Dict[str, Any]] = []
    private_key: List[Dict[str, Any]] = []
    det_outputs: Dict[str, str] = {}

    for r in raw_records:
        cid = f"case_{rng.getrandbits(32):08x}"
        san = sanitize_evidence_record(r, case_id=cid)
        leak_errs = check_no_answer_leakage(san)
        assert not leak_errs, f"Leakage detected in {cid}: {leak_errs}"
        det_text = render_deterministic_explanation(san)
        val_errs = validate_explanation_against_evidence(det_text, san)
        assert not val_errs, f"Deterministic baseline validation failed on {cid}: {val_errs}"

        sanitized_inputs.append(san)
        det_outputs[cid] = det_text
        private_key.append({
            "case_id": cid,
            "source_id": r["source_id"],
            "product": r["product"],
            "synthetic_kind": r["synthetic_kind"],
            "selection_role": r["selection_role"],
        })

    san_json = json.dumps(sanitized_inputs, indent=2)
    schema_json = json.dumps(GEMINI_RESPONSE_SCHEMA, indent=2)
    (PHASE7B_DIR / "sanitized_inputs.json").write_text(san_json, encoding="utf-8")
    (PHASE7B_DIR / "case_id_key_private.json").write_text(json.dumps(private_key, indent=2), encoding="utf-8")
    (PHASE7B_DIR / "gemini_prompt.txt").write_text(GEMINI_PROMPT_TEXT, encoding="utf-8")
    (PHASE7B_DIR / "gemini_response_schema.json").write_text(schema_json, encoding="utf-8")
    (PHASE7B_DIR / "deterministic_outputs.json").write_text(json.dumps(det_outputs, indent=2), encoding="utf-8")

    # Dry-run preview (sanitized first case payload)
    sample_payload = {
        "model": FROZEN_MODEL_ID,
        "config": {**FROZEN_GENERATION_PARAMS, "response_schema": GEMINI_RESPONSE_SCHEMA},
        "contents": [
            GEMINI_PROMPT_TEXT,
            json.dumps(sanitized_inputs[0], indent=2),
        ],
    }
    api_key_present = bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    dry_run_preview = {
        "mode": "DRY_RUN_DEFAULT",
        "external_calls_executed": 0,
        "total_planned_requests": len(sanitized_inputs),
        "request_type": "text_only_structured_json",
        "images_uploaded": 0,
        "model_id": FROZEN_MODEL_ID,
        "fallback_models_if_unavailable": FROZEN_FALLBACK_MODELS,
        "api_key_env_present": api_key_present,
        "billing_note": "Standard Gemini API per-token charges may apply depending on the user's API tier (free tier vs paid billing). Zero calls sent in dry-run.",
        "sanitized_outgoing_payload_sample": sample_payload,
    }
    (PHASE7B_DIR / "dry_run_preview.json").write_text(json.dumps(dry_run_preview, indent=2), encoding="utf-8")

    # Blinded A/B review kit (randomized A/B assignment, answer key stored separately, rating sheet blank)
    ab_rng = random.Random(202607)
    blinded_pairs: List[Dict[str, Any]] = []
    answer_key: List[Dict[str, Any]] = []
    for san in sanitized_inputs:
        cid = san["case_id"]
        det_on_left = ab_rng.choice([True, False])
        cand_a = det_outputs[cid] if det_on_left else "[PENDING_APPROVED_GEMINI_RUN]"
        cand_b = "[PENDING_APPROVED_GEMINI_RUN]" if det_on_left else det_outputs[cid]
        blinded_pairs.append({
            "case_id": cid,
            "evidence": san,
            "candidate_A_text": cand_a,
            "candidate_B_text": cand_b,
        })
        answer_key.append({
            "case_id": cid,
            "candidate_A_generator": "deterministic_baseline" if det_on_left else f"gemini:{FROZEN_MODEL_ID}",
            "candidate_B_generator": f"gemini:{FROZEN_MODEL_ID}" if det_on_left else "deterministic_baseline",
        })

    (PHASE7B_DIR / "blinded_ab_review_kit.json").write_text(json.dumps(blinded_pairs, indent=2), encoding="utf-8")
    (PHASE7B_DIR / "blinded_answer_key_private.json").write_text(json.dumps(answer_key, indent=2), encoding="utf-8")
    with (PHASE7B_DIR / "blinded_rating_sheet.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "case_id", "reviewer_id",
            "A_factual_1to5", "A_clarity_1to5", "A_uncertainty_1to5", "A_usefulness_1to5", "A_unsupported_claims_count",
            "B_factual_1to5", "B_clarity_1to5", "B_uncertainty_1to5", "B_usefulness_1to5", "B_unsupported_claims_count",
            "preferred_candidate_A_or_B_or_Tie", "notes",
        ])
        for san in sanitized_inputs:
            w.writerow([san["case_id"], "", "", "", "", "", "", "", "", "", "", "", "", ""])

    # Protocol lock
    lock_obj = {
        "phase": "phase7b",
        "model_id": FROZEN_MODEL_ID,
        "generation_params": FROZEN_GENERATION_PARAMS,
        "num_cases": len(sanitized_inputs),
        "case_ids": [s["case_id"] for s in sanitized_inputs],
        "sanitized_inputs_sha256": _sha256_text(san_json),
        "prompt_sha256": _sha256_text(GEMINI_PROMPT_TEXT),
        "response_schema_sha256": _sha256_text(schema_json),
        "blinded_kit_sha256": _sha256_text((PHASE7B_DIR / "blinded_ab_review_kit.json").read_text(encoding="utf-8")),
    }
    (PHASE7B_DIR / "phase7b_protocol_lock.json").write_text(json.dumps(lock_obj, indent=2), encoding="utf-8")
    return dry_run_preview


def execute_bounded_gemini_run() -> None:
    """Execute exactly 8 text-only requests (1 per case). Requires explicit --execute and GEMINI_API_KEY."""
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY / GOOGLE_API_KEY not set in environment; refusing to run.")

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    sanitized_inputs: List[Dict[str, Any]] = json.loads((PHASE7B_DIR / "sanitized_inputs.json").read_text(encoding="utf-8"))
    det_outputs: Dict[str, str] = json.loads((PHASE7B_DIR / "deterministic_outputs.json").read_text(encoding="utf-8"))
    answer_key: List[Dict[str, Any]] = json.loads((PHASE7B_DIR / "blinded_answer_key_private.json").read_text(encoding="utf-8"))
    key_by_cid = {x["case_id"]: x for x in answer_key}

    run_logs: List[Dict[str, Any]] = []
    blinded_pairs: List[Dict[str, Any]] = []

    for san in sanitized_inputs:
        cid = san["case_id"]
        t0 = time.perf_counter()
        raw_text = ""
        parsed: Dict[str, Any] | None = None
        val_errors: List[str] = []
        status = "ok"
        usage = {}
        try:
            resp = client.models.generate_content(
                model=FROZEN_MODEL_ID,
                contents=[GEMINI_PROMPT_TEXT, json.dumps(san, indent=2)],
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    top_p=1.0,
                    max_output_tokens=512,
                    response_mime_type="application/json",
                    response_schema=GEMINI_RESPONSE_SCHEMA,
                ),
            )
            raw_text = resp.text or ""
            if getattr(resp, "usage_metadata", None) is not None:
                um = resp.usage_metadata
                usage = {
                    "prompt_token_count": getattr(um, "prompt_token_count", None),
                    "candidates_token_count": getattr(um, "candidates_token_count", None),
                    "total_token_count": getattr(um, "total_token_count", None),
                }
            parsed = json.loads(raw_text)
            summary_text = str(parsed.get("summary", ""))
            val_errors = validate_explanation_against_evidence(summary_text, san)
            if val_errors:
                status = "validation_failed_fallback_used"
        except Exception as exc:
            status = f"api_or_parse_error: {type(exc).__name__}"
            val_errors = [status]

        latency_s = round(time.perf_counter() - t0, 4)
        final_text = str(parsed["summary"]) if (status == "ok" and parsed and "summary" in parsed) else det_outputs[cid]
        run_logs.append({
            "case_id": cid,
            "model_id": FROZEN_MODEL_ID,
            "status": status,
            "latency_s": latency_s,
            "usage_metadata": usage,
            "raw_response": raw_text,
            "validation_errors": val_errors,
            "fallback_retained": status != "ok",
        })
        ak = key_by_cid[cid]
        det_on_left = ak["candidate_A_generator"] == "deterministic_baseline"
        blinded_pairs.append({
            "case_id": cid,
            "evidence": san,
            "candidate_A_text": det_outputs[cid] if det_on_left else final_text,
            "candidate_B_text": final_text if det_on_left else det_outputs[cid],
        })

    (PHASE7B_DIR / "gemini_run_log.json").write_text(json.dumps(run_logs, indent=2), encoding="utf-8")
    (PHASE7B_DIR / "blinded_ab_review_kit.json").write_text(json.dumps(blinded_pairs, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 7B offline package builder & bounded Gemini runner")
    parser.add_argument("--execute", action="store_true", help="Transmit 8 text-only requests to Gemini API (requires approval & GEMINI_API_KEY).")
    args = parser.parse_args()

    preview = build_offline_package()
    if not args.execute:
        print(json.dumps({
            "status": "DRY_RUN_COMPLETE",
            "total_planned_requests": preview["total_planned_requests"],
            "model_id": preview["model_id"],
            "api_key_env_present": preview["api_key_env_present"],
            "external_calls_executed": 0,
        }, indent=2))
        return
    execute_bounded_gemini_run()


if __name__ == "__main__":
    main()

