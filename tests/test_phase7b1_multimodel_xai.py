"""Phase 7B.1 tests: registry, providers, 4-layer validator, fallback router, redaction, and blinding."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from model.stage2.phase7b1_providers import (
    DeterministicExplanationProvider,
    ExplanationAuditLogger,
    ExplanationModelRegistry,
    GeminiExplanationProvider,
    ModelSpec,
    QuotaAwareModelRouter,
    redact_secrets,
)
from model.stage2.phase7b1_runner import PROMPT_TEXT, RESPONSE_SCHEMA, build_phase7b1_offline
from model.stage2.phase7b1_validator import (
    EvidenceGroundingValidator,
    check_no_answer_leakage,
    render_deterministic_structured,
)

ROOT_DIR = Path(__file__).resolve().parent.parent


class _MockProvider:
    def __init__(self, model_id: str, responses):
        self.model_id = model_id
        self._responses = list(responses)
        self.calls = 0

    def generate(self, evidence):
        self.calls += 1
        idx = min(self.calls - 1, len(self._responses) - 1)
        item = self._responses[idx]
        return item(evidence) if callable(item) else item


def _load_cases():
    return json.loads((ROOT_DIR / "docs/phase7b1/sanitized_inputs.json").read_text(encoding="utf-8"))


def test_offline_build_zero_network_and_allowlist():
    preview = build_phase7b1_offline()
    assert preview["external_calls_executed"] == 0
    assert preview["planned_benchmark_requests"]["total"] == 16
    assert preview["sdk_retry_attempts_per_call"] == 1

    cases = _load_cases()
    assert len(cases) == 8
    for c in cases:
        assert check_no_answer_leakage(c) == []

    # Verify blinded kit randomization & private key separation
    kit = json.loads((ROOT_DIR / "docs/phase7b1/blinded_review_kit.json").read_text(encoding="utf-8"))
    assert len(kit) == 8
    for item in kit:
        txt = json.dumps(item)
        assert "gemini-helium" not in txt.lower()
        assert "gemini-4-hydrogen" not in txt.lower()
        assert "deterministic_local" not in txt.lower()


def test_registry_and_paid_rejection():
    reg = ExplanationModelRegistry()
    assert reg.get("gemini-helium").thinking_level == "HIGH"
    assert reg.get("gemini-4-hydrogen").free_tier_allowed is True
    reg._specs["paid_model"] = ModelSpec("paid_model", "gemini", "paid", free_tier_allowed=False, paid_tier=True)
    with pytest.raises(PermissionError):
        reg.get("paid_model")


def test_four_layer_validator_positive_and_adversarial():
    cases = _load_cases()
    rec = cases[1]
    val = EvidenceGroundingValidator()
    good = render_deterministic_structured(rec)
    assert val.validate(good, rec)["valid"] is True

    # Malformed / missing field
    bad_struct = copy.deepcopy(good)
    del bad_struct["uncertainty_and_limitations"]
    assert val.validate(bad_struct, rec)["valid"] is False

    # Numeric / direction error
    bad_num = copy.deepcopy(good)
    bad_num["inspection_summary"] = "Raw anomaly score 999.99 [anomaly_score]."
    assert val.validate(bad_num, rec)["valid"] is False

    # Semantic causal / defect / dispatch error
    bad_sem = copy.deepcopy(good)
    bad_sem["uncertainty_and_limitations"] = "Part is safe for dispatch with 95.0% confidence; scratch caused by tool wear."
    assert val.validate(bad_sem, rec)["valid"] is False

    # Provenance error (nonexistent ID)
    bad_prov = copy.deepcopy(good)
    bad_prov["supporting_evidence_ids"] = ["fake_field_xyz"]
    assert val.validate(bad_prov, rec)["valid"] is False


def test_router_modes_fallback_resume_budget_and_redaction(tmp_path):
    cases = _load_cases()[:2]
    val = EvidenceGroundingValidator()
    reg = ExplanationModelRegistry()
    logger = ExplanationAuditLogger(tmp_path / "audit.jsonl")

    # API key redaction
    assert "AIzaSySecret1234567890" not in redact_secrets("Failed with key AIzaSySecret1234567890 and api_key=mysecret")

    # Mode A: no silent substitution + resume without duplicate calls
    p_hel = _MockProvider("gemini-helium", [
        lambda e: {"status": "ok", "model_id": "gemini-helium", "parsed": render_deterministic_structured(e), "latency_s": 0.1, "usage": {}},
        {"status": "quota_daily_exhausted", "error": "429 RPD", "latency_s": 0.1, "usage": {}},
    ])
    router = QuotaAwareModelRouter(
        reg,
        {"gemini-helium": p_hel, "deterministic_local": DeterministicExplanationProvider()},
        val, logger=logger, max_total_attempts=16, cache_dir=tmp_path / "cache",
    )
    res1 = router.run_benchmark_arm("gemini-helium", cases)
    assert res1[0]["valid"] is True
    assert res1[1]["status"] == "quota_daily_exhausted"
    # Resume should hit cache for case 0 & paused/cached for case 1 without extra call to case 0
    calls_before = p_hel.calls
    router.run_benchmark_arm("gemini-helium", cases)
    assert p_hel.calls == calls_before

    # Mode B: 429 RPM -> 503 -> malformed JSON -> deterministic fallback
    p_h1 = _MockProvider("gemini-helium", [{"status": "quota_rpm_tpm", "error": "429 RPM", "latency_s": 0.1}])
    p_h2 = _MockProvider("gemini-4-hydrogen", [{"status": "transient_5xx", "error": "503", "latency_s": 0.1}])
    p_f3 = _MockProvider("gemini-3.5-flash-lite", [{"status": "malformed_json", "error": "bad json", "latency_s": 0.1}])
    router_b = QuotaAwareModelRouter(
        reg,
        {
            "gemini-helium": p_h1,
            "gemini-4-hydrogen": p_h2,
            "gemini-3.5-flash-lite": p_f3,
            "deterministic_local": DeterministicExplanationProvider(),
        },
        val, max_total_attempts=10,
    )
    fb = router_b.run_operational_fallback(cases[0], ["gemini-helium", "gemini-4-hydrogen", "gemini-3.5-flash-lite", "deterministic_local"])
    assert fb["selected_model"] == "deterministic_local"
    assert fb["fallback_used"] is True

    # 401/403 stops external calls immediately
    p_auth = _MockProvider("gemini-helium", [{"status": "auth_error", "error": "401", "latency_s": 0.1}])
    p_next = _MockProvider("gemini-4-hydrogen", [{"status": "ok", "parsed": render_deterministic_structured(cases[0]), "latency_s": 0.1}])
    router_auth = QuotaAwareModelRouter(
        reg, {"gemini-helium": p_auth, "gemini-4-hydrogen": p_next, "deterministic_local": DeterministicExplanationProvider()}, val
    )
    fb_auth = router_auth.run_operational_fallback(cases[0], ["gemini-helium", "gemini-4-hydrogen", "deterministic_local"])
    assert fb_auth["selected_model"] == "deterministic_local"
    assert p_next.calls == 0

    # Max request-attempt enforcement
    router_cap = QuotaAwareModelRouter(
        reg, {"gemini-helium": p_next, "deterministic_local": DeterministicExplanationProvider()}, val, max_total_attempts=0
    )
    cap_res = router_cap.run_benchmark_arm("gemini-helium", cases)
    assert all(r["status"] == "budget_exhausted" for r in cap_res)

    # Provider request payload check (no temperature, thinking_level=HIGH, retry=1)
    gprov = GeminiExplanationProvider(reg.get("gemini-helium"), PROMPT_TEXT, RESPONSE_SCHEMA)
    payload = gprov.build_request_payload(cases[0])
    assert "temperature" not in payload["config"]
    assert payload["config"]["thinking_level"] == "HIGH"
    assert payload["config"]["http_retry_attempts"] == 1

