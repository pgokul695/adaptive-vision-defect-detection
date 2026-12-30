"""Phase 7B.2 offline tests: MINIMAL thinking, ledger, preflight gate, fallback, and lock separation."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from model.stage2.phase7b1_providers import (
    DeterministicExplanationProvider,
    ExplanationModelRegistry,
    GeminiExplanationProvider,
    QuotaAwareModelRouter,
    redact_secrets,
)
from model.stage2.phase7b1_runner import PROMPT_TEXT, RESPONSE_SCHEMA
from model.stage2.phase7b1_validator import (
    EvidenceGroundingValidator,
    check_no_answer_leakage,
    render_deterministic_structured,
)
from model.stage2.phase7b2_runner import (
    PREFLIGHT_CASE_ID,
    PersistentAttemptLedger,
    build_operational_cache_key,
    build_phase7b2_offline,
    check_preflight_passed,
    execute_phase7b2_stage,
    make_phase7b2_registry,
)

ROOT_DIR = Path(__file__).resolve().parent.parent


class _MockGenProvider:
    def __init__(self, fn):
        self.fn = fn
        self.calls = 0

    def generate(self, rec):
        self.calls += 1
        return self.fn(rec)


def test_offline_build_lock_and_mutable_separation(tmp_path):
    docs_dir = tmp_path / "docs"
    runs_dir = tmp_path / "runs"
    preview = build_phase7b2_offline(docs_dir=docs_dir, runs_dir=runs_dir)
    assert preview["external_calls_executed"] == 0
    assert preview["planned_preflight_requests"]["total"] == 2
    assert preview["planned_total_requests_if_preflight_passes_and_approved"]["total"] == 16

    lock = json.loads((docs_dir / "phase7b2_protocol_lock.json").read_text())
    assert "blinded_kit_sha256" not in lock  # mutable outputs excluded from immutable lock

    san = json.loads((docs_dir / "sanitized_inputs.json").read_text())
    assert len(san) == 8
    assert san[0]["case_id"] == PREFLIGHT_CASE_ID
    for s in san:
        assert check_no_answer_leakage(s) == []

    # MINIMAL config, timeout=90, retry=1, no temperature
    reg = make_phase7b2_registry()
    for mid in ("gemini-3.5-flash-lite", "gemini-helium"):
        spec = reg.get(mid)
        assert spec.thinking_level == "MINIMAL"
        assert spec.max_output_tokens == 2048
        prov = GeminiExplanationProvider(spec, PROMPT_TEXT, RESPONSE_SCHEMA, timeout_s=90.0)
        payload = prov.build_request_payload(san[0])
        assert payload["config"]["thinking_level"] == "MINIMAL"
        assert payload["config"]["max_output_tokens"] == 2048
        assert payload["config"]["http_retry_attempts"] == 1
        assert payload["config"]["timeout_s"] == 90.0
        assert "temperature" not in payload["config"]


def test_persistent_ledger_survives_restart_and_prevents_duplicates(tmp_path):
    lp = tmp_path / "ledger.json"
    l1 = PersistentAttemptLedger(lp, max_total=4, max_per_model=2)
    assert l1.reserve("gemini-3.5-flash-lite", "c1") is True
    assert l1.reserve("gemini-3.5-flash-lite", "c1") is False  # no duplicate
    assert l1.reserve("gemini-3.5-flash-lite", "c2") is True
    assert l1.reserve("gemini-3.5-flash-lite", "c3") is False  # per-model cap=2
    # Simulate process restart
    l2 = PersistentAttemptLedger(lp, max_total=4, max_per_model=2)
    assert l2.reserve("gemini-3.5-flash-lite", "c1") is False
    assert l2.reserve("gemini-helium", "c1") is True
    assert l2.reserve("gemini-helium", "c2") is True
    assert l2.reserve("gemini-helium", "c3") is False  # total cap=4


def test_preflight_pass_and_stop_rules(tmp_path):
    docs_dir = tmp_path / "docs"
    runs_dir = tmp_path / "runs"
    build_phase7b2_offline(docs_dir=docs_dir, runs_dir=runs_dir)

    ok_fn = lambda r: {
        "status": "ok", "finish_reason": "FinishReason.STOP", "model_id": "m",
        "parsed": render_deterministic_structured(r), "latency_s": 0.5,
        "usage": {"input_tokens": 1400, "thinking_tokens": 10, "output_tokens": 200, "total_tokens": 1610},
    }
    fail_503 = lambda r: {"status": "transient_5xx", "error": "503 UNAVAILABLE", "latency_s": 1.0, "usage": {}}
    fail_max = lambda r: {"status": "truncated_max_tokens", "finish_reason": "FinishReason.MAX_TOKENS", "latency_s": 2.0, "usage": {"thinking_tokens": 2048}}
    fail_ground = lambda r: {
        "status": "ok", "finish_reason": "FinishReason.STOP", "latency_s": 0.5,
        "parsed": {**render_deterministic_structured(r), "inspection_summary": "Score 999.99 [anomaly_score]."},
    }

    # One-model preflight failure blocks Stage 2
    p1 = {"gemini-3.5-flash-lite": _MockGenProvider(ok_fn), "gemini-helium": _MockGenProvider(fail_503)}
    execute_phase7b2_stage("preflight", providers_override=p1, docs_dir=docs_dir, runs_dir=runs_dir)
    assert check_preflight_passed(runs_dir)["passed"] is False
    with pytest.raises(RuntimeError, match="PREFLIGHT_STOP_RULE"):
        execute_phase7b2_stage("remaining", providers_override=p1, docs_dir=docs_dir, runs_dir=runs_dir)

    # Both-model preflight failure (MAX_TOKENS + grounding violation) blocks Stage 2
    docs2, runs2 = tmp_path / "docs2", tmp_path / "runs2"
    build_phase7b2_offline(docs_dir=docs2, runs_dir=runs2)
    p2 = {"gemini-3.5-flash-lite": _MockGenProvider(fail_max), "gemini-helium": _MockGenProvider(fail_ground)}
    execute_phase7b2_stage("preflight", providers_override=p2, docs_dir=docs2, runs_dir=runs2)
    assert check_preflight_passed(runs2)["passed"] is False
    with pytest.raises(RuntimeError, match="PREFLIGHT_STOP_RULE"):
        execute_phase7b2_stage("remaining", providers_override=p2, docs_dir=docs2, runs_dir=runs2)

    # Both-model preflight pass unlocks Stage 2 without repeating case 0
    docs3, runs3 = tmp_path / "docs3", tmp_path / "runs3"
    build_phase7b2_offline(docs_dir=docs3, runs_dir=runs3)
    p3 = {"gemini-3.5-flash-lite": _MockGenProvider(ok_fn), "gemini-helium": _MockGenProvider(ok_fn)}
    execute_phase7b2_stage("preflight", providers_override=p3, docs_dir=docs3, runs_dir=runs3)
    assert check_preflight_passed(runs3)["passed"] is True
    execute_phase7b2_stage("remaining", providers_override=p3, docs_dir=docs3, runs_dir=runs3)
    assert p3["gemini-3.5-flash-lite"].calls == 8  # 1 preflight + 7 remaining (no duplicate!)
    assert p3["gemini-helium"].calls == 8


def test_operational_cache_key_fallback_and_redaction():
    reg = make_phase7b2_registry()
    val = EvidenceGroundingValidator()
    san = json.loads((ROOT_DIR / "docs/phase7b1/sanitized_inputs.json").read_text())[0]
    k1 = build_operational_cache_key("gemini-3.5-flash-lite", "MINIMAL", 2048, "p1", san, "s1")
    k2 = build_operational_cache_key("gemini-helium", "MINIMAL", 2048, "p1", san, "s1")
    assert k1 != k2
    assert "AIza" not in redact_secrets("error AIzaSyFakeKey1234567890")

    router = QuotaAwareModelRouter(
        reg,
        {
            "gemini-3.5-flash-lite": _MockGenProvider(lambda r: {"status": "quota_rpm_tpm", "latency_s": 0.1}),
            "gemini-helium": _MockGenProvider(lambda r: {"status": "transient_5xx", "latency_s": 0.1}),
            "gemini-3.6-flash": _MockGenProvider(lambda r: {"status": "error:ReadTimeout", "latency_s": 90.0}),
            "deterministic_local": DeterministicExplanationProvider(),
        },
        val,
    )
    res = router.run_operational_fallback(san, ["gemini-3.5-flash-lite", "gemini-helium", "gemini-3.6-flash", "deterministic_local"])
    assert res["selected_model"] == "deterministic_local"
    assert res["fallback_used"] is True
