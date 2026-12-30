"""Phase 7B.1: Model registry, provider abstractions, quota-aware router, and audit logger."""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from model.stage2.phase7b1_validator import (
    EvidenceGroundingValidator,
    render_deterministic_structured,
)


def redact_secrets(text: str) -> str:
    """Redact any API keys or bearer tokens from logs and exception messages."""
    text = re.sub(r"AIza[0-9A-Za-z_\-]{10,}", "[REDACTED_API_KEY]", text)
    text = re.sub(r"(?i)(api[_-]?key|authorization|bearer)\s*[:=]\s*[^\s,;\"']+", r"\1=[REDACTED]", text)
    return text


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    provider: str  # "gemini" or "deterministic"
    status: str    # "ga_verified", "documented_candidate", "local_offline"
    free_tier_allowed: bool
    paid_tier: bool
    thinking_level: Optional[str] = "HIGH"
    max_output_tokens: int = 1024
    supports_structured_json: bool = True
    omit_temperature: bool = True


class ExplanationModelRegistry:
    """Registry of approved free-tier Gemini models and local deterministic fallback."""

    def __init__(self) -> None:
        self._specs: Dict[str, ModelSpec] = {
            "gemini-helium": ModelSpec(
                model_id="gemini-helium",
                provider="gemini",
                status="documented_candidate",
                free_tier_allowed=True,
                paid_tier=False,
                thinking_level="HIGH",
                max_output_tokens=1024,
                omit_temperature=True,
            ),
            "gemini-4-hydrogen": ModelSpec(
                model_id="gemini-4-hydrogen",
                provider="gemini",
                status="documented_candidate",
                free_tier_allowed=True,
                paid_tier=False,
                thinking_level="HIGH",
                max_output_tokens=1024,
                omit_temperature=True,
            ),
            "gemini-3.5-flash-lite": ModelSpec(
                model_id="gemini-3.5-flash-lite",
                provider="gemini",
                status="ga_verified",
                free_tier_allowed=True,
                paid_tier=False,
                thinking_level="MINIMAL",
                max_output_tokens=1024,
                omit_temperature=True,
            ),
            "gemini-3.6-flash": ModelSpec(
                model_id="gemini-3.6-flash",
                provider="gemini",
                status="documented_candidate",
                free_tier_allowed=True,
                paid_tier=False,
                thinking_level="HIGH",
                max_output_tokens=1024,
                omit_temperature=True,
            ),
            "deterministic_local": ModelSpec(
                model_id="deterministic_local",
                provider="deterministic",
                status="local_offline",
                free_tier_allowed=True,
                paid_tier=False,
                thinking_level=None,
                max_output_tokens=0,
                omit_temperature=True,
            ),
        }

    def get(self, model_id: str) -> ModelSpec:
        if model_id not in self._specs:
            raise KeyError(f"Unregistered model_id: {model_id}")
        spec = self._specs[model_id]
        if spec.paid_tier or not spec.free_tier_allowed:
            raise PermissionError(f"Paid or non-free-tier model rejected: {model_id}")
        return spec

    def list_models(self) -> List[str]:
        return list(self._specs.keys())


class ExplanationAuditLogger:
    """Append-only JSONL audit logger with automatic credential redaction."""

    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, event: Dict[str, Any]) -> None:
        safe = json.loads(redact_secrets(json.dumps(event)))
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(safe) + "\n")


class DeterministicExplanationProvider:
    model_id = "deterministic_local"

    def generate(self, evidence: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        out = render_deterministic_structured(evidence)
        return {
            "status": "ok",
            "model_id": self.model_id,
            "model_version": "deterministic_v2",
            "raw_text": json.dumps(out),
            "parsed": out,
            "latency_s": round(time.perf_counter() - t0, 6),
            "usage": {"input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0},
        }


class GeminiExplanationProvider:
    """Stateless text-only Google GenAI provider with strict retry=1 budget and error classification."""

    def __init__(
        self,
        spec: ModelSpec,
        prompt_text: str,
        response_schema: Dict[str, Any],
        timeout_s: float = 30.0,
        client_factory: Optional[Callable[[], Any]] = None,
    ) -> None:
        self.spec = spec
        self.prompt_text = prompt_text
        self.response_schema = response_schema
        self.timeout_s = timeout_s
        self._client_factory = client_factory

    def _get_client(self) -> Any:
        if self._client_factory is not None:
            return self._client_factory()
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            env_p = Path(__file__).resolve().parent.parent.parent / ".env"
            found: Dict[str, str] = {}
            if env_p.is_file():
                for line in env_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                    s = line.strip()
                    if s and not s.startswith("#") and "=" in s:
                        k, v = s.split("=", 1)
                        k, v = k.strip(), v.strip().strip('"').strip("'")
                        if k in ("GEMINI_API_KEY", "GOOGLE_API_KEY") and v:
                            found[k] = v
            if len(set(found.values())) > 1:
                raise PermissionError("Ambiguous API keys in .env (GEMINI_API_KEY vs GOOGLE_API_KEY differ)")
            api_key = next(iter(found.values()), None)
        if not api_key:
            raise PermissionError("Missing GEMINI_API_KEY / GOOGLE_API_KEY in environment or .env")
        from google import genai
        return genai.Client(api_key=api_key)

    def build_request_payload(self, evidence: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "model": self.spec.model_id,
            "contents": [self.prompt_text, json.dumps(evidence, indent=2)],
            "config": {
                "max_output_tokens": self.spec.max_output_tokens,
                "response_mime_type": "application/json",
                "response_schema": self.response_schema,
                "thinking_level": self.spec.thinking_level,
                "include_thoughts": False,
                "http_retry_attempts": 1,
                "timeout_s": self.timeout_s,
                "tools": "DISABLED",
            },
        }

    def generate(self, evidence: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        try:
            client = self._get_client()
            from google.genai import types
            tcfg = (
                types.ThinkingConfig(
                    thinking_level=getattr(types.ThinkingLevel, self.spec.thinking_level),
                    include_thoughts=False,
                )
                if self.spec.thinking_level
                else None
            )
            cfg = types.GenerateContentConfig(
                max_output_tokens=self.spec.max_output_tokens,
                response_mime_type="application/json",
                response_schema=self.response_schema,
                thinking_config=tcfg,
                http_options=types.HttpOptions(
                    timeout=int(self.timeout_s * 1000),
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            )
            resp = client.models.generate_content(
                model=self.spec.model_id,
                contents=[self.prompt_text, json.dumps(evidence, indent=2)],
                config=cfg,
            )
            raw_text = getattr(resp, "text", "") or ""
            cands = getattr(resp, "candidates", None) or []
            finish_reason = str(getattr(cands[0], "finish_reason", "UNKNOWN")) if cands else "UNKNOWN"
            um = getattr(resp, "usage_metadata", None)
            usage = {
                "input_tokens": getattr(um, "prompt_token_count", None) if um else None,
                "output_tokens": getattr(um, "candidates_token_count", None) if um else None,
                "thinking_tokens": getattr(um, "thoughts_token_count", None) if um else None,
                "total_tokens": getattr(um, "total_token_count", None) if um else None,
            }
            try:
                parsed = json.loads(raw_text)
            except json.JSONDecodeError as exc:
                return {
                    "status": "truncated_max_tokens" if "MAX_TOKENS" in finish_reason.upper() else "malformed_json",
                    "error": redact_secrets(str(exc)),
                    "finish_reason": finish_reason,
                    "raw_text": raw_text,
                    "model_id": self.spec.model_id,
                    "model_version": getattr(resp, "model_version", self.spec.model_id),
                    "latency_s": round(time.perf_counter() - t0, 4),
                    "usage": usage,
                }
            if "MAX_TOKENS" in finish_reason.upper():
                return {
                    "status": "truncated_max_tokens",
                    "error": f"Truncated finish_reason={finish_reason}",
                    "finish_reason": finish_reason,
                    "raw_text": raw_text,
                    "model_id": self.spec.model_id,
                    "model_version": getattr(resp, "model_version", self.spec.model_id),
                    "latency_s": round(time.perf_counter() - t0, 4),
                    "usage": usage,
                }
            return {
                "status": "ok",
                "finish_reason": finish_reason,
                "model_id": self.spec.model_id,
                "model_version": getattr(resp, "model_version", self.spec.model_id),
                "raw_text": raw_text,
                "parsed": parsed,
                "latency_s": round(time.perf_counter() - t0, 4),
                "usage": usage,
            }
        except Exception as exc:
            msg = redact_secrets(str(exc))
            low = msg.lower()
            code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
            if code in (401, 403) or "api key" in low or "permission" in low or "unauthorized" in low:
                status = "auth_error"
            elif code == 429 or "429" in low or "quota" in low or "rate limit" in low:
                status = "quota_daily_exhausted" if ("daily" in low or "per day" in low or "rpd" in low) else "quota_rpm_tpm"
            elif code == 400 or "400" in low or "invalid argument" in low or "schema" in low:
                status = "bad_request_400"
            elif code in (500, 503) or "503" in low or "500" in low or "unavailable" in low or "timeout" in low:
                status = "transient_5xx"
            else:
                status = f"error:{type(exc).__name__}"
            return {
                "status": status,
                "error": msg,
                "model_id": self.spec.model_id,
                "latency_s": round(time.perf_counter() - t0, 4),
                "usage": {},
            }


@dataclass
class RouterState:
    attempts_used: int = 0
    unavailable_models: Dict[str, str] = field(default_factory=dict)


class QuotaAwareModelRouter:
    """Supports Mode A (strict single-arm benchmark) and Mode B (configurable free-tier fallback)."""

    def __init__(
        self,
        registry: ExplanationModelRegistry,
        providers: Dict[str, Any],
        validator: EvidenceGroundingValidator,
        logger: Optional[ExplanationAuditLogger] = None,
        max_total_attempts: int = 16,
        cache_dir: Optional[Path] = None,
    ) -> None:
        self.registry = registry
        self.providers = providers
        self.validator = validator
        self.logger = logger
        self.max_total_attempts = max_total_attempts
        self.cache_dir = cache_dir
        self.state = RouterState()

    def _cache_file(self, model_id: str, case_id: str) -> Optional[Path]:
        if self.cache_dir is None:
            return None
        return self.cache_dir / model_id / f"{case_id}.json"

    def run_benchmark_arm(self, model_id: str, cases: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Mode A: Run exactly one model across cases; never silently substitute another model."""
        self.registry.get(model_id)  # validates registered & free-tier
        provider = self.providers[model_id]
        results: List[Dict[str, Any]] = []

        for rec in cases:
            cid = rec["case_id"]
            cf = self._cache_file(model_id, cid)
            if cf is not None and cf.is_file():
                cached = json.loads(cf.read_text(encoding="utf-8"))
                results.append(cached)
                continue

            if model_id in self.state.unavailable_models:
                results.append({"case_id": cid, "model_id": model_id, "status": "paused_arm_unavailable", "valid": False})
                continue
            if model_id != "deterministic_local" and self.state.attempts_used >= self.max_total_attempts:
                results.append({"case_id": cid, "model_id": model_id, "status": "budget_exhausted", "valid": False})
                continue

            if model_id != "deterministic_local":
                self.state.attempts_used += 1

            res = provider.generate(rec)
            if res["status"] == "ok":
                val = self.validator.validate(res["parsed"], rec)
                res["valid"] = val["valid"]
                res["validation_errors"] = val["errors"]
                res["manual_review_flags"] = val["manual_review_flags"]
            else:
                res["valid"] = False
                res["validation_errors"] = [res["status"]]
                if res["status"] in ("quota_daily_exhausted", "auth_error", "bad_request_400"):
                    self.state.unavailable_models[model_id] = res["status"]

            res["case_id"] = cid
            if cf is not None:
                cf.parent.mkdir(parents=True, exist_ok=True)
                tmp_cf = cf.with_suffix(".json.tmp")
                tmp_cf.write_text(json.dumps(res, indent=2), encoding="utf-8")
                tmp_cf.replace(cf)
            if self.logger:
                self.logger.log({"mode": "A_BENCHMARK", "case_id": cid, "model_id": model_id, "status": res["status"], "valid": res["valid"]})
            results.append(res)
        return results

    def run_operational_fallback(
        self,
        evidence: Dict[str, Any],
        fallback_chain: List[str],
    ) -> Dict[str, Any]:
        """Mode B: Try free-tier models in order, falling back to deterministic_local on failure/invalid."""
        cid = evidence["case_id"]
        attempted: List[Dict[str, Any]] = []
        for mid in fallback_chain:
            self.registry.get(mid)
            if mid in self.state.unavailable_models:
                attempted.append({"model_id": mid, "skipped": self.state.unavailable_models[mid]})
                continue
            if mid != "deterministic_local" and self.state.attempts_used >= self.max_total_attempts:
                attempted.append({"model_id": mid, "skipped": "budget_exhausted"})
                continue

            if mid != "deterministic_local":
                self.state.attempts_used += 1

            res = self.providers[mid].generate(evidence)
            if res["status"] == "ok":
                val = self.validator.validate(res["parsed"], evidence)
                if val["valid"]:
                    return {
                        "case_id": cid,
                        "selected_model": mid,
                        "fallback_used": mid != fallback_chain[0],
                        "response": res["parsed"],
                        "attempts": attempted + [{"model_id": mid, "status": "ok"}],
                    }
                attempted.append({"model_id": mid, "status": "validation_failed", "errors": val["errors"]})
            else:
                attempted.append({"model_id": mid, "status": res["status"]})
                if res["status"] in ("quota_daily_exhausted", "auth_error", "bad_request_400"):
                    self.state.unavailable_models[mid] = res["status"]
                if res["status"] in ("auth_error", "bad_request_400"):
                    break  # stop external calls on config/auth errors, fall through to deterministic

        # Offline deterministic guarantee
        det_res = self.providers["deterministic_local"].generate(evidence)
        return {
            "case_id": cid,
            "selected_model": "deterministic_local",
            "fallback_used": True,
            "response": det_res["parsed"],
            "attempts": attempted + [{"model_id": "deterministic_local", "status": "ok"}],
        }

