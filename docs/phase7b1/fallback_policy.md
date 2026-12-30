# Phase 7B.1 Fallback & Rate-Limit Policy

## Mode A — Research Benchmark (Strict Isolation)
- Arms: `T0_DETERMINISTIC`, `T1_GEMINI_HELIUM` (`gemini-helium`), `T2_GEMINI_HYDROGEN` (`gemini-4-hydrogen`).
- **No silent model substitution:** Each arm runs only its assigned model across the 8 sanitized cases (`max_attempts_total = 16`, `sdk_retry_attempts = 1`).
- On `quota_daily_exhausted`, `auth_error`, or `bad_request_400`, the affected arm pauses and saves progress in `runs/phase7b1/raw_responses/<model_id>/` so resuming never duplicates completed requests.
- Validation failures preserve the raw response for audit and are counted in the denominator.

## Mode B — Operational Fallback (Resilient Production-Style Chain)
Configurable priority chain:
1. `gemini-helium`
2. `gemini-4-hydrogen`
3. `gemini-3.5-flash-lite` (verified free-tier Flash fallback)
4. `deterministic_local` (offline guarantee)

### Error Handling Matrix
- **429 RPM/TPM:** Respect `Retry-After` / mark transient failure without uncontrolled retry loops.
- **429 Daily Quota Exhausted:** Mark model unavailable in circuit breaker and advance to next approved free-tier model.
- **500 / 503 / Timeout:** Bounded handling within `max_total_attempts`; advance to next fallback.
- **400 Invalid Schema/Config:** Stop external calls immediately and fall back to `deterministic_local`.
- **401 / 403 Auth Error:** Stop external calls immediately without exposing credentials and fall back to `deterministic_local`.
- **Malformed JSON / Validation Failure:** Preserve raw output, log failure, and return `deterministic_local` in Mode B.

