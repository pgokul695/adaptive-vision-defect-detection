# Phase 7B.1 Execution Addendum — Staged Preflight & Atomic Resume

**Parent Protocol Lock:** `docs/phase7b1/phase7b1_protocol_lock.json` (`protocol_sha256: 4e3170608601e3ce5dfde26ec38528b0e10870a6a09047bb299f5dd662c076eb`, preserved unchanged).

## Staged Execution Procedure
1. **Stage 1 (Preflight):** Execute only the first scheduled case (`case_9b7c55a9`) for `gemini-helium` and `gemini-4-hydrogen` (`2` requests total, counted against the `16`-attempt maximum and retained in `runs/phase7b1/raw_responses/`).
2. **Preflight Gate:** Check completion status, `finish_reason` (truncation check), JSON parsing, schema validation, grounding validation, and token usage. If either response is truncated, configuration is rejected, or billing status is uncertain, pause immediately without modifying prompt, schema, token cap, or model.
3. **Stage 2 (Remaining Cases):** If preflight passes, execute the remaining 7 cases sequentially for `gemini-helium` (max 8 attempts total) and `gemini-4-hydrogen` (max 8 attempts total; max 16 total across both arms).
4. **No Duplicate Requests:** Each attempted case is persisted atomically before proceeding; resuming skips any case already recorded in `runs/phase7b1/raw_responses/<model>/<case_id>.json`.

