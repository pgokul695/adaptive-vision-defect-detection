# Phase 7B.2 Mandatory Two-Request Preflight Checklist

**Preflight Case:** `case_9b7c55a9` (sequential: `gemini-3.5-flash-lite` then `gemini-helium`, counted as `2` of `16` max attempts).

1. API request succeeded (HTTP 200, no `503`/`ServerError`/`ReadTimeout`/`429`/`401`/`403`/`400`).
2. Non-empty candidate response exists.
3. `finish_reason` indicates normal completion (`STOP`), not `MAX_TOKENS`.
4. Zero `MAX_TOKENS` truncation.
5. `json.loads(raw_text)` succeeds.
6. All 10 required schema fields present (`ResponseSchema` valid).
7. Numerical & directional grounding passes (Layer 2).
8. Evidence provenance validation passes (Layer 4).
9. Zero critical unsupported claims (Layer 3).
10. Token usage (`input`, `thinking`, `output`, `total`) and latency recorded.

**Pass Rule:** BOTH models must pass all 10 checks independently.  
**Stop Rule:** If EITHER model fails any check, `execute_phase7b2_stage("remaining")` refuses to run programmatically.

