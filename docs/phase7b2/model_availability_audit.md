# Phase 7B.2 Model Availability & Configuration Audit

**SDK:** `google-genai==2.11.0` (`ThinkingConfig`, `ThinkingLevel.MINIMAL`, `HttpRetryOptions(attempts=1)` verified in SDK).

| Arm | Model ID | API Availability | `MINIMAL` Thinking | Structured JSON | `max_output_tokens` | Timeout |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: |
| `T0_DETERMINISTIC` | `deterministic_local` | Offline local | N/A | Yes | N/A | N/A |
| `T1_GEMINI_FLASH_LITE` | `gemini-3.5-flash-lite` | Gemini Developer API (Free Tier candidate) | Supported (`ThinkingLevel.MINIMAL`, default) | Supported (`application/json` + schema) | `2048` | `90s` |
| `T2_GEMINI_HELIUM_MINIMAL` | `gemini-helium` | Gemini Developer API (Free Tier candidate; recognized in 7B.1) | Supported (`ThinkingLevel.MINIMAL`, API-only; avoid deprecated `thinking_budget`) | Supported (`application/json` + schema) | `2048` | `90s` |

**Operational Fallback Alternative:** `gemini-3.6-flash` (only if verified free and available at runtime), followed by `deterministic_local` as the offline guarantee.

**Sampling Parameters:** Unsupported/ignored `temperature` is omitted. `include_thoughts = False`, Google Search / grounding / retrieval / code execution / image uploads / tools are disabled.

