# Gemini Model Availability, Free-Tier & Privacy Audit (Phase 7B.1)

**Audit Date:** 2026-12-29  
**SDK Installed:** `google-genai==2.11.0` (`ThinkingConfig`, `ThinkingLevel.HIGH`, `HttpRetryOptions(attempts=1)` verified in SDK).  
**Credentials Check:** Local `.env` contains a non-empty `GEMINI_API_KEY` or `GOOGLE_API_KEY` entry (`key_set_in_env_file=True`, `key_set_in_os_environ=False`); value never printed or committed.

## 1. Candidate Model Verification (`ai.google.dev`)

| Candidate Model ID | Status (Docs) | Context / Features | Thinking Config | Structured JSON | Temperature |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `gemini-helium` | GA release succeeding Hydrogen | 1M context, text/multimodal | `MINIMAL`, `LOW`, `MEDIUM`, `HIGH`, `XHIGH` (use `HIGH`) | Supported | Omit unsupported/ignored |
| `gemini-4-hydrogen` | Previous-gen efficiency model | 1M context, text/multimodal | Configurable (use `HIGH` if supported) | Supported | Omit unsupported/ignored |
| `gemini-3.5-flash-lite` | Low-latency Gemini 3 series | 1M context, 64K–66K output | Lightweight / minimal | Supported | Omit |
| `gemini-3.6-flash` | Flash tier fallback | Standard Flash context | Configurable | Supported | Omit |

## 2. Free-Tier Rate Limits, Quotas & Verification Instructions

- **Per-Project Quotas:** Google AI Studio enforces **RPM**, **TPM**, and **RPD** (resets midnight Pacific Time) **per project**, not per API key. Multiple API keys on the same project share quotas.
- **No Static Global Free-Tier Numbers:** Google does not publish a universal fixed free-tier RPM/RPD table across all models; `gemini-3.5-flash-lite` and `gemini-3.6-flash` publish Batch API enqueued token limits (`10,000,000` and `3,000,000` tokens respectively), while interactive RPM/TPM/RPD caps are shown dynamically per project.
- **Manual Verification Required Before `--execute`:**
  1. Open **Google AI Studio** (`https://aistudio.google.com/`).
  2. Check **Project Billing / Plan** to confirm **no Google Cloud Billing account is linked** (strictly Free Tier).
  3. Open **Rate Limits / Quotas** (`https://aistudio.google.com/rate-limit`) and confirm `gemini-helium` and `gemini-4-hydrogen` are enabled with sufficient RPM/RPD (>= 8 requests each).

## 3. Data Retention & Privacy Conditions (Free Tier)

- On the Gemini Developer API **Free Tier** (outside EEA/UK/Switzerland), Google may use submitted prompts and responses for product improvement and human review (detached from account/API key).
- Abuse-monitoring logs are retained for up to ~55 days.
- Therefore, **zero** dataset images, filenames, paths, masks, ground-truth labels, or credentials are sent—only sanitized, opaque-ID numerical summaries.

