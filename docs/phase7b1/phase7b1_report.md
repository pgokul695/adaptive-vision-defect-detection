# Phase 7B.1 — Multi-Model Gemini Evaluation & Resilient Free-Tier Inference Report

**Status:** All `16` budgeted external requests executed (`8` `gemini-helium` + `8` `gemini-4-hydrogen`, `0` retries, `0` model substitutions, `0` paid usage). Both LLM arms produced `0/8` valid JSON responses due to two distinct failure modes: (1) `thinking_level=HIGH` exhausting the shared `max_output_tokens=1024` budget on `FinishReason.MAX_TOKENS` (`2/8` Helium, `4/8` Hydrogen), and (2) server-side `503 UNAVAILABLE` / `ServerError` / `ReadTimeout` (`6/8` Helium, `4/8` Hydrogen). `T0_DETERMINISTIC` remains `8/8` (`1.0`) grounded.

---

## 1. Execution Summary (`docs/phase7b1/model_comparison.csv`)

| Arm | Model ID | Attempted | Successful JSON | Grounding Pass | Mean Latency (s) | Latency Range (s) | Input Tokens | Output Tokens | Thinking Tokens | Truncated (`MAX_TOKENS`) | 5xx / Timeout | Fallback Needed |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `T0_DETERMINISTIC` | `deterministic_local` | 8 | 8 | `1.0000` (`8/8`) | `0.0000` | `0.0000-0.0000` | 0 | 0 | 0 | 0 | 0 | 0 |
| `T1_GEMINI_HELIUM` | `gemini-helium` | 8 | 0 | `0.0000` (`0/8`) | `19.0225` | `2.4667-30.1707` | `2,947` | `0` | `2,048` | `2` | `6` | `8` |
| `T2_GEMINI_HYDROGEN` | `gemini-4-hydrogen` | 8 | 0 | `0.0000` (`0/8`) | `15.7494` | `1.6537-30.1448` | `5,894` | `0` | `4,098` | `4` | `4` | `8` |

- **Key Diagnostic Finding (`FinishReason.MAX_TOKENS`):** On all `6` cases that reached model generation (`2` Helium: `1472`/`1475` input tokens, `1024`/`1024` thinking tokens; `4` Hydrogen: `1472`/`1479`/`1475`/`1468` input tokens, `1024`/`1024`/`1024`/`1026` thinking tokens), `thinking_level=HIGH` consumed the entire `max_output_tokens=1024` budget internally before emitting any JSON (`output_tokens = null/0`).
- **Budget & Estimate Note:** Exactly `16` external requests were attempted (`2` preflight + `14` remaining). Total observed tokens across the 6 non-5xx calls were `2,947 + 2,048 = 4,995` (Helium) and `5,894 + 4,098 = 9,992` (Hydrogen), well below the pre-run `30,784` estimate (which was an estimate, not a guaranteed ceiling).
- **Blinded Review Kit:** [blinded_review_kit.json](file:///home/gokul-p/Project/Main%20Project/docs/phase7b1/blinded_review_kit.json) and blank [blinded_rating_sheet.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase7b1/blinded_rating_sheet.csv) preserve the real deterministic outputs alongside `[MODEL_RESPONSE_UNAVAILABLE: ...]` for the failed Gemini calls; private answer key remains in `runs/phase7b1/`.

---

## 2. Section 17 Final Questions

1. **Are Helium and Hydrogen both usable with our actual free-tier Gemini Developer API project?**  
   **Confirmed recognizable, but not usable under the frozen `thinking_level=HIGH` + `max_output_tokens=1024` + `30s` timeout settings on Free Tier:** Both models accepted requests without `401`/`403`/`400`/`404` errors, but `10/16` calls failed with `503 UNAVAILABLE` / `ServerError` / `ReadTimeout` (`30s`), and all `6/16` calls that ran truncated in internal thinking (`MAX_TOKENS`).
2. **What are their verified available limits?**  
   No `429` rate-limit errors occurred across `16` requests (`8` per model), and actual input prompt size was `1,468–1,479` tokens per case. Exact RPM/TPM/RPD ceilings remain project-dynamic in Google AI Studio.
3. **Does either model improve explanation quality compared to our deterministic baseline?**  
   **No (`0/8` vs `8/8`).** Neither model produced a single complete JSON response under the frozen protocol; `T0_DETERMINISTIC` produced `8/8` valid, grounded explanations (`152` mean words, `0.0000s`).
4. **Does stronger reasoning improve factual grounding, or does it introduce unsupported interpretations?**  
   With `thinking_level=HIGH` and `max_output_tokens=1024`, reasoning consumed `100%` of the output token budget (`1,024–1,026` thinking tokens, `0` visible output tokens). Grounding quality of visible LLM text could not be measured because `0` complete outputs were emitted.
5. **Can the explanations accurately describe adaptive CNN–Swin fusion without confusing gate weights with causal importance?**  
   `T0_DETERMINISTIC` passes `8/8` across all 4 validation layers; `gemini-helium` and `gemini-4-hydrogen` emitted `0/8` complete responses.
6. **How many responses failed automated grounding validation?**  
   `T0_DETERMINISTIC`: `0/8`. `T1_GEMINI_HELIUM`: `8/8` failed (`2` `truncated_max_tokens`, `6` `5xx/timeout`). `T2_GEMINI_HYDROGEN`: `8/8` failed (`4` `truncated_max_tokens`, `4` `5xx/timeout`).
7. **How many required deterministic fallback?**  
   `0/8` for `T0_DETERMINISTIC`; `8/8` for `T1_GEMINI_HELIUM` and `8/8` for `T2_GEMINI_HYDROGEN` (raw failures preserved separately from fallback in [model_comparison.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase7b1/model_comparison.csv)).
8. **Is the multi-model fallback mechanism reliable?**  
   Offline mocked tests (`tests/test_phase7b1_multimodel_xai.py`) verify Mode B fallback across `429`, `503`, `401`, and `malformed_json` to `deterministic_local`, and Mode A persisted/resumed cleanly without duplicating `case_9b7c55a9`. Under live Free-Tier load, deterministic fallback is essential because both `gemini-helium` and `gemini-4-hydrogen` experienced `503`/timeout and `MAX_TOKENS` failures.
9. **Is LLM fine-tuning justified by the observed failures?**  
   **No.** The observed failures were infrastructure load (`503`/timeout) and token-budget allocation (`thinking_level=HIGH` vs `max_output_tokens=1024`), not domain-knowledge failures.
10. **What remains before integrating explanations into our existing inspection dashboard?**  
    (a) Keep `deterministic_local` as the primary reliable offline explanation provider; (b) if re-evaluating Gemini in a future phase, lower `thinking_level` (`LOW`/`MINIMAL`) or raise `max_output_tokens` (e.g., `>= 4096`) and increase timeout (`>= 60s`), with `gemini-3.5-flash-lite` as operational fallback; and (c) enforce the `P0` separation guard so CNN–Swin gate explanations are never attached to `P0` inspections.
