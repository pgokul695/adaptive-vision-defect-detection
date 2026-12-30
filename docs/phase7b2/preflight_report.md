# Phase 7B.2 Stage 1 — Controlled Preflight Report

**Status:** **STOPPED after 1 external call** (`gemini-3.5-flash-lite` on `case_9b7c55a9`) per the locked preflight stop rule. `gemini-helium` was **not attempted** (`0` calls). Stage 2 (`remaining`) was **not executed**.

> **Blinding Notice:** Anyone reading the identified `gemini-3.5-flash-lite` output for `case_9b7c55a9` below is no longer blinded for that case. The separate human-review kit (`blinded_review_kit.json`) and rating sheet (`blinded_rating_sheet.csv`) remain anonymous and blank.

---

## 1. Ledger & Budget Accounting
- **Ledger Before:** `total_reserved = 0` (`gemini-3.5-flash-lite`: `8` remaining, `gemini-helium`: `8` remaining, `total`: `16` remaining).
- **Ledger After:** `total_reserved = 1` (`gemini-3.5-flash-lite::case_9b7c55a9` state=`"ok"`).
- **Remaining Budget:** `gemini-3.5-flash-lite`: `7`, `gemini-helium`: `8`, `total`: `15`.

---

## 2. Raw Preflight Inspection (`case_9b7c55a9`)

| Metric | `T1_GEMINI_FLASH_LITE` (`gemini-3.5-flash-lite`) | `T2_GEMINI_HELIUM_MINIMAL` (`gemini-helium`) |
| :--- | :--- | :--- |
| **Requested / Returned Model ID** | `gemini-3.5-flash-lite` / `gemini-3.5-flash-lite` | `gemini-helium` / `NOT_ATTEMPTED` |
| **HTTP / SDK Status** | `ok` (HTTP 200) | `NOT_ATTEMPTED_PREFLIGHT_STOPPED` |
| **Latency (s)** | `4.0543` | N/A |
| **Finish Reason** | `FinishReason.STOP` | N/A |
| **Input Tokens** | `1,043` | N/A |
| **Thinking Tokens** | `null` (unknown/not returned; not zero) | N/A |
| **Candidate Output Tokens** | `676` | N/A |
| **Total Reported Tokens** | `1,719` | N/A |
| **Candidate Text / JSON / Schema** | Yes / Valid JSON / All 10 fields valid | N/A |
| **4-Layer Validator Result** | `valid = False` (3 flags — see audit below) | N/A |
| **Deterministic Fallback Required** | Yes (under current strict validator) | N/A |

---

## 3. Technical Review & Validator Audit (`case_9b7c55a9`)

### `gemini-3.5-flash-lite` Output (Raw, Preserved Atomically)
- **Summary:** `"The system evaluated a screw sample using model D_RELIABILITY_BALANCED, yielding an anomaly score of 4.506934 [anomaly_score] via max_over_448x448_4scale_fused_map_no_threshold_pass_fail [score_rule]. Pass/fail status, defect type, and ground-truth accuracy are unavailable."`
- **Localization:** `"The strongest region was located using connected_component_of_pixels_ge_0.85_max_containing_peak [strongest_region_orig_coords] with a bounding box at [722, 759, 759, 799], a peak coordinate at [735, 782], and an area fraction above 85 percent of 0.00263 [strongest_region_orig_coords]."`
- **CNN / Transformer:** `"Scale 2 branch CNN evidence shows a peak of 5.2058 and a mean of 0.979674 [scale2_branch_evidence]."` / `"Scale 2 branch Transformer evidence shows a peak of 7.688642 and a mean of 0.996494 [scale2_branch_evidence]."`
- **Adaptive Fusion:** `"Gate weights summary indicates alpha_in_predicted_region_mean is 0.990293, alpha_rest_of_image_mean is 0.70276, and alpha_global_mean is 0.703189, where alpha convention is 1.0=CNN_at_scale2, 0.0=Swin_at_scale2 [gate_weights_summary]."`
- **Interventions:** `"Additional pass interventions (requiring extra passes) show score deltas such as score_delta_mean_minus_model of 0.165933, score_delta_shuffled_minus_model of 0.172531, score_delta_b1_swin_minus_model of 0.327878, and score_delta_fixed0010_cnn_minus_model of -0.003389 [additional_pass_interventions]."`
- **Uncertainty / Action:** `"Scores and distances do not represent confidence, probability, or proof of correctness, and no threshold has been applied."` / `"Conduct a manual review of the specified bounding box region."`

### Why the Validator Triggered the Stop Rule (3 False-Positive Regex Flags)
1. `Layer2: Ungrounded number: 85.0`: `gemini-3.5-flash-lite` wrote `"above 85 percent"`, accurately translating `0.85` from `strongest_region_orig_coords.rule` (`connected_component_of_pixels_ge_0.85_max_containing_peak`), which `_collect_allowed_numbers` did not extract from the rule string.
2. `Layer3: Treated raw metric as confidence/probability: 'confidence'` and `'probability'`: `gemini-3.5-flash-lite` explicitly **negated** them (`"Scores and distances do not represent confidence, probability, or proof of correctness"`).

**Technical Assessment:** `gemini-3.5-flash-lite` committed **`0` actual unsupported claims**, accurately localized the box/peak, correctly interpreted CNN vs Swin distances and `alpha` convention, clearly separated `additional_pass_interventions`, avoided inventing defect types/causes, and communicated uncertainty appropriately. However, under the frozen validator (`VALIDATOR_VERSION = phase7b1_4layer_v1`), `valid=False` triggered the locked preflight stop rule.

---

## 4. Descriptive Comparison Against Phase 7B.1

- **`MINIMAL` thinking & `2048` budget:** `gemini-3.5-flash-lite` completed cleanly with `FinishReason.STOP` in `4.0543s` (`1,043` input + `676` output tokens, `0` `MAX_TOKENS` truncation), whereas Phase 7B.1 (`HIGH` / `1024`) suffered `6/16` `MAX_TOKENS` truncations and `10/16` `503`/timeouts.
- **Adequacy & Limitations:** On this single preflight case, `gemini-3.5-flash-lite` is fast and faithful, though its prose echoes raw snake_case field names (`connected_component_of_pixels_ge_0.85_max_containing_peak`) and tripped our strict regex/substring validator. One case is descriptive only and does not establish general superiority.

---

## 5. Next Decision Gate
Stopped for human approval. To continue, we would either:
- (a) Accept a versioned validator update (allowing `0.85`/`85%` from `rule` strings and negated disclaimers `"do not represent confidence/probability"`) and authorize completing preflight on `gemini-helium` (`case_9b7c55a9`), OR
- (b) Retain `deterministic_local` (`8/8` valid offline) without further external calls.

