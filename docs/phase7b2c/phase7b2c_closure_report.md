# Phase 7B.2C — Offline Pilot Closure & Hybrid Explanation Prototype

**Status:** Phase 7B.2 closed without reopening Stage 2 (`0` external calls; `14` unused attempts remain: `7` Flash-Lite, `7` Helium — unused budget is not execution approval). All historical locks, ledger, raw responses, and review kits remain unchanged.

---

## 1. Corrected Phase 7B.2 Pilot Table

| Arm | Model ID | Attempted | Completed / Generated | Grounding Result | Human Ratings | Notes |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- |
| `T0_DETERMINISTIC` | `deterministic_local` | 8 | 8 / 8 | `8/8` valid (`v1` & `v2`) | Pending | Never counted as Gemini output |
| `T1_GEMINI_FLASH_LITE` | `gemini-3.5-flash-lite` | 1 | 1 / 1 (`FinishReason.STOP`, `1,043` in / `676` out) | `0/1` valid (`v1`: 3 flags; `v2`: 2 flags on `above 85 percent` boundary) | N/A | Generated text, rejected by grounding |
| `T2_GEMINI_HELIUM_MINIMAL` | `gemini-helium` | 1 | 0 / 1 (`503 UNAVAILABLE`, `3.6268s`) | Unassessed (unavailable response, not grounding failure) | N/A | Parsing, schema, grounding, quality & tokens unassessed |

---

## 2. Test-Edit Audit (Post-Helium Diagnostic)

- **Why the first regression run failed:** `test_original_v1_preserved_and_execution_remains_blocked` (`tests/test_phase7b2a_validator.py`) and `test_helium_diagnostic_guarantees_and_stage2_still_blocked` (`tests/test_phase7b2b_semantics.py`) copied the live `runs/phase7b2/attempt_ledger.json` into `tmp_path` and hard-coded `assert total_reserved == 1`. After the approved Helium diagnostic ran, `runs/phase7b2/attempt_ledger.json` legitimately recorded `total_reserved == 2`, causing those two assertions to fail (`2 == 1`).
- **Were any assertions weakened?** No core safety assertions were weakened: `test_phase7b2a_validator.py` still asserts `prev_reserved >= 1`, `reserve("gemini-3.5-flash-lite", "case_9b7c55a9") is False`, `PREFLIGHT_STOP_RULE` blocks Stage 2, and `total_reserved` stays unchanged across restart; `test_phase7b2b_semantics.py` still asserts `reserve("gemini-3.5-flash-lite", PREFLIGHT_CASE_ID) is False`, `reserve("gemini-helium", ...)` increments by 1, and Stage 2 remains blocked. (Pre-edit test files were untracked in Git, so exact line diffs are documented from session edits.)

---

## 3. Evidence Semantics (`model/stage2/phase7a_build.py:_strongest_region`)

```python
mask_hi = (map_nat >= 0.85 * vmax).astype(np.uint8)
frac_hi = float(mask_hi.mean())
...
n_lbl, labels = cv2.connectedComponents(mask_hi)
peak_lbl = int(labels[py, px])
comp = (labels == peak_lbl) if peak_lbl > 0 else (mask_hi > 0)
```

- **Comparator & Reference:** `>= 0.85 * vmax` on the original-resolution `D_RELIABILITY_BALANCED` map (`1024×1024` or `1000×1000`).
- **Spatial Scope & Denominator:** `bbox_xyxy` covers **only** the connected component containing `peak_xy`; `area_frac_above_85pct` (`round(frac_hi, 5)`) counts **all** qualifying pixels across the entire image divided by `oh * ow` (despite the `above_85pct` name).
- **Decision Threshold vs Localization Cutoff:** `score_rule` (`max_over_448x448_4scale_fused_map_no_threshold_pass_fail`) and the absence of any `threshold`/`decision` field reflect that no image-level pass/fail decision threshold was applied at inference, distinct from the `>= 0.85 * vmax` localization cutoff.

---

## 4. Hybrid Prototype & Before/After Examples ([hybrid_explanations_8cases.json](file:///home/gokul-p/Project/Main%20Project/docs/phase7b2c/hybrid_explanations_8cases.json))

All 8 cases were rendered deterministically by local code (`HYBRID_LOCAL_DETERMINISTIC_NOT_GEMINI`, **not Gemini**), keeping technical rule IDs out of inspector-facing prose and labeling `E5_INTERVENTIONS` as additional inference passes.

- **Example 1 — Adaptive fusion shifted score substantially (`case_88307939`, `screw`):**
  - `T0`: `"Scale-2 gate weights (1.0=CNN, 0.0=Swin) averaged 0.2827 [alpha_in_predicted_region_mean] inside the predicted region versus 0.6991 [alpha_rest_of_image_mean] elsewhere... replacing the gate with its training-normal mean changed the raw score by -2.9889 (decreased)..."`
  - `Hybrid (Local)`: Plain-language bulleted facts `[E1_PRODUCT_SCORE]`–`[E6_UNCERTAINTY]` noting whole-image `0.025%` (`>= 85%` of peak), scale-2 scope, explicit non-causality (`"A higher gate weight does not by itself prove better detection"`), and separation from deployed `P0`.
- **Example 2 — Adaptive fusion was neutral (`case_43b7f1d1`, `grid`):**
  - Mean-gate delta `+0.0009`, shuffled-gate delta `-0.0023` (`[E5_INTERVENTIONS]` clearly marks minimal score impact without claiming correctness).

---

## 5. Offline Regression Verification

`PYTHONPATH=. pytest tests/test_phase7a_xai.py tests/test_phase7b_xai.py tests/test_phase7b1_multimodel_xai.py tests/test_phase7b2_low_reasoning.py tests/test_phase7b2a_validator.py tests/test_phase7b2b_semantics.py tests/test_phase7b2c_hybrid.py -q` → **`19 passed, 2 warnings in 3.31s`** (`0` network calls, historical lock `ae88e187...` and ledger `total_reserved = 2` unchanged).

