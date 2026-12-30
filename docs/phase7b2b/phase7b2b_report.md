# Phase 7B.2B — Offline Evidence Semantics Audit & Helium Diagnostic Prep

**Status:** Offline audit complete (`0` Gemini calls, `0` retries, `0` Stage 2 execution).

---

## 1. Traced Evidence Calculations (`model/stage2/phase7a_build.py:_strongest_region`)

- **Anomaly map & resolution:** `map448_D_RELIABILITY_BALANCED` from `runs/phase6j/maps/primary_2026/{cat}_maps.npz` (`448×448`), bilinearly resized (`cv2.resize(..., (ow, oh), interpolation=cv2.INTER_LINEAR).astype(np.float32)`) to the original image resolution (`1024×1024` for `screw`, `cable`, `grid`, `wood`; `1000×1000` for `capsule`).
- **Cutoff operator:** **`>= 0.85 * vmax`** (`mask_hi = (map_nat >= 0.85 * vmax).astype(np.uint8)`), **not** `>`. (Note: the field name `area_frac_above_85pct` says `above_85pct` despite using `>=`.)
- **Connected component vs whole-image fraction:**
  - `bbox_xyxy` is computed from **only** the connected component containing `peak_xy` (`cv2.connectedComponents(mask_hi)`).
  - `area_frac_above_85pct` (`round(float(mask_hi.mean()), 5)`) counts **all qualifying pixels across the entire image** divided by `oh * ow` (`1,048,576` for `1024×1024`; `1,000,000` for `1000×1000`), **not** just the peak connected component.
- **`case_9b7c55a9` (`mvtec_ad1:screw:train/good/310.png`) Reproduction:** Reproduced identically from `runs/phase6j/maps/primary_2026/screw_maps.npz`: `2,761 / 1,048,576 = 0.00263309...` → rounded to `0.00263` (`exact_eq_px = 0`). All `8/8` sanitized cases reproduced identically (`exact_eq_px = 0` on all 8).
- **Synthetic Fixture (`tests/test_phase7b2b_semantics.py`):** Verified on a `10×10` fixture with pixels exactly at `0.85 * vmax` and a second disconnected high-scoring region (`bbox_xyxy = [2, 2, 3, 2]` peak-only with exact `>=` cutoff; `area_frac_above_85pct = 0.04` across all 4 pixels).

---

## 2. Reassessment of Original Flash-Lite Wording (`case_9b7c55a9`)

1. **`"and an area fraction above 85 percent of 0.00263 [strongest_region_orig_coords]."`**
   - **Ambiguous & boundary-mismatched:** Echoes the `area_frac_above_85pct` field name (`above 85 percent`) rather than the `>= 0.85 * map.max()` localization rule, omits `"of the peak score"`, and does not clarify that `0.00263` is whole-image while `bbox_xyxy` is peak-component-only.
2. **`"Scores and distances do not represent confidence, probability, or proof of correctness, and no threshold has been applied."`**
   - **Valid negated disclaimer + supported decision-threshold statement:** `score_rule = "max_over_448x448_4scale_fused_map_no_threshold_pass_fail"` explicitly establishes that no **image-level pass/fail decision threshold** was applied (distinct from the `0.85 * map.max()` localization cutoff).
3. **Preserved Validator Outcomes (Grouped by Underlying Claim):**
   - **`v1` (`phase7b1_4layer_v1`):** `False` (`3` flags → `2` underlying claims: `85.0` localization wording + negated `confidence/probability`).
   - **`v2` (`phase7b2a_4layer_v2`):** `False` (`2` flags → `1` underlying claim: `above 85 percent` boundary mismatch + `85.0`).

---

## 3. Helium Diagnostic Dry-Run & Tests

- Prepared [helium_diagnostic_dry_run.json](file:///home/gokul-p/Project/Main%20Project/docs/phase7b2b/helium_diagnostic_dry_run.json) and [helium_diagnostic_addendum.md](file:///home/gokul-p/Project/Main%20Project/docs/phase7b2b/helium_diagnostic_addendum.md).
- Full offline regression suite (`tests/test_phase7a_xai.py` through `tests/test_phase7b2b_semantics.py`): verified below.


---

## 4. Approved Single-Request `gemini-helium` Diagnostic Result (`case_9b7c55a9`)

- **Status:** `transient_5xx` (`503 UNAVAILABLE`: `"This model is currently experiencing high demand. Spikes in demand are usually temporary. Please try again later."`)
- **Latency / Finish Reason / Usage:** `3.6268s` / `null` / `{}` (missing usage metadata, not zero)
- **Validator Scores:** `v1_valid = False`, `v2_valid = False` (`["transient_5xx"]`)
- **Ledger After:** `total_reserved = 2` (`gemini-3.5-flash-lite::case_9b7c55a9` + `gemini-helium::case_9b7c55a9`; `14` remaining: `7` Flash-Lite, `7` Helium)
- **Stage 2 Gate:** `stage2_preflight_passed = False` (Stage 2 remains strictly blocked).
- **Saved Artifact:** [helium_diagnostic_results.json](file:///home/gokul-p/Project/Main%20Project/docs/phase7b2b/helium_diagnostic_results.json)
