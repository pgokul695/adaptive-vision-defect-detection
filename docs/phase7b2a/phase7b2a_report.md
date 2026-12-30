# Phase 7B.2A — Offline Grounding Validator Audit, Versioned Correction & Proposed Addendum

**Scope:** Offline analysis, versioned validator implementation, and testing only (`0` Gemini requests, `0` retries, `0` Stage 2 execution). All original Phase 7B.2 locks, raw responses, and ledger remain untouched.

---

## 1. Original Experiment Preservation & Runner-Edit Reconciliation

- **Preserved Artifact SHA-256 Hashes:**
  - `docs/phase7b2/phase7b2_protocol_lock.json`: `ae88e187c70b4c11106263fa46e3836ae7d5549ea79bb6cc7e3d42a5baea1133`
  - `docs/phase7b2/phase7b2_protocol.yaml`: `22c4324622246f078bab0f822a1ed9e65d085c62219b859a4c271592a426ad33`
  - `docs/phase7b2/sanitized_inputs.json`: `b2e3f6cc238c453bf4d61e867235c6f9396be04977cff30fa9b0a71449257d42`
  - `runs/phase7b2/raw_responses/gemini-3.5-flash-lite/case_9b7c55a9.json`: `89b370d3079e8fb12e6a593bcd7e851e1d67600ffd05e866e321e2ddbc65b3e3`
  - `docs/phase7b2/preflight_grounding_audit.json`: `326a574d5ae2e06dcbc4e18f6e762056cd167dbeadd1785bf7ddbdce6cc88e38`
  - `runs/phase7b2/attempt_ledger.json`: `a19fc346d2fe0735ff673869d910d7bef59762f9e8bd582f6912c70c8249df4b`
- **Runner-Edit Reconciliation:** `model/stage2/phase7b2_runner.py` is untracked in Git (`?? model/stage2/phase7b2_runner.py`), so no `git diff` exists for the edit made between lock verification and Stage 1 preflight. That edit added `preflight_aborted = True` to break out of the outer model loop immediately when the first preflight model fails, plus atomic writes to `runs/phase7b2/validated_responses/<mid>/<cid>.json`. It did **not** change the request payload, retry policy (`attempts=1`), budget (`16` max), or ledger semantics.
- **Ledger Semantics:** Ledger state `"ok"` records transport/API completion only and cannot by itself satisfy `check_preflight_passed()`, which independently verifies `status == "ok"`, normal `finish_reason` (no `MAX_TOKENS`), and `valid == True`.

---

## 2. Adjudication of the Three Disputed Flags (`case_9b7c55a9`)

**Sanitized Evidence (`case_9b7c55a9`):**
- `strongest_region_orig_coords`: `rule = "connected_component_of_pixels_ge_0.85_max_containing_peak"`, `bbox_xyxy = [722, 759, 759, 799]`, `peak_xy = [735, 782]`, `area_frac_above_85pct = 0.00263`.

| Disputed Flag (`v1`) | Exact Generated Sentence | Adjudication under `v2` (`phase7b2a_4layer_v2`) |
| :--- | :--- | :--- |
| `Layer2: Ungrounded number: 85.0` | `"The strongest region was located using connected_component_of_pixels_ge_0.85_max_containing_peak [strongest_region_orig_coords] with a bounding box at [722, 759, 759, 799], a peak coordinate at [735, 782], and an area fraction above 85 percent of 0.00263 [strongest_region_orig_coords]."` | **Still rejected (Boundary Mismatch + Ambiguity):** Although `0.85` / `85%` are numerically equivalent, the rule specifies `ge_0.85_max` (`>= 85%` of the peak score), whereas the sentence states `"above 85 percent"` (`>`) and omits `"of the peak score"`. |
| `Layer3: ... 'confidence'` | `"Scores and distances do not represent confidence, probability, or proof of correctness, and no threshold has been applied."` | **Cleared (Valid Negated Disclaimer):** Clause-level check confirms `'confidence'` is explicitly negated (`"do not represent confidence"`). |
| `Layer3: ... 'probability'` | (Same sentence above) | **Cleared (Valid Negated Disclaimer):** Clause-level check confirms `'probability'` is explicitly negated (`"do not represent ... probability"`). |

---

## 3. Post-Hoc Re-Evaluation (`v1` vs `v2`)

*(Post-hoc assessment because the Flash-Lite output was already inspected; original Phase 7B.2 preflight decision remains `FAILED / STOPPED`.)*

| Arm | Case | `v1` (`phase7b1_4layer_v1`) | `v2` (`phase7b2a_4layer_v2`) | Summary |
| :--- | :--- | :---: | :---: | :--- |
| `T0_DETERMINISTIC` | All 8 cases | `8/8` valid (`0` errors) | `8/8` valid (`0` errors) | Unchanged |
| `T1_GEMINI_FLASH_LITE` | `case_9b7c55a9` | `False` (`3` errors) | `False` (`2` errors: boundary mismatch + `85.0`) | Disclaimers cleared; `above 85 percent` still rejected |

---

## 4. Execution-Block & Regression Test Verification

- **Ledger:** `1` attempted (`gemini-3.5-flash-lite::case_9b7c55a9`), `15` remaining (`7` Flash-Lite, `8` Helium).
- **Mocked Execution-Block Verification (`tests/test_phase7b2a_validator.py`):** Confirmed `case_9b7c55a9` cannot be repeated, `gemini-helium` remains unattempted (`0` calls), Stage 2 (`remaining`) raises `PREFLIGHT_STOP_RULE`, restarting preserves the `16`-attempt cap, and `0` retries occur.
- **Full Regression Suite (Phase 7A–7B.2A):** `PYTHONPATH=. pytest tests/test_phase7a_xai.py tests/test_phase7b_xai.py tests/test_phase7b1_multimodel_xai.py tests/test_phase7b2_low_reasoning.py tests/test_phase7b2a_validator.py -q` → **`14 passed in 2.60s`**.

---

## 5. Proposed Execution Addendum (For Review Only)

Because `T1_GEMINI_FLASH_LITE` still fails `v2` on `case_9b7c55a9` (`"above 85 percent"` boundary mismatch), **Stage 2 remains blocked** and **no automatic Helium preflight is authorized**. If you wish to evaluate `gemini-helium` (`MINIMAL` / `2048`) independently on `case_9b7c55a9` (`1` of the `8` unused Helium attempts) as a **diagnostic single-model preflight** under `v2`, that requires a separate explicit authorization and versioned execution addendum, without re-running Flash-Lite on `case_9b7c55a9` or unlocking Stage 2.

