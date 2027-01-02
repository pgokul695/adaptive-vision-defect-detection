# Reproducibility & Verification Guide

Every benchmark claim in DefectLens is backed by frozen YAML protocols, SHA-256 lockfiles, and automated pytest verification suites preserved under `docs/phase*` and `tests/`.

---

## 1. Authoritative Verification Records

- **Consolidated Verified Results:** [VERIFIED_RESULTS.json](phase10a_master_base/VERIFIED_RESULTS.json)
- **Master Knowledge Base Index:** [phase10a_master_base/README.md](phase10a_master_base/README.md)
- **Phase 8T Provenance Note:** Three authored Phase 8T files differ from the historical `8T` lock and could not be recovered bitwise; this limitation is documented in `Phase 8V/8W` and preserved without rewriting history.

---

## 2. Core Regression & Parity Suites

Run the verified `S0_58`, `Phase 9B` XAI, and isolated `v3` API test suites:

```bash
python -m pytest \
  backend/tests/test_predict_v3_isolated.py \
  tests/test_phase9b_explainer.py \
  tests/test_phase9a2_replay.py \
  tests/test_phase9a1_recovery.py \
  tests/test_phase9a_s0_58_adapter.py \
  backend/tests/test_real_inference_pipeline.py \
  -q
```

### What These Tests Verify

- **`test_phase9a_s0_58_adapter.py` & `test_phase9a1_recovery.py`:** `S058Adapter` FP32 bank loading, `N2` standardization, `S1` top-1% (`k=2,008`) pooling, and rank-58-of-59 strict `>` threshold parity.
- **`test_phase9a2_replay.py`:** Frozen single-image replay parity across the `14` eligible MVTec AD products (`1,683` sources).
- **`test_phase9b_explainer.py`:** Deterministic explanation schema, numeric grounding, spatial top-2008 attribution, and contract validation.
- **`test_predict_v3_isolated.py`:** `POST /v3/predict` auth, upload bounds, bounded queue (`1` active + `2` waiting), cancellation safety, and credit-safe error handling.

---

## 3. Protocol Lock Verification

Locked protocols across Phases 7–9 store SHA-256 hashes of inputs, thresholds, and code artifacts (for example `docs/phase9a2/`, `docs/phase9b/`, `docs/phase9d/`). Do **not** edit files inside `docs/phase1/` through `docs/phase10a_master_base/`, as doing so would invalidate historical audit provenance.
