# Phase 8K Step B Execution Addendum v2 (Binding Recovered FP32 Banks)

**Status:** Execution binding prepared; **Step B remains CLOSED** pending explicit approval.
**Preserved Locks:** [step_b_execution_lock.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8k/step_b_execution_lock.json) and [step_a_thresholds_lock.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8k/step_a_thresholds_lock.json) remain untouched.

## 1. Bound Artifact Paths for Future Step B Prediction
When Step B is authorized, `model/stage2/phase8k_predict_step_b.py --predict-test --banks-dir runs/phase8k/step_a1_fp32_banks` will load:
- **Recovered FP32 Banks:** `runs/phase8k/step_a1_fp32_banks/{cat}/banks_fp32.npz` (verified `src` & FP16 round-trip parity and `0.00e+00` calibration replay parity across all 12 products).
- **Unchanged Step A N2 Normalizers:** `runs/phase8k/step_a_cache/{cat}/n2_params.npz`
- **Unchanged Step A Option B Heads:** `runs/phase8k/step_a_cache/option_b_heads.pt` (`SHA-256: eab279de95a6cb12dfc15348fdfa878ea3c6e5217b08c337f8fd53c7f7dd4872`)
- **Unchanged Step A Thresholds:** `docs/phase8k/step_a_thresholds_lock.json`
- **Archived FP16 Banks (preserved untouched, not loaded for Step B):** `runs/phase8k/step_a_cache/{cat}/banks.npz`

