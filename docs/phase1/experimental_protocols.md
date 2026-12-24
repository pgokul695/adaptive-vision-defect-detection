# Phase 1 — Experimental Protocols & Leakage Prevention

## Protocol Definitions (`model/data/protocols.py`)

| Protocol | ID | Purpose | Permitted Train / Val / Calib Data | Final Evaluation |
| :--- | :--- | :--- | :--- | :--- |
| **Legacy Pilot** | `P0_LEGACY` | Historical `bottle` baseline preservation | Legacy splits (`bottle_real_anomaly_split.json`, `test/good`) | `benchmark` (13 anomalies; known overlap) |
| **Strict One-Class** | `P1_ONE_CLASS` | Standard unsupervised/one-class AD | Official `train/good` (+ AD2 `validation/good`) + synthetic anomalies only | Complete untouched official `test` / `test_public` (`test_final`) |
| **Few-Shot Supervised** | `P2_FEW_SHOT` | Custom limited real-anomaly adaptation | `train_nominal` + `adapt_anomaly` ($K \in \{1,3,5,10\}$ per defect); `val_*` / `calib_*` disjoint; **never `test/good`** | Remaining `test_final` (not comparable to P1) |
| **Defect Subclassification** | `P3_SUBCLASSIFICATION` | Multi-class defect type classification | Stratified group-aware `train_defect` / `val_defect` | Disjoint `test_final` |
| **Cross-Category & SKU** | `P4_CROSS_CATEGORY` | Zero-shot & few-shot ($K \in \{1,5,10,20\}$) unseen SKU | Strictly disjoint `seen_*`, `dev_*`, `eval_*` categories | Held-out `eval_query` |

---

## Programmatic Leakage Prevention (`model/data/leakage.py`)

`LeakageAuditor.assert_clean(manifest, expected_protocol)` fails closed (`LeakageError`) before training, fine-tuning, calibration, or evaluation if any of the following fail:
1. No `sample_id` overlap across splits.
2. No `source_image_id` overlap across splits.
3. No `group_id` overlap across splits (when `require_group_isolation=True`).
4. No identical `image_sha256` content hashes across splits.
5. In `P1_ONE_CLASS`: no non-normal or official `test` samples in `train_nominal`, `val_nominal`, or `calib_nominal`.
6. In `P1`–`P4`: no official `test/good` samples in `train_*`, `val_*`, `calib_*`, or `adapt_*`.
7. In `P4_CROSS_CATEGORY`: strict category disjointness across `seen`, `dev`, and `eval`.
8. No `test_final` samples in `reasoning_sample_ids`.

---

## Corrected Phase 0 Leakage Pathways
1. **Validation augmentation bug**: `get_pretraining_pools()` in `model/data/datasets.py` now sets `light_aug=False` for `val_pool`.
2. **Test/good in fine-tuning**: `model/finetune.py` under `P2_FEW_SHOT` uses `train_nominal` + `adapt_anomaly` and blocks `test/good`.
3. **Benchmark in threshold calibration**: `model/calibrate_threshold.py` under `P1_ONE_CLASS` calibrates strictly on `calib_nominal` via target FPR quantile (and `calib_anomaly` in `P2_FEW_SHOT`), never touching `test_final`.
4. **Independent output namespaces**: Clean protocols write to `runs/<protocol>/<category>_<hash>/`, preserving legacy `model/checkpoints/` untouched.

