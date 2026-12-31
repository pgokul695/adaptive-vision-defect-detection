# Phase 8K Step B Execution Addendum (Option B)

**Protocol Reference:** [phase8k_visa_protocol_v2.yaml](file:///home/gokul-p/Project/Main%20Project/docs/phase8k/phase8k_visa_protocol_v2.yaml) (`SHA-256: 98dd373fdea206726f698a1c8053a9fd2ca79d0e770fbac90c64c533756042f0`).

## 1. Step A Code Revision & Gate Signature Provenance
- When `phase8k_visa_protocol_v2_lock.json` was first written, `phase8k_fit_step_a.py` passed `gate(x6)` to `Scale0SpatialGate.forward`.
- All 12 category feature caches (`banks.npz`, `n2_params.npz`, `train_streams.npz`, `calib_maps.npz`, `cat_cache_done.json`) were generated before `train_option_b_heads` ran.
- `train_option_b_heads` immediately raised `TypeError: Scale0SpatialGate.forward() missing 4 required positional arguments: 'd0', 's1', 's2', and 's3'`.
- `phase8k_fit_step_a.py` was updated to `gate(c0, d0, s1, s2, s3)` (`SHA-256: f0f3375fe2a4...`) and resumed; all 12 existing category caches were unaffected and verified `MATCH=True`.
- `Scale0SpatialGate` (`model/stage2/phase8h_train_and_eval.py`) constructs `[log1p(c0), log1p(d0), c0 - d0, upsample(log1p(s1)), upsample(log1p(s2)), upsample(log1p(s3))]` at `112x112`, outputs `alpha = sigmoid(...)` where `alpha -> 1` selects CNN (`c0`) and `1 - alpha` selects DINO `b3` (`d0`), and assembles `0.25 * (s0 + s1 + s2 + s3)` at `448x448` via bilinear interpolation.

## 2. Frozen Step B Entry Points & Isolation
1. **Staging (`model/stage2/phase8k_stage_test.py`):** Extracts ONLY the `2,162` official `test` images from `VisA_20220922.tar` into `runs/phase8k/step_b_staged/{cat}/{opaque_id}{ext}` (`PCG64(9991)` opaque IDs). Zero masks extracted or decoded. Private key (`runs/phase8k/step_b_private/private_test_key.json`) kept outside the prediction process.
2. **Prediction (`model/stage2/phase8k_predict_step_b.py`):** Isolated from `VisA_20220922.tar`, `1cls.csv`, and `private_test_key.json`. Runs `--preflight-calib` (708 calibration normals × 4 arms = 2,832 scores, tolerance `1e-5`) and `--predict-test` (all 4 arms: `G3_J3`, `LEARNED_PRODUCT`, `ADAPTIVE_SPATIAL`, `ADAPTIVE_SHUFFLED`), saving lossless `float32` `448x448` maps (`np.savez_compressed`), image scores, and frozen decisions (`strict >`), hashed in `docs/phase8k/step_b_prediction_seal.json`.
3. **Scoring (`model/stage2/phase8k_score_step_b.py`):** Verifies `step_b_prediction_seal.json` and Step A integrity BEFORE opening `private_test_key.json` or `VisA_20220922.tar` masks. Binarizes all nonzero raw mask pixels (`> 0`) as anomalous, constructs zero masks for normals, verifies native `(H, W)` geometry, and runs `phase8b2_bounded_metrics.py` + `aupro_bounded.py` with disk-backed scratch (`runs/phase8k/step_b_scratch/`, never `/dev/shm`).

## 3. Seeds, Resume Rules, Storage & Resource Limits
- **Shuffled Gate Seed:** `int(sha256(sample_id)[:8], 16) ^ 8842` with `PCG64` on `(112, 112)` (`sample_id` for calib replay; `opaque_id` for staged test images).
- **Resume Rule:** Skip a category only when all 4 arm `.npz` and `_meta.json` shards exist, `npz_sha256` matches, and `sample_ids` match the manifest order.
- **Resource Limits:** 1 product & 1 GPU worker at a time; RSS target `<= 6 GiB`, hard stop `8 GiB`; `MemAvailable >= 6 GiB`; free disk `>= 15 GiB`.
- **Storage Projection:** `2,162 × 4 × 448 × 448 × 4` bytes = `6.92 GiB` uncompressed (`~2.5–3.5 GiB` lossless compressed `.npz`) + `< 1 GiB` bounded native scratch against `~70.6 GiB` currently free.

