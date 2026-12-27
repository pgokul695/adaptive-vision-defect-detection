# Phase 3F.2B Completion Addendum — Full 7-Run AD2 Matrix, Calibration & Final Evaluation Lock

## 1. Seed 42 Failure & Runner-Edit Reconciliation
- **Original Run**: `A3_FIXED_FUSION_seed42` completed `4,275` updates (`6,332.85s`, `done.json` written). `A0_CNN_ONLY_seed42` also completed `4,275` updates and saved `checkpoints/last.pt` (`5,958.3s`, `resumed=False`), then exited with `KeyError: 'vit_backbone.model.patch_embed.proj.weight'` inside `_check_frozen_backbone_invariance` because `ref_sd` came from `A3`.
- **Runner Fix**: Added `and k in last_sd` to `_check_frozen_backbone_invariance` (post-training check only; zero impact on training, data order, augmentation, or checkpoint selection).
- **Seed 42 Input Parity**: No contemporaneous per-microbatch input/mask fingerprints were recorded during the `seed=42` runs (`witness=None`). Therefore, `seed=42` input parity is marked **`UNVERIFIED`** (evidence-only omission; both runs satisfy `4,275` updates, `0` skipped steps, `0.0` frozen BN diff).

## 2. Seeds 123 & 456 Execution & Rolling Input Verification
- Added RNG-neutral `on_microbatch_fn` hook to `model/stage2/trainer.py` recording cumulative SHA-256 hashes over ordered `sample_id`s, transformed input tensors, and synthetic masks across all `8,535` microbatches (including the final 4-image microbatch) at every epoch boundary (`1..15`).
- **`seed=123`**: `A3` (`6,606.5s`, `4,275` updates) and `A0` (`6,015.2s`, `4,275` updates) — **100% matched** (`ids=f4649cce495f`, `imgs=e035244947fc`, `masks=f7364a68b080`).
- **`seed=456`**: `A3` (`6,331.3s`, `4,275` updates) and `A0` (`5,787.7s`, `4,275` updates) — **100% matched** (`ids=7e6ceae2df77`, `imgs=e3d00ffe96ed`, `masks=c03ecc3181e6`).
- **Total Wall-Clock Time (Seeds 123 + 456)**: `6h52m30s` (within the 8-hour additional cap); `0` resumed runs, `0` skipped updates, `0.0` frozen backbone/BN diff.

## 3. Complete 7-Run Calibration & Immutability (`docs/phase3f2b/calibration_summary_all7.csv`)
- Verified exact threshold parity (`atol < 1e-12`) on `P0`, `A3_seed42`, and `A0_seed42` from `calibration_scores_completed.json` (`302` IDs each).
- Calibrated `A3_seed123`, `A0_seed123`, `A3_seed456`, and `A0_seed456` on the exact same `302` `ad2_calib_nominal` normals (`validation/good`), saved to `docs/phase3f2b/calibration_scores_all7.json`.
- Verified SHA-256 hashes of all 8 banks and all 6 `last.pt` checkpoints were **unchanged** before and after calibration.

## 4. Bounded Evaluator Capacity & Storage Budget (`docs/phase3f2b/evaluator_capacity_audit.json`)
- Verified `abs_diff == 0.0` vs `compute_reference_aupro` on constant (`0.0250`) and tightly clustered (`0.3045`) scores.
- Native `2448×2048` clustered `N=10` test: `5.81s`, `4,374.8 MB` peak RSS, `382.5 MB` temp disk. Note: when >95% of pixels share an identical score, a single dominant bucket holds `~N × 8 bytes/px` in RAM; single-category AD2 evaluation (`~40–150` images) fits within `20 GiB` available host RAM (`~2–7 GB` RSS).
- **Disk Budget**: Retained `runs/phase3f2b/` actual size `8.642 GB`; estimated `1.75 GB` for 7-run `224×224` compressed predictions + `4.5 GB` peak category scratch = `6.25 GB` peak additional needed, with **`17 GB` free** on disk.

## 5. Final Evaluation Lock & Readiness Table (`docs/phase3f2b/phase3f2_final_eval_lock.json`)
| Run | Input Pairing | Checkpoint Integrity | Calibration (302 Normals) |
|---|---|---|---|
| `P0_PATCH_NN` (8 banks) | `VERIFIED` (deterministic `PCG64` indices & hashes) | `VERIFIED` (8 bank SHA-256s) | `VERIFIED` |
| `A3_FIXED_FUSION_seed42` | `UNVERIFIED` (no contemporaneous witness) | `VERIFIED` (`4,275` updates, `0.0` BN diff) | `VERIFIED` |
| `A0_CNN_ONLY_seed42` | `UNVERIFIED` (no contemporaneous witness) | `VERIFIED` (`4,275` updates, `0.0` BN diff) | `VERIFIED` |
| `A3_FIXED_FUSION_seed123` | `VERIFIED` (`8,535` microbatches matched) | `VERIFIED` (`4,275` updates, `0.0` BN diff) | `VERIFIED` |
| `A0_CNN_ONLY_seed123` | `VERIFIED` (`8,535` microbatches matched) | `VERIFIED` (`4,275` updates, `0.0` BN diff) | `VERIFIED` |
| `A3_FIXED_FUSION_seed456` | `VERIFIED` (`8,535` microbatches matched) | `VERIFIED` (`4,275` updates, `0.0` BN diff) | `VERIFIED` |
| `A0_CNN_ONLY_seed456` | `VERIFIED` (`8,535` microbatches matched) | `VERIFIED` (`4,275` updates, `0.0` BN diff) | `VERIFIED` |

- **Limitation Impact**: `seed=42`'s unverified input pairing is an evidence-only omission (`seeds 123` and `456` independently confirmed 100% deterministic pairing under the identical `TrainConfig` / `make_dataloader` recipe), so it does not invalidate the planned 3-seed comparison, though `seed=42` input pairing is transparently reported as `UNVERIFIED`.
- **AD2 Test Exposure**: Zero AD2 `test_public`, `test_private`, or `test_private_mixed` access occurred. Ready for Phase 3F.2C (`test_public` evaluation) upon approval.

