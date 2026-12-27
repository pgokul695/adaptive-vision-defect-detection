# Phase 3F.2C-R — Memory Failure Diagnosis, Bounded-Memory Recovery, and Evaluation Continuation

## 1. Failure Diagnosis (Evidence-Based)

- **Failure Type:** Linux host OOM kill (`exit code 137`, `SIGKILL`) during the pre-evaluation clustered-score stress fixture (`N=25` images at `2448×2048`).
- **Kernel Evidence (`journalctl -k`):**
  `Dec 27 10:25:47 kernel: Out of memory: Killed process 2174167 (python3) total-vm:37277284kB, anon-rss:26584636kB` (`25.35 GiB` anonymous RSS on a 32 GiB physical RAM host).
- **Root Cause (`aupro_bounded.py` v1.2.0):**
  The 64-bucket histogram sort loaded an entire score bucket into host RAM before sorting. When pixels clustered in one dominant bucket (e.g. `125.3M` pixels at `N=25` `2448×2048`), loading the bucket + `np.argsort` + recursive sub-partitioning exceeded 25 GiB RSS and triggered the kernel OOM killer.
- **Filesystem Check:**
  Verified `/tmp` and workspace `.` both reside on `/dev/nvme0n1p5` (`ext4`, **not** `tmpfs`). Nevertheless, `runs/phase3f2c/tmp_scratch` on the workspace `ext4` volume was explicitly configured as the scratch directory (`temp_root`) to guarantee disk-backed storage.
- **Prior Exposure:**
  Zero AD2 `test_public`, `test_private`, or `test_private_mixed` images/masks were accessed before the OOM fix was implemented and verified.

## 2. Bounded-Memory Recovery Implementation

1. **`model/stage2/aupro_bounded.py` (v2.0.0):**
   - Replaced the bucketed sort with **true `O(1)`-RAM external k-way merge sort**:
     - `RUN_CAP_PIXELS = 4_000_000` (~32 MB per sorted run)
     - `MERGE_CHUNK_PIXELS = 262_144` (~2 MB per merge stream buffer)
     - `MAX_MERGE_FANIN = 16`
   - Preserves exact category-wide negative counts, equal per-region weighting (`1 / (R * area(r))`), 4-connectivity, atomic cross-chunk tie grouping (including a constant-score fast path), exact `AU-PRO@0.05`, and exact `Pixel AP` (`sklearn.metrics.average_precision_score` semantics) in a single merged pass.
2. **`model/stage2/phase3f2c_eval_public.py`:**
   - Enforces serial execution (`one model -> one category -> one metric pass`), `MemAvailable >= 6.0 GiB` and `free_disk >= 5.0 GiB` pre-category guards, atomic per-category score caches (`runs/phase3f2c/scores/{run_key}_{category}.json`), and non-tmpfs scratch (`runs/phase3f2c/tmp_scratch`).
   - Also fixed `invert_map_to_original` (`clip_0_1=False` option in `model/data/transforms.py`) after verifying that `clip_0_1=True` was clamping `P0_PATCH_NN` distance maps (`> 1.0`) to `1.0` during native-resolution upsampling (while leaving `A0`/`A3` sigmoid maps in `[0, 1]` unchanged).

## 3. Before / After Resource & Parity Measurements

From `docs/phase3f2cr/stress_test_report.json`:

| Fixture / Check | Before (v1.2.0) | After (v2.0.0) | Parity / Notes |
| --- | --- | --- | --- |
| `parity_constant` | — | — | `aupro_diff = 1.73e-17`, `ap_diff = 0.0` |
| `parity_clustered_ties` | — | — | `aupro_diff = 0.0`, `ap_diff = 0.0` |
| `parity_random` | — | — | `aupro_diff = 0.0`, `ap_diff = 0.0` |
| `2448x2048_n10_clustered` | 4,370 MB RSS (Phase 3F.2B) | **1,152.6 MB** RSS, `1.11 s`, `382.5 MB` temp | `aupro = 1.0`, `pixel_ap = 1.0` |
| `2448x2048_n25_clustered` | **25,350 MB RSS -> OOM Kill (137)** | **1,179.2 MB** RSS, `2.57 s`, `956.2 MB` temp | `aupro = 1.0`, `pixel_ap = 1.0` |
| `2448x2048_n40_clustered` | Would OOM | **1,179.2 MB** RSS, `4.15 s`, `1,530.0 MB` temp | Constant RSS across `N=25 -> 40` |
| `4224x1056_n25_clustered` | Would OOM | **1,179.2 MB** RSS, `2.30 s`, `850.8 MB` temp | `aupro = 1.0`, `pixel_ap = 1.0` |
| `2448x2048_n10_random` | — | **1,385.5 MB** RSS, `11.10 s`, `382.5 MB` temp | `aupro = 0.021288`, `pixel_ap = 4e-5` |

During full MVTec AD2 `test_public` native-resolution evaluation (1,084 images × 7 runs = 7,588 native-resolution maps up to `2448×2048`):
- **Measured peak host RSS:** `5,823.07 MB` (`5.69 GiB`, well under the `12 GiB` cap).
- **Measured peak temp scratch:** `5,967.0 MB` (`5.83 GiB`, cleaned up after each category).

