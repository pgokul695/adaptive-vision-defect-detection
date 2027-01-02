# Dataset & Evaluation Protocol Specification

DefectLens is evaluated across **MVTec AD** (development & full 14+1 category benchmark) and **VisA** (sealed external generalization benchmark) under strict **one-class nominal-only** calibration and source-disjoint split rules.

> **Historical Note:** An earlier draft of this document (Phase 0) listed MVTec AD2 as a planned benchmark and `bottle` as the sole target. MVTec AD2 private evaluation splits remain **unopened / reserved**, while the completed benchmark covers all **15 MVTec AD categories** (14 eligible + `toothbrush` reported separately) and all **12 VisA categories**.

---

## 1. MVTec Anomaly Detection (MVTec AD)

### 1.1 Category Partitions

- **`dev_5` (Exploratory Development Set — 5 categories, 599 test images = 437 defective + 162 normal):**
  - `screw`, `cable`, `grid`, `capsule`, `wood`
- **`additional_9` (Frozen `S0_58` Transfer Set — 9 categories, 1,084 test images = 791 defective + 293 normal):**
  - `bottle`, `carpet`, `hazelnut`, `leather`, `metal_nut`, `pill`, `tile`, `transistor`, `zipper`
- **`eligible_14` (Combined Standard `S0_58` Benchmark — 14 categories, 1,683 test images = 1,228 defective + 455 normal):**
  - All 14 categories above share an identical `calib_nominal` size of **`59` held-out normal images** per product and the rank-58-of-59 threshold rule.
- **`toothbrush` (Reported Separately — 42 test images = 30 defective + 12 normal):**
  - Official MVTec AD `toothbrush` has only `60` total training normals (`25` fit / `29` calibration / `6` validation), so it cannot use the standard `59`-normal `S0_58` calibration recipe and is evaluated separately under `S0_TOOTHBRUSH_ALT_29_25` (disabled in `v3` production).

### 1.2 Leak-Free Split Discipline

- **`train_nominal` (`rebuilt_fit`):** Used exclusively to construct FP32 memory banks and fit `N2` normal-only standardization statistics (with leave-one-source-out exclusion).
- **`calib_nominal`:** `59` held-out nominal images per eligible product, strictly disjoint from `train_nominal`, used solely to lock the rank-58-of-59 threshold.
- **`test_final`:** Untouched during bank fitting and calibration.

---

## 2. Visual Anomaly (VisA) External Benchmark

- **License & Source:** CC BY 4.0 (Amazon / AWS Open Data Registry).
- **Scale:** **12 categories**, **`2,162` test images** (`1,200` defective + `962` normal), **`708` calibration normals** (`59` per product).
- **Protocol (`Phase 8K`):** Sealed one-shot external evaluation of `G3_J3` (rank `57/59`) and three matched controls (`LEARNED_PRODUCT`, `ADAPTIVE_SPATIAL`, `ADAPTIVE_SHUFFLED`).

---

## 3. Environment Configuration

Dataset roots are machine-specific and never committed to git. Set them locally in `.env` when running full-dataset offline replay:

```bash
MVTEC_AD_ROOT=/path/to/mvtec_anomaly_detection
```
