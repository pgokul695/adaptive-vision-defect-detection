# Phase 8K — VisA `1cls` Split & Source-Group Plan

1. **Scope:** All 12 VisA `1cls` categories (`pcb1..4`, `capsules`, `candles`, `macaroni1..2`, `cashew`, `chewinggum`, `fryum`, `pipe_fryum`).
2. **Calibration / Fit Partition (Official `train` split only):**
   - Sort official `train` normal images deterministically by `sha256(sample_id)`.
   - Reserve the first **`59`** distinct normal sources per product as `calib_nominal` (never used for bank construction, `N2` fitting, or synthetic gate training).
   - Use the remaining official `train` normal sources (`rebuilt_fit`) exclusively for `B_16384` bank construction, `N2` tail-rank fitting (with `source_img_idx != i`), and (if authorized) `Phase 8H` synthetic gate training.
   - Verify `set(calib_nominal) & set(rebuilt_fit) == empty` and `set(train_all) & set(test) == empty` before any feature extraction.
3. **Threshold Rule:** Apply `C1` split-conformal `p(x) = (1 + count(cal >= q)) / (59 + 1) <= 0.05`, equivalent to strict `>` on the **57th ascending** (`k = 57`, 3rd-highest) calibration score. Do not transplant AD1 banks or numeric thresholds to VisA.
4. **Routing & Claim Scope:** Use ground-truth product ID for bank routing. Describe this accurately as **transfer of a frozen procedure with target-product normal fitting**, not zero-shot detection, automatic routing, defect typing, or live dashboard validation.

