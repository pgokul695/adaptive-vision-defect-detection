# Phase 8H — Phase 8G Reconciliation Addendum

1. **Preservation of Phase 8G Screen:** `G2` failed the Phase 8G advancement screen (`+0.0165 < +0.02` macro retro recall @ 5% FPR over `G0`). Phase 8H is a separate exploratory test motivated by `G3` (`0.9176` macro retro recall @ 5% FPR, `0.7130` native per-image AP), not a retroactive pass for `G2`.
2. **G0 & G3 Verification:** Verified `G0` and `G3` per-image scores, `calib_nominal` thresholds, and `TP/FP` decisions across all 5 categories (`g0_g3_parity_verified = true` in [phase8g_dp_oracle.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8g/phase8g_dp_oracle.json -> docs/phase8h/phase8g_dp_oracle.json)). Limitation: 448×448 `G0`/`G3` map arrays were not persisted as `.npz` files in Phase 8G, so map parity is verified via deterministic reconstruction from saved `N2` scale maps.
3. **Lock & Metadata Reconciliation:**
   - Phase 8G lock (`docs/phase8g/phase8g_protocol_lock.json`) was refreshed after the streaming FP16 fix in `phase8g_extract.py` and **before** `--run-all` execution; no evaluation outcomes were visible before the final lock.
   - Product IDs: `screw, cable, grid, capsule, wood`. Feature grids: `(112×112, 56×56, 28×28, 14×14)`. Backbones: `resnet50.a1_in1k`, `swin_tiny_patch4_window7_224.ms_in1k`, `vit_small_patch14_dinov2.lvd142m` (0-based blocks `3, 6, 11, 9`).
4. **Shared-Budget DP Oracle (`FP <= 8`, [phase8g_dp_oracle.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8h/phase8g_dp_oracle.json)):**
   - `G2`: `406/437` TP at `8/162` FP (`reaches_394 = true`).
   - `G3`: `407/437` TP at `8/162` FP (`reaches_394 = true`).
   - Retrospective label-aware oracle diagnostic only; never used for training, calibration, or model selection.

