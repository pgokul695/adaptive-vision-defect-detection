# Discrepancy & Resolution Register

1. **Phase 8B External-Sort Memory & Scoring Bug (`RESOLVED in Phase 8B-R / 8B.2`):**
   - *Issue:* Phase 8B initially exhausted 32 GB RAM and had an external-merge bug in pixel scoring.
   - *Resolution:* Phase 8B-R bounded memory; Phase 8B.2 re-scored all 4,792 archived maps on CPU at native resolution, establishing `D_MEAN_S2` (`0.5295` macro per-image AP) vs `D_RELIABILITY_BALANCED` (`-0.013660` diff).
2. **Phase 8K Step A FP16 Bank Precision Boundary (`RESOLVED in Phase 8K Step A.1`):**
   - *Issue:* Saving VisA banks in FP16 caused a `1.57e-5` score shift on `visa:pcb1:pcb1/Data/Images/Normal/0224.JPG` (`5.1599130630 -> 5.1599287987`), flipping `strict >` from `0` to `1`.
   - *Resolution:* Rebuilt lossless `FP32` banks (`runs/phase8k/step_a1_fp32_banks/`), restoring `0.0` parity across all `2,832` calibration scores.
3. **Phase 8T 3-File Lock Deviation (`DOCUMENTED PROVENANCE LIMITATION`):**
   - *Issue:* Three authored Phase 8T files differed from `docs/phase8t/phase8t_protocol_lock.json` hashes and historical versions were unrecoverable.
   - *Resolution:* Preserved historical locks untouched and documented as an explicit provenance limitation in Phases 8V, 8W, 8Y, and 9A.2.
4. **Phase 9A `carpet` Rank-58 Boundary Shift (`RESOLVED in Phase 9A.1`):**
   - *Issue:* Non-contiguous query tensors before `.half().float()` caused a `+8.098e-8` shift on `mvtec_ad1:carpet:train/good/052.png` (`4.57836032531176`), flipping `strict >`.
   - *Resolution:* Adding `.contiguous().half().float()` in `S058Adapter` restored `0.0` parity across all `826` calibration normals.
5. **Phase 9C.3A `5.159913` vs `4.578360` Query (`RESOLVED in Phase 9C.3A`):**
   - *Issue:* `5.159913063049316` was Phase 8K `visa:pcb1:Normal/0224.JPG`, whereas MVTec `carpet` rank-58 boundary is `4.57836032531176` across Phases 8V, 9A.1, 9C.1, and 9C.3 (`0.0` float64 match; `4.69e-9` in `live_smoke_results.json` was 8-decimal rounding in the test literal).
6. **Phase 5B.1 `missing_cable/006.png` Routing (`RESOLVED in Phase 5B.1`):**
   - *Issue:* Pre-fix Phase 5A omitted `l2_norm=True`, routing `missing_cable/006.png` to `bottle`. With `l2_norm=True`, `closed_set_router.joblib` routes it to `metal_nut` (`1,682/1,683` accuracy in Phase 9D, `0` alarm decision changes).
7. **Human Evaluation Status (`UNCONDUCTED`):**
   - Reviewer kits (Phases 7C–8Z) were packaged and audited, but **no human ratings were collected (`Human evaluation = NOT CONDUCTED`)**.

