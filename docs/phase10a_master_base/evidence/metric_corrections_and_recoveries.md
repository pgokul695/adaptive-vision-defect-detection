# Metric Corrections, Parity Audits & Provenance Recoveries

1. **Phase 8B-R / 8B.2 Memory & Native-Resolution Rescoring:** Fixed 32 GB OOM and external-merge scoring bug; rescored all 4,792 maps at native resolution on CPU.
2. **Phase 8K Step A.1 FP32 Bank Recovery:** Fixed `1.57e-5` FP16 quantization boundary flip on `visa:pcb1:Normal/0224.JPG` (`5.1599130630 -> 5.1599287987`) by rebuilding lossless `FP32` banks (`0.0` parity across `2,832` calibration scores).
3. **Phase 8T 3-File Lock Deviation:** Documented unrecoverable historical bytes for 3 authored Phase 8T files without rewriting historical locks.
4. **Phase 9A.1 `carpet` Boundary Fix:** Added `.contiguous().half().float()` on `c0` and `blks[b]` in `S058Adapter`, eliminating a `+8.098e-8` shift on `carpet/train/good/052.png` (`4.57836032531176`) and restoring `0.0` parity across all `826` calibration normals and `1,084` `additional_9` test images (`6.71e-7`–`1.65e-6` vs `8J` `dev_5` scores).
5. **Phase 9C.3A Fixture & Accounting Audit:** Confirmed `5.159913` was VisA `pcb1` (`0224.JPG`) while MVTec `carpet` is `4.57836032531176`, and added post-disconnect worker-failure refund + `IntegrityError` idempotency.

