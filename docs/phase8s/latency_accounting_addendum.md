# Phase 8S Latency Accounting Addendum

This addendum clarifies the `C_OVERLAP_896` inference-latency comparison in [phase8s_report.md](file:///home/gokul-p/Project/Main%20Project/docs/phase8s/phase8s_report.md) without modifying any Phase 8S artifact.

Using the archived Phase 8P/8O mean `C_OVERLAP_896` per-image inference time (`2.9464 s/image`; range `2.87–3.04 s/image` across 9 tiles):

1. **Total `C` cost (always-on `S3`, 100% of images):** `2.9464 s/image` (`2.87–3.04 s/image`).
2. **Alarm-only `C` cost (Phase 8P `P1`, `C` run only on `A_448` alarms):**
   - At benchmark alarm prevalence (`420 / 599 = 70.12%`): `0.7012 × 2.9464 = 2.0659 s/image`.
   - On a normal-only stream (`17 / 162 = 10.49%` false alarms): `0.1049 × 2.9464 = 0.3092 s/image`.
3. **Incremental always-on `C` cost (`S3` minus `P1`):**
   - At benchmark alarm prevalence (`29.88%` `A_448` negatives): `2.9464 − 2.0659 = +0.8805 s/image`.
   - On a normal-only stream (`89.51%` `A_448` true negatives): `2.9464 − 0.3092 = +2.6372 s/image`.

