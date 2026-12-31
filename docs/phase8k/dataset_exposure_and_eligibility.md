# Phase 8K — Dataset Exposure & Eligibility Audit

## 1. Repository Exposure Status
- **MVTec AD1 `test_final`:** Previously exposed across Phases 3D–8J — **ineligible** as an independent benchmark.
- **MVTec AD2 `test_public`:** Previously exposed in Phase 3F.2C/3F.2D — **ineligible** as an independent benchmark.
- **MVTec AD2 `test_private` / `test_private_mixed`:** Closed/reserved — **must remain untouched**.
- **VisA (`amazon-science/spot-diff`):** `find . -iname "*visa*"` returned zero files; VisA has never been downloaded, inspected, or used in any development phase — **eligible** as an independent external benchmark.

## 2. Official Target Benchmark Specification
- **Repository:** `amazon-science/spot-diff` (Zou et al., ECCV 2022).
- **Split:** `split_csv/1cls.csv` (official 1-class unsupervised anomaly detection split, all **12** products, no exclusions).
- **License:** VisA dataset under **CC BY-NC-SA 4.0**.
- **Expected total dataset counts (12 products):** `10,821` images (`9,621` normal, `1,200` anomalous): `pcb1` (1,004 / 100), `pcb2` (1,001 / 100), `pcb3` (1,006 / 100), `pcb4` (1,005 / 100), `capsules` (602 / 100), `candles` (1,000 / 100), `macaroni1` (1,000 / 100), `macaroni2` (1,000 / 100), `cashew` (500 / 100), `chewinggum` (503 / 100), `fryum` (500 / 100), `pipe_fryum` (500 / 100).
- **Local manifest status:** `PENDING_LOCAL_MANIFEST` (official `1cls.csv` exact train/test split counts and SHA-256 will be verified and locked in Step A before any modeling).

