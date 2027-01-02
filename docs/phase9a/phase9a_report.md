# Phase 9A Report — Standalone `S0_58` Inference & Parity Verification

**Status:** **STOPPED AT CALIBRATION GATE** (per protocol: missing `dev_5` FP32 banks/N2 artifacts + `carpet` rank-58 boundary tie `decision_mismatches = 1`). Test replay (`1,683` images) was **NOT** executed. Human evaluation (`Phase 8Z`) is recorded as **NOT CONDUCTED** (Phase 7C–8Y kits preserved untouched). Zero backend, dashboard, router, classifier, VisA, AD2, or Gemini changes.

## 1. Current Live Inference Audit ([artifact_inventory.json](file:///home/gokul-p/Project/Main%20Project/docs/phase9a/artifact_inventory.json))
- **Live `/v2/predict` Path:** `backend/app/api/routes/predict_v2.py` -> `AD1LivePipeline` (`model/stage5/ad1_live_pipeline.py`) -> `Stage 1` (`closed_set_router.joblib`) -> **`P0`** (`PatchNNDetector` ResNet-50 `layer2+layer3` `224×224`, `runs/phase3f1/banks/{cat}_bank.pt`, `docs/phase4a/p0_per_category_calibration_lock.json`) -> `Stage 3` (`runs/phase5b/ad1_demo_defect_classifiers.joblib`, 14 categories, `toothbrush` typing disabled).
- **Discrepancies vs `S0_58`:** Live `/v2/predict` runs `P0` (`224×224`), not `S0_58` (`448×448` `ResNet-50 s0` + `DINOv2 blocks [6,11,9]`, `N2`, `k=2008`, rank `58/59`). `Stage 3` consumes the RGB image independently of `P0`'s anomaly map, while `render_display_overlay_jpeg` consumes the anomaly map.

## 2. Standalone Adapter & Calibration Replay ([s0_58_adapter.py](file:///home/gokul-p/Project/Main%20Project/model/stage5/s0_58_adapter.py), [calibration_replay.json](file:///home/gokul-p/Project/Main%20Project/docs/phase9a/calibration_replay.json))
- **`dev_5` (`screw, cable, grid, capsule, wood`):** **`BLOCKED_MISSING_ARTIFACT`** — Phase 8J/8M saved only scalar scores (`runs/phase8j/cache/`) and 448×448 maps (`runs/phase8m/maps/`), not FP32 banks or `N2` state (`runs/phase8j/banks/{cat}/g3_banks_n2_cal.npz` absent).
- **`remaining_9` (`9 × 59 = 531` training normals):**
  - `8/9` (`bottle, hazelnut, leather, metal_nut, pill, tile, transistor, zipper`): **`PASS`** (`max_abs_score_diff` `2.86e-7` to `6.61e-6 <= 1e-5`, **`0` decision mismatches**).
  - **`carpet`:** **`FAIL`** (`max_abs_score_diff = 7.07e-7 <= 1e-5`, **`1` decision mismatch** at the `score == tau` rank-58 boundary due to `.half().float()` on GPU vs `.half().cpu()` roundtrip).
- **Test Replay (`1,683` images):** **NOT EXECUTED** (stopped at calibration gate per protocol).

## 3. Application Workload Profile ([latency_profile.json](file:///home/gokul-p/Project/Main%20Project/docs/phase9a/latency_profile.json), [backend_integration_plan.md](file:///home/gokul-p/Project/Main%20Project/docs/phase9a/backend_integration_plan.md))
- Cold start (backbones): `1.3944 s` | First prediction (`bottle`): `655.42 ms`
- Warmed `bottle`: `p50 = 318.41 ms`, `p95 = 352.76 ms` (`backbone = 13.87 ms`, `nn_and_map = 273.86 ms`)
- Product switch (`carpet`): `674.73 ms` (`bank_load = 341.53 ms`)
- Peak VRAM: `356.64 MB` (`<= 3.5 GiB`) | Peak RSS: `1.622 GiB` (`<= 8.0 GiB`).
- **Recommended 4 GiB GPU Cache Policy:** `max_resident_products = 4` LRU (`~368 MB` banks + `~357 MB` backbones `< 1.0 GiB` VRAM).
- **Reproduction:** See [reproduction.md](file:///home/gokul-p/Project/Main%20Project/docs/phase9a/reproduction.md). Stopping for review.

