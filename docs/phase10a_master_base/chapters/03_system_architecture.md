# 03. System Architecture

## A. Original Proposed Research Architecture
Originally specified as a three-stage pipeline (`README.md`, `docs/architecture.md`):
1. **Stage 1 (Product Router):** Closed-set 15-class classifier (`MobileNetV3-Small` + L2-normalized logistic regression).
2. **Stage 2 (Adaptive CNN–Swin Fusion):** Multi-scale `ResNet-50` + `Swin-Tiny` with learned spatial gating (`conv` gate predicting `alpha(x, y) in [0, 1]`) and `max` image pooling.
3. **Stage 3 (Defect Typing):** Localized defect-type subclassifier on detected anomalies.
4. **Explainability & Application:** Grad-CAM, Attention Rollout, Gate Importance, Gemini multimodal reasoning, FastAPI backend, and Next.js DefectLens dashboard.

## B. Experimental Research Architecture Evolution
- **Phases 6G–6M:** Tested reliability-supervised spatial gating (`D_RELIABILITY_BALANCED`), size-balanced synthetic streams, pooled cross-scale context (`M_POOL`), and local cross-attention (`M_ATTN`). None surpassed matched static fusion on real AD1 defects (`Phase 8B.2`: `D_RELIABILITY_BALANCED` trailed `D_MEAN_S2` by `-0.013660` AP).
- **Phases 8C–8H:** Identified representation and aggregation bottlenecks; introduced median/MAD (`N1`) and empirical tail-rank (`N2`) normalizations, top-1% (`k=2,008`) pooling, and replaced scale-2–3 Swin features with `DINOv2 ViT-S/14` blocks `[6, 11, 9]`. Tested learned CNN–DINOv2 spatial gate `G2` (`Phase 8H`) and multi-res gate `Q6 T=2` (`Phase 8Q.2`): both trailed matched static baselines (`G3` / `Q2_EQUAL_STATIC`).
- **Phases 8I–8X:** Froze `G3` + `N2` + `S1` top-2,008 + rank-58-of-59 normal-only calibration as **`S0_58`** (`eligible_14`), evaluated `Q2` equal-blend localization (`dev_5`), and separated `toothbrush` (`S0_TOOTHBRUSH_ALT_29_25`).

## C. Final Implemented Architecture (15 Stages & Endpoint Matrix)

| Endpoint | Default? | Stage 1 Router | Stage 2 Detector | Stage 3 Typing | XAI |
|---|---|---|---|---|---|
| **`POST /v2/predict`** | **YES (Default)** | `AD1LivePipeline` (`closed_set_router.joblib`) | `P0` (`ResNet-34` / `P0` 224×224 banks) | Linear SVM (5-view TTA) | Display overlay only |
| **`POST /v3/predict`** | Opt-in (`ENABLE_V3_PREDICT=False`) | User-supplied (`14` eligible, no `toothbrush`) | **`S0_58`** (`S058Adapter`, 448×448, FP32 banks) | **`not_run`** | Phase 9B additive top-2,008 |
| **`POST /v3/predict/auto`** | Opt-in (`ENABLE_V3_AUTO_ROUTE=False`) | `CategoryClassifier.load` (`closed_set_router.joblib`); abstains on `toothbrush`/unsupported | **`S0_58`** (`S058Adapter`, original-res RGB) | **`not_run`** | Phase 9B additive top-2,008 |

### Stage-by-Stage Specification of the Final `S0_58` Pipeline
1. **Image Acquisition & Bounded Validation** (`backend/app/api/routes/predict_v3.py`): `_read_bounded_upload` (`64 KiB` chunks, max `10 MiB`), `_validate_image_bytes` (`<= 1` frame, `<= 4096 × 4096`, `<= 16,777,216` px, `im.verify()` + `im.load()`).
2. **Decoding & Orientation** (`_run_v3_sync`, `_run_v3_auto_sync`): `ImageOps.exif_transpose(im).convert("RGB")` ensures original image, `orig_hw`, and overlay share identical orientation.
3. **Product Routing** (`model/category_classifier/classifier.py`): `CategoryClassifier.load("runs/phase2/artifacts/closed_set_router.joblib")`, `PairedTransform(INFERENCE, 224)`, `mobilenetv3_small` `final_gap`, `l2_norm=True`, 15-class logistic regression (`rejection_threshold=None`). Abstains (`status="abstained"`, `0` net charge) if `toothbrush` or not in `ELIGIBLE_14`.
4. **Product-Specific Detector Admission** (`S058Adapter`, `model/stage5/s0_58_adapter.py`): Cross-process `fcntl.flock` GPU ownership + `BoundedInferenceQueue` (`1` active, `<=2` waiting, `HTTP 503 + Retry-After: 5`).
5. **Multi-Scale Feature Extraction** (`S058Adapter.predict`): `448×448` ImageNet-normalized input; Scale 0: frozen `ResNet-50` (`resnet50`) stage-0 (`112×112×256`, `.contiguous().half().float()`); Scales 1–3: frozen `DINOv2 ViT-S/14` (`vit_small_patch14_dinov2.lvd142m`) blocks `[6, 11, 9]` (`32×32×384` aligned to `[56×56, 28×28, 14×14]`, `.contiguous().half().float()`).
6. **Normal Reference Memory Banks**: Per-product `FP32` banks (`16,384` patches at scales `0–2`, `4,900` at scale `3`), LRU cache (`max_resident_products = 4`).
7. **Distance Computation & Normalization**: Squared Euclidean 1-NN distance (`chunked_min_sq_dist`), scalar variance normalization (`_norm_v`), and `N2` empirical tail-rank normalization (`_n2_apply`).
8. **Multi-Scale Anomaly-Map Fusion**: Fixed equal-weight average (`0.25` per scale) resized bilinearly to `448×448` (`map_448`).
9. **Image-Level Scoring**: Top-1% (`k = 2,008` of `200,704` pixels) mean (`topk_mean_score(map_448, 2008)`).
10. **Product-Specific Thresholding**: Rank-58-of-59 locked calibration normal threshold with strict `>` (`score > tau`).
11. **Localization & Overlay** (`render_display_overlay_jpeg`): Bilinear resize of `map_448` to `(orig_w, orig_h)`, min-max display normalization, `COLORMAP_JET` alpha blend (`max_dim=512`, JPEG quality `85`).
12. **Explainability** (`model/explainability/s0_58_explainer.py`): Deterministic additive top-2,008 evidence (`kth_cutoff`, `ties_at_kth_cutoff`, connected components, `>= 0.85 * peak` display bbox, `scale_attribution_status = "UNAVAILABLE"`).
13. **Defect Typing**: `typing_status = "not_run"` (`F2` guided-crop research prototype only).
14. **API Response**: Sanitized `PredictV3Response` / `PredictV3AutoResponse` with idempotent `consume_credits` / `refund_credits_once`.
15. **Dashboard Presentation**: Opt-in Next.js `InspectPage` + `InspectionV3ResultView` (`Model-selected product`, `Change product` invalidation, aspect-preserved overlay toggle/opacity, collapsible technical details).

