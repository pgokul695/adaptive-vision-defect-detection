# DefectLens Model & Research Suite (`model/`)

Contains the frozen `S0_58` inference adapter, Stage 1 closed-set router, Phase 9B deterministic explainer, and experimental scripts across Phases 1–9G.

## Final `S0_58` Detector (`model/stage5/s0_58_adapter.py`)
- **Backbones:** Frozen `ResNet-50` (`resnet50`, stage 0 `112×112×256`) + `DINOv2 ViT-S/14` (`vit_small_patch14_dinov2.lvd142m`, blocks `[6, 11, 9]`, `384`-d aligned to `56×56`, `28×28`, `14×14`).
- **Memory Banks & Normalization:** `16,384`-reference `FP32` banks (`4,900` at scale 3) with `4`-product LRU cache, scalar variance normalization, and `N2` empirical tail-rank interpolation.
- **Scoring & Calibration:** Fixed equal-weight (`0.25`) `448×448` fusion, `top-2,008` (`1%`) mean pooling, rank-58-of-59 strict `>` thresholding (`docs/phase8t/`, `docs/phase8v/`).
- **Stage 1 Router (`model/category_classifier/classifier.py`):** `runs/phase2/artifacts/closed_set_router.joblib` (`MobileNetV3-Small`, `l2_norm=True`, 15 AD1 classes, `rejection_threshold=None`).
- **Deterministic Explainer (`model/explainability/s0_58_explainer.py`):** Exact additive top-`2,008` contributions, cutoff-tie disclosure, `>= 0.85 * peak` display region, `scale_attribution_status="UNAVAILABLE"`.

## Research-Only Components (Not Enabled in Production `v3`)
- `Q2_EQUAL_STATIC` multi-resolution localization (`Phase 8Q.2`, `dev_5` only).
- `F2` `S0_58`-guided crop typing (`model/stage4/phase9f_crop_typing.py`, `Phase 9F`) & nested-CV selective display (`model/stage4/phase9g_selective_typing.py`, `Phase 9G`).
- Historical learned spatial gates (`D_RELIABILITY_BALANCED`, `G2`, `Q6`).

## Verification Commands
```bash
python -m pytest tests/test_phase9b_explainer.py tests/test_phase9d_routed_eval.py tests/test_phase9e_typing_eval.py tests/test_phase9f_crop_typing.py tests/test_phase9g_selective_typing.py -q
```
