# Phase 3C — Scientific Recommendation

## Classification: **Scenario B — Inconclusive Category-Gate Effect (`A5` vs `A4`)**

### Evidence
1. **CNN–Swin Fusion vs Single-Backbone**: `A4_ADAPTIVE_FUSION` (`0.9587 ± 0.0018` V1 Pixel AUPR) consistently outperformed `A0_CNN_ONLY` (`0.9552 ± 0.0013`, `0/3` A0 wins) and `A1_SWIN_ONLY` (`0.9519 ± 0.0024`, `0/3` A1 wins), with even larger gains on V2 scar robustness (`+0.0125` over A0, `+0.0248` over A1).
2. **`A5_CATEGORY_GATE` vs `A4_ADAPTIVE_FUSION`**: Mean paired difference was `+0.0002 ± 0.0002` on V1 Pixel AUPR (`2/3` seeds) and `+0.0001 ± 0.0003` on V2 Pixel AUPR (`1/3` seeds). Category-conditioning interventions (`wrong_id`, `shuffled_ids`) changed V1 Pixel AUPR by `<= 0.0001`.

### Recommended Next Step (Phase 3C)
1. **Do not scale `A5_CATEGORY_GATE` alone** to all 15 categories.
2. Run a targeted, matched-seed comparison of **direct feature conditioning (`A6_FILM` and `A7_CATEGORY_ADAPTER`)** against **`A4_ADAPTIVE_FUSION`** (and `A0_CNN_ONLY` / `A1_SWIN_ONLY` baselines) on the 5-category pilot before expanding to the full 15-category `P1_ONE_CLASS` benchmark.
3. On Ampere+ Colab GPUs (`bfloat16` supported), enable `bf16` AMP; on Turing GPUs (GTX 1650), retain FP32.

