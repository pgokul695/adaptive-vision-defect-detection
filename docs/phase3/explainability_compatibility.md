# Phase 3A — Explainability Compatibility

Verified against `model/explainability/`:
- **`compute_gradcam`**: Compatible with all CNN-bearing variants (`A0`, `A2`..`A8`), including Mode F frozen backbones via input-tensor autograd tracing.
- **`compute_attention_rollout`**: Compatible with all Swin-bearing variants (`A1`..`A8`) via `model.vit_backbone.model`. Correctly raises `AttributeError` on `A0_CNN_ONLY` (never fabricates attention maps).
- **`compute_fusion_importance`**: Compatible with all gated dual-branch variants (`A3`..`A8`), returning per-scale `gate_weights` in `[0, 1]`. Gate weights are treated strictly as model behavior indicators, not causal proof (full validation deferred to Phase 6).

