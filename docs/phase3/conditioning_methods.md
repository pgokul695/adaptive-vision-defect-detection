# Phase 3A — Category Conditioning Methods

Implemented in `model/stage2/conditioning.py` and `model/stage2/architectures.py`:

1. **`CategoryEmbeddingModule`**: Maps non-contiguous registry `category_id`s to contiguous indices `0..N-1` (`emb_dim=32` pilot default; configurable `16/32/64`). Supports `register_new_category()` for future SKU expansion and rejects unknown IDs by default (`UnknownCategoryError`).
2. **`A5_CATEGORY_GATE`**: Extends `AdaptiveGate` by adding a zero-initialized linear projection of `cat_emb` into the gate MLP hidden layer, starting at ordinary `A4_ADAPTIVE_FUSION`.
3. **`A6_FILM`**: Near-identity initialized `FiLMBlock` (`gamma = 1 + W_g(e)`, `beta = W_b(e)`) applied to FPN pyramid levels `P1..P4`.
4. **`A7_CATEGORY_ADAPTER`**: Bottleneck residual adapter (`256 -> 32 -> 256`) with category-conditioned scale and zero-initialized output projection on `P1..P4`.
5. **`A8_CATEGORY_HEAD`**: Shared `HierarchicalAdaptiveFusion` with per-category `LocalizationHead` routed per-sample across mixed-category batches.

