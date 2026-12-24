# Phase 3A Report — Universal Category-Conditioned Stage 2 Infrastructure

- **Architecture Registry (`model/stage2/architectures.py`)**: Implemented all 9 variants (`A0_CNN_ONLY` through `A8_CATEGORY_HEAD`) with unified `extract_features`, `fuse_features`, `localize`, and `forward` interfaces, Mode F/P/E training modes, and legacy numerical compatibility (`A4_ADAPTIVE_FUSION` matches `Stage2Model` to `< 1e-5`).
- **Category Conditioning (`model/stage2/conditioning.py`)**: Implemented `CategoryEmbeddingModule` (`emb_dim=32`, non-contiguous IDs, `UnknownCategoryError`), `FiLMBlock` (near-identity init), and `CategoryResidualAdapter` (zero-init output).
- **Stage 1 Calibration Follow-Up**: Diagnosed `T=0.1` float64 saturation (`227/231` tied at `1.0`) and verified `cosine_distance` (`0.11396`), `log_softmax_max`, `unscaled_logit_margin`, and `mahalanobis` (`0` tied scores, `dev_unknown_auroc=1.0`).
- **Verification**: All 9 variants passed mixed-category forward/backward + AMP on GTX 1650 (`518–724 MB` VRAM at `B=3`), `A5_CATEGORY_GATE` overfit test passed (`0.9563 -> 0.2813`), Phase 3B dry-run passed (`12` trajectories, `20,880` updates, `3.36 GB` est.), and all **24 tests** across Phases 0, 1, 2, and 3A passed.

