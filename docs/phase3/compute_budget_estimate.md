# Phase 3B — Pilot Compute Budget Estimate

Derived from measured GTX 1650 Mode F (`224x224`, AMP) profiling in `docs/phase3/runtime_memory_benchmark.csv`:
- **Batch=3 Fwd+Bwd Latency**: `542 ms` (`A0_CNN_ONLY`) to `637 ms` (`A5_CATEGORY_GATE`), peak VRAM `518–717 MB`.
- **Phase 3B Pilot Matrix (`docs/phase3/phase3b_pilot_matrix.yaml`)**:
  - 4 architectures (`A0_CNN_ONLY`, `A1_SWIN_ONLY`, `A4_ADAPTIVE_FUSION`, `A5_CATEGORY_GATE`) × 3 seeds (`42, 123, 456`) = **12 trajectories**.
  - 5 categories (`bottle`, `cable`, `transistor`, `carpet`, `tile`), `epochs=15`, `batch_size=8`.
  - **Estimated Local GTX 1650 Time**: ~30–45 min for all 12 trajectories (fits comfortably in 4 GB VRAM at `< 1.6 GB` peak).
  - **Estimated Colab Pro (T4/L4) Time**: ~8–15 min total; storage `~3.36 GB`.

