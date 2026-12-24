# Phase 3A — Synthetic Anomaly Validation

Implemented in `model/stage2/synthetic.py` (`ReproducibleSyntheticDataset`):
- **Strategies**: `cutpaste` (softened alpha blend), `scar` (thin rotated scratch), `texture_corruption` (Perlin-masked brightness/contrast/noise), `region_blend` (Perlin-masked donor blend from permitted normal images), and `mixed`.
- **Invariants**:
  - Normal samples (`label=0`) always receive exact zero masks.
  - Synthetic masks remain spatially aligned with image perturbations.
  - Official test images never enter synthetic generation.
  - Deterministic per-index validation mode (`deterministic_per_index=True`) guarantees identical validation targets across architectures and resumed runs.

