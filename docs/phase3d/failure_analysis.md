# Failure Analysis (Phase 3D — Seed 42 Deterministic Selection)

Examples selected deterministically by predeclared index rules (no cherry-picking):

| Case | Sample ID | Category / Defect | GT Pixels | A0 Score | A3 Score | A4 Score | A6 Score |
|---|---|---|---:|---:|---:|---:|---:|
| Normal TN | `mvtec_ad1:bottle:test/good/000.png` | `bottle/good` | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Normal FP | `mvtec_ad1:cable:test/good/001.png` | `cable/good` | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Detected Anom (Median) | `mvtec_ad1:leather:test/poke/013.png` | `leather/poke` | 114 | 0.0181 | 0.0488 | 0.0924 | 0.0694 |
| Missed Anomaly (FN) | `mvtec_ad1:bottle:test/broken_small/001.png` | `bottle/broken_small` | 743 | 0.0010 | 0.0000 | 0.0000 | 0.0000 |
| Small Defect | `mvtec_ad1:cable:test/cut_outer_insulation/005.png` | `cable/cut_outer_insulation` | 217 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Texture Defect | `mvtec_ad1:leather:test/fold/007.png` | `leather/fold` | 2061 | 0.9972 | 0.9977 | 0.9985 | 0.9979 |
