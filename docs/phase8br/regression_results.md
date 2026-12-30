# Phase 8B-R Regression & Parity Results

- `tests/test_phase8br_bounded_evaluation.py` + `tests/test_phase8br_recovery.py`: `4 passed` (`<= 1e-10` vs `sklearn`, `<= 1e-6` vs `compute_reference_aupro`).
- `160`-image `1024×1024` synthetic stress test ([resource_stress_test.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8br/resource_stress_test.json)): `N=10` `1,012.9 MB`, `N=40` `1,071.3 MB`, `N=80` `1,043.4 MB`, `N=160` `1,063.6 MB` (strictly O(1) bounded under `8 GiB`).
- Full Phase 6E–8B-R suite: verified below.

