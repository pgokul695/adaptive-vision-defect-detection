# Phase 8B-R Implementation-Only Recovery Addendum

- **Parent Lock Preserved:** `docs/phase8b/phase8b_protocol_lock.json` (`797cce2bb120dc582dd9a01430b5af5d47c06e377772f4d2413abcf7bafb618d`).
- **Implementation Changes Only:** Replaced in-memory `sklearn` full-category calls (`phase8b_analyze.py`) with `phase8br_bounded_metrics.py` (`compute_bounded_pixel_ap_auroc`), `phase8br_worker.py`, `phase8br_supervisor.py`, and `phase8br_aggregate.py`. Zero scientific changes to hypotheses, arms, thresholds, or metric definitions.

