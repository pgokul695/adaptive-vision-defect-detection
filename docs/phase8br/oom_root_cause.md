# Phase 8B-R OOM Root Cause Diagnosis

1. **Failure Classification:** **Host system RAM exhaustion** (`global_oom`, `29.4 GB anon-rss`), NOT CUDA VRAM exhaustion (`2.6 GB` free), NOT cgroup limit (`CONSTRAINT_NONE`), and NOT `/tmp` or `/dev/shm` exhaustion (`77 GB` free on `/`, `16 GB` free on `/dev/shm`).
2. **Root Cause in `phase8b_analyze.py`:**
   - Calling `sklearn.metrics.average_precision_score` / `roc_auc_score` and `np.argsort` on flattened `(160, 448, 448)` (`32.1M`-pixel) arrays promoted `float32` to `float64` and allocated multi-GB sorting/cumsum/PR buffers across 40 `(category, arm)` iterations inside one long-lived Python process, causing glibc/NumPy arena retention up to `29.4 GB` RSS.
3. **Resolution:** Replaced in-memory `sklearn` full-category calls with disk-backed external merge sort (`model/stage2/phase8br_bounded_metrics.py`) + `compute_bounded_aupro` in `runs/phase8br/scratch/` (NVMe, not `/dev/shm`), executed in **fresh isolated subprocesses** (`phase8br_worker.py` / `phase8br_supervisor.py`), bounding peak worker RSS to **`2,173.9 MB`** (`2.12 GiB`).

