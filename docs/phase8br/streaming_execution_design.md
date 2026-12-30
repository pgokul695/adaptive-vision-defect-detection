# Phase 8B-R Streaming Execution Design & Recovery Addendum

- **Original Protocol Preserved:** `docs/phase8b/phase8b_protocol_lock.json` (`797cce2bb120dc582dd9a01430b5af5d47c06e377772f4d2413abcf7bafb618d`) remains untouched. Zero hypotheses, arms, thresholds, or metric definitions changed.
- **Isolated Stages:** `STAGE_A` (hash/inventory check) -> `STAGE_B` (already completed GPU inference preserved) -> `STAGE_C` (`phase8br_worker.py --mode stage_c`, 5 fresh subprocesses) -> `STAGE_DE` (`phase8br_worker.py --mode stage_de`, 40 fresh subprocesses using `runs/phase8br/scratch/`) -> `STAGE_FGHI` (`phase8br_aggregate.py`).
- **Scratch Policy:** All external-sort temporary `.bin` files use `runs/phase8br/scratch/` on NVMe (`77 GB` free), never `/dev/shm`, and are cleaned automatically via `shutil.rmtree(..., ignore_errors=True)`.

