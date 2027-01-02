# 14. Compute, Time and Resource Profile

## 1. Workstation Hardware & Environment
- **OS / Python / Stack:** Ubuntu Linux, Python `3.11.5`, PyTorch `2.13.0+cu130`, `timm 1.0.28`, Next.js `16.3.7`.
- **GPU:** Single consumer GPU (`GTX 1650 4 GB` VRAM class; peak `S0_58` VRAM `532.64 MB` <= `3.5 GiB` budget).
- **Host RAM & Storage:** Peak process RSS stayed `0.996–3.881 GiB` (`<= 8.0 GiB` limit; after Phase 8B-R bounded-memory recovery from an earlier 32 GB OOM); free disk maintained `>= 42 GiB` (`>= 15 GiB` limit).

## 2. Measured Execution Benchmarks (Non-Overlapping)
- **Phase 9A.1 (`dev_5` FP32 Bank Recovery + 826 Calibration Replay):** `screw` `130.04 s`, `cable/grid/capsule/wood` `95.09–105.87 s` each; `verify_826` `294.2 s` (`1.631 GiB` RSS).
- **Phase 9A.2 (`1,683`-Image `S0_58` Replay):** `589.19 s` (`9.82 min`), `p50 = 339.39 ms`, `p95 = 376.74 ms`, `532.64 MB` VRAM, `1.859 GiB` RSS.
- **Phase 8K Step B (`2,162`-Image VisA Sealed Run):** Prediction `26m12s` (`2.22 GiB` RSS); bounded native scoring `1h26m45s` (`1.27 GiB` RSS).
- **Phase 9D (`1,683`-Image Offline Routing):** Router sweep `144.94 s`, `1` new `S0_58` inference `716.79 ms`, `243.12 MB` VRAM, `1.573 GiB` RSS.
- **Phase 9E (`1,228` Paired Typing):** CPU-only, `0.996 GiB` RSS.
- **Phase 9F (`1,228` Guided-Crop Features + 5-Fold OOF):** `bottle` profile `4.059 s`; full feature extraction `78.88 s` (`123.84 MB` VRAM); OOF fitting + bootstrap ~`6m` (`1.565 GiB` RSS).
- **Phase 9G (`1,189` Alarms Nested-CV Selective Typing):** `20m04s` (`2.152 GiB` RSS).

*(Note: Individual human working hours and monetary cloud costs are unavailable/not invented; all compute was local workstation execution.)*

