# Phase 8B-R Bounded-Memory Recovery Report

## Section 17 Required Final Answers

1. **What caused the original OOM?** In-memory `sklearn` `average_precision_score`/`roc_auc_score` and `np.argsort` on `32.1M`-pixel flattened arrays inside one long-lived Python process (`phase8b_analyze.py`), reaching `29.4 GB anon-rss`.
2. **Was the limit system RAM, GPU VRAM, cgroup memory or temporary storage?** **System RAM** (`global_oom`, `CONSTRAINT_NONE`, `29,435,888 kB anon-rss`).
3. **Which functions created the largest allocations?** `sklearn.metrics.average_precision_score` / `roc_auc_score` (`float64` promotion + `argsort`), `np.argsort`, and retained `map448_*` decompression buffers across categories.
4. **How much memory did each processing stage consume?** `STAGE_C`: `1,404–1,472 MB` RSS; `STAGE_DE`: `1,418–2,174 MB` RSS; `STAGE_FGHI`: `1,889 MB` RSS.
5. **Is memory usage now bounded with increasing image count?** **Yes.** `1024×1024` stress test RSS stayed flat at `1,012.9 MB` (`N=10`), `1,071.3 MB` (`N=40`), `1,043.4 MB` (`N=80`), and `1,063.6 MB` (`N=160`).
6. **Do the optimized metrics reproduce the original reference values?** **Yes** (`<= 1e-10` vs `sklearn` for AP/AUROC; `<= 1e-6` vs `compute_reference_aupro`).
7. **How much GPU inference was recovered without rerunning it?** **100%** (`599/599` images across all 5 categories + `calib_nominal` lock, `3.2 GB`).
8. **How much disk and scratch space are required?** `3.2 GB` predictions + `1.7 GB` banks cache (`4.9 GB` total, well within `12 GiB` limit; `77 GB` free on `/`).
9. **What is the revised execution-time projection?** Completed: `3,908.1s` (`65.1 min`) for all 45 isolated CPU workers + `10.42s` aggregation.
10. **Can the complete eight-arm 599-image comparison finish on this 32 GB workstation without modifying the scientific protocol?** **Yes — it has now finished cleanly** (`max_worker_rss = 2,173.9 MB`).

