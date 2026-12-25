# Phase 3E.1 Affected-Results Inventory

Every call site of `model/metrics.py::pixel_level_aupro` (and alias `compute_pro_score`) identified across the repository:
1. `docs/phase3d/final_per_run_results.csv`, `final_per_category_results.csv`, `final_architecture_summary.csv`, `paired_architecture_comparisons.csv`, `phase3d_report.md`: **Reconciled in Phase 3E.1** (`docs/phase3e1/reconciled_180_rows.csv`, `reconciled_12_runs.csv`, `reconciled_arch_summary.csv`, `reconciled_paired_deltas.csv`). Original `docs/phase3d/` preserved unchanged.
2. `model/stage2/evaluator.py:49` (`compute_stage2_metrics`): Used by `phase3c1_analyze.py`, `phase3c2_analyze.py`, and `phase3d_analyze.py`. Synthetic `V1`/`V2` AUPRO values in `docs/phase3c1/` and `docs/phase3c2/` are therefore marked **unverified under 100-step linear spacing** (Phase 3C.1/3C.2 primary endpoint was `pixel_aupr`, which is unaffected).
3. `model/train.py:121`, `model/evaluate.py:216,278,288`, `model/finetune.py`: Legacy/pilot Stage 2 scripts; historical bottle AUPRO values are marked **unverified under 100-step linear spacing**.

