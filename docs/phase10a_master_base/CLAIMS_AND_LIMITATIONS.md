# Claims and Limitations

1. **Exposed-Data Replay vs. Independent Validation:** MVTec AD1 (`eligible_14`) was used repeatedly across development; only `VisA` (`Phase 8K`) is a project-level holdout, and `MVTec AD2` remains closed.
2. **Negative Results Preserved:** Learned spatial gating (`D_RELIABILITY_BALANCED`, `G2`, `Q6 T=2`) did not beat static fusion; `F2` selective typing (`86.12%` at `26.66%`) failed the `>=90%@50%` screen; Gemini XAI failed preflight (`7B.1/7B.2`).
3. **Human Evaluation:** `NOT CONDUCTED`.
4. **Closed-Set Router:** `closed_set_router.joblib` has `rejection_threshold = None` and cannot reject unfamiliar objects.
5. **Hard-Crash Accounting:** `SIGKILL`/power-loss mid-inference has no background ledger-reconciliation daemon.

