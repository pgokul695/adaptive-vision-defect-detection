# Phase 3A — Experimental Protocol & Fairness Controls

- **Manifest**: `P1_ONE_CLASS` (`8e12762a4c8f`), enforced via `LeakageAuditor.assert_clean`.
- **Training (`train_nominal`)**: Normal images + `ReproducibleSyntheticDataset` (`strategy="mixed"`, `anomaly_prob=0.5`).
- **Validation (`val_nominal`)**: Fixed deterministic synthetic validation pool (`deterministic_per_index=True`) for reproducible model selection without touching real test anomalies.
- **Calibration (`calib_nominal`)**: Clean normal images only.
- **Final Test (`test_final`)**: Strictly untouched during Phase 3A and Phase 3B model/hyperparameter selection.
- **Controlled Factors**: Identical manifest, resolution (`224x224`), optimizer (`AdamW`), schedule (`CosineAnnealingLR`), effective batch size, seeds (`42, 123, 456`), and separated RNG streams.

