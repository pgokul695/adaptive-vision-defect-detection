# Phase 3A — Reproducibility & Checkpoint Recovery Design

- **Separated RNG Streams**: Model initialization, DataLoader sampling (`seed + epoch * 17`), synthetic training anomalies (`seed + 101`), and deterministic synthetic validation (`seed + 202`).
- **Atomic Checkpoint Recovery (`model/stage2/trainer.py`)**: Writes via `.pt.tmp` + `os.replace` containing `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict`, `scaler_state_dict`, `rng_states` (Python, NumPy, CPU/CUDA Torch), `epoch`, `global_step`, `arch_name`, `category_id_map`, `manifest_hash`, `config_hash`, and `best_val_dice`.
- **Resumption**: Validates `arch_name` and `manifest_hash` before restoring states and continuing from `epoch + 1` without repeating completed optimizer updates.

