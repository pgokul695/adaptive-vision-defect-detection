# Phase 3B — Frozen Pilot Experimental Protocol

- **Manifest**: `P1_ONE_CLASS` (`8e12762a4c8f`), zero official test samples used.
- **Categories (5)**: 3 objects (`bottle`, `cable`, `transistor`) + 2 textures (`carpet`, `tile`).
- **Sample Counts**: `926` `train_nominal` images, `115` `val_nominal` images, `115` `calib_nominal` images.
- **Architectures (4)**: `A0_CNN_ONLY`, `A1_SWIN_ONLY`, `A4_ADAPTIVE_FUSION`, `A5_CATEGORY_GATE`.
- **Seeds (3)**: `42`, `123`, `456` (`12` trajectories total).
- **Matched Initialization**: For each seed, `A5_CATEGORY_GATE` initializes all shared projection, gate, FPN, and head tensors identically to `A4_ADAPTIVE_FUSION` (`max_init_diff = 0.0`).
- **Optimization Budget**: `epochs=15`, `batch_size=4`, `grad_accum_steps=2` (effective batch size = `8`), `1,740` successful optimizer updates per trajectory, `20,880` total updates. FP32 (`use_amp=false`) on GTX 1650 to prevent `float16` overflow in ResNet-50 stage 4 & `LocalizationHead`.
- **Snapshot Checkpoints**: `0`, `435` (25%), `870` (50%), `1,305` (75%), `1,740` (100%), plus `best.pt` on deterministic `val_nominal` Dice.
- **Primary Validation Metric**: Macro Pixel AUPR on **V1** (in-distribution synthetic validation), supported by **V2** (scar robustness), **VN** (clean normal false-positive rate), and `P1` `calib_nominal` normal-only calibration (`target_fpr=0.05`).

