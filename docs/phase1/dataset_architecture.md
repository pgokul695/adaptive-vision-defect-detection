# Phase 1 — Unified Dataset Architecture

## Overview
Phase 1 replaces ad-hoc single-category data loading with a unified, leakage-safe, deterministic dataset infrastructure in `model/data/`:

- **`model/data/schema.py`**: Common `DatasetSampleMetadata`, `ValidationReport`, and `LeakageAuditReport` schemas using dataset-root-relative paths, stable `sample_id`, `source_image_id`, `group_id`, `image_sha256`, `mask_sha256`, `provenance`, `license`, and optional `condition` (for AD2).
- **`model/data/registry.py`**:
  - `CategoryRegistry`: Deterministic, machine-independent category IDs (`0..14` for MVTec AD1, `100..107` for MVTec AD2, SHA-256 derived `>=1000` for custom/SKU datasets).
  - `DefectRegistry`: Namespaced defect labels (`<dataset>:<category>:<defect>`) with `good=0` and `unknown=-1`.
  - `DATASET_LICENSES`: Explicit non-commercial (`CC BY-NC-SA 4.0`) tracking for MVTec AD1/AD2.
- **`model/data/adapters/`**:
  - `MVTecAD1Adapter` (`mvtec_ad1.py`): Dynamic discovery across all 15 MVTec AD1 categories, mask validation, RGB/grayscale handling, corrupt image reporting.
  - `MVTecAD2Adapter` (`mvtec_ad2.py`): Supports `train/good`, `validation/good`, `test_public/{good,bad,ground_truth/bad}`, `test_private`, `test_private_mixed`, lighting/acquisition `condition` metadata, and local prediction export (`auto_submitted=False`). **Status**: Unit-tested with temporary fixtures; real-dataset verification pending local AD2 availability.
  - `CustomSKUDatasetAdapter` (`custom.py`): Supports custom & user-created SKU datasets including unlabeled samples (`status="unknown"`).
- **`model/data/validation.py`**: Image readability, binary mask verification, dimension checks, exact SHA-256 duplicate detection, and dHash near-duplicate flagging (never auto-deletes images).
- **`model/data/transforms.py`**: Explicit profiles (`train`, `val`, `calibration`, `test`, `inference`, `synthetic`, `subclassifier_crop`, `tta`), strictly deterministic `val`/`calibration`/`test`/`inference`, synchronized image+mask geometric transforms, and `TransformMetadata` for coordinate inversion.
- **`model/data/samplers.py`**: `ManifestDataset` (Stage 1, Stage 2, Stage 3, Few-Shot) + `make_dataloader` (`deterministic`, `natural`, `category_balanced`, `defect_balanced`) + `collate_multi_category`.
- **`model/data/cli.py`**: Unified CLI for `inventory`, `manifest`, `validate`, `audit`, `stats`, `smoke-test`, and `package`.

