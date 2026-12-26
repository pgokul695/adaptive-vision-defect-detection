# Phase 3F.2A — MVTec AD2 Prior Exposure Audit

## 1. Repository & Git History Inspection
- **Manifests**: `model/data/manifests/v1/` contains AD1 manifests only (`p1`, `p2`, `p3`, `p4`, `r_closed`, `r_open`). No AD2 manifests or AD2 model checkpoints exist.
- **Adapter**: `model/data/adapters/mvtec_ad2.py` (`MVTecAD2Adapter`) was implemented in Phase 1 and unit-tested exclusively against temporary synthetic fixtures (`tests/test_phase1_dataset_infra.py::test_mvtec_ad2_adapter_with_fixture`).
- **Directory Inventory vs Content Inspection**:
  - Phase 3E (`phase3e_extra_checks.py`) listed top-level category folder names (`can`, `fabric`, `fruit_jelly`, `rice`, `sheet_metal`, `vial`, `wallplugs`, `walnuts`) and `fruit_jelly/train/good/` filenames.
  - Phase 3E.1 counted files in `train/good` and `validation/good` only.
  - **Zero** `test_public`, `test_private`, or `test_private_mixed` images, masks, defect labels, or test performance metrics have been opened, read, or evaluated in any phase.
- **Status**: `mvtec_ad_2` `test_public` and `test_private` remain **unexposed** for image/mask content and performance; however, all architectural and calibration choices informed by AD1 (`P0` per-category calibration primary, `A3` vs `A0`, `Phase 3F.1 v2` sampling) are explicitly disclosed as AD1-informed design decisions.

