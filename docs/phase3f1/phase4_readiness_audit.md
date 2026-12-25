# Phase 4 Defect-Subclassification Readiness Audit (No Training Executed)

## 1. Real Defect Label Inventory (`MVTec AD1 test_final`, 1,258 Anomalous Images)
- **Total**: `73` `(category, defect_type)` classes across `15` categories (`docs/phase3f1/phase4_label_inventory.json`).
- **Single-class category (excluded from multi-class subclassification)**: `toothbrush` (`defective`: 30 images).
- **Low-sample classes (`< 15` images)**: `wood/color` (`8`), `pill/pill_type` (`9`), `cable` (all 8 classes `10–14`), `transistor` (all 4 classes `10` each), `grid` (all 5 classes `11–12`), `wood/hole` (`10`), `wood/liquid` (`10`), `wood/combined` (`11`).
- **Cross-category label semantics**: Names like `color`, `crack`, `cut`, `hole`, `scratch`, `combined`, `bent`, `contamination` have **category-specific** visual meanings (e.g., `wood/color` vs `pill/color` vs `carpet/color`) and must remain namespaced per category (`DefectLabelRegistry`).
- **Real vs Synthetic**: `P1 train_nominal`, `val_nominal`, and `calib_nominal` contain **zero** real defect labels (only synthetic corruptions). Real defect labels exist only in `test_final`.

## 2. Proposed Phase 4 Protocol (P3 — Disjoint Support / Val / Eval)
- **Prior Exposure**: `MVTec AD1 test_final` has already been observed in Phases 2, 3D, 3E, and 3F.1; any Phase 4 split on AD1 real defects must be labeled **post-exposure exploratory**, using stratified group-aware k-fold / nested CV (e.g., `K=5` folds where `min_class_count >= 10`, or `K=3` for `wood/color=8` and `pill/pill_type=9`) with all TTA views/crops of an image kept in the same fold.
- **Dual Evaluation Metrics**:
  1. **Phase 4A (Oracle GT-Crop Upper Bound)**: Crop/mask features using ground-truth defect masks; evaluate per-category macro F1 and balanced accuracy.
  2. **Phase 4B (End-to-End Predicted-Region)**: Route through Stage 2 predicted anomaly masks; **missed detections (`FN` from Stage 2) count as automatic subclassification failures** (`end_to_end_acc <= stage2_recall`). Under current global-threshold `P0` (`recall = 52.5%`) or `A3` (`recall = 66.1%`), Stage 2 missed detections cap end-to-end subclassification accuracy.

