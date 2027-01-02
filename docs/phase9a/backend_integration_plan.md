# Phase 9A Backend Integration Plan (Not Executed)

1. **Resolve Calibration Blockers First (Pre-Integration Gate):**
   - Persist lossless FP32 `g3_banks_n2_cal.npz` for `dev_5` (`screw, cable, grid, capsule, wood`) under a dedicated locked run, and verify `0` decision mismatches on all `14 × 59 = 826` calibration normals (including `carpet`'s `score == tau` tie by matching exact `.half().cpu()` tensor storage before `.float()`).
   - Replay all `1,683` eligible AD1 test images through `S058Adapter` and verify `1,173 TP, 55 FN, 16 FP, 439 TN` before touching `AD1LivePipeline`.
2. **4 GiB GPU Cache Policy (`GTX 1650`):**
   - Each product's 4-scale FP32 bank (`16,384 × (256 + 384 + 384 + 384) × 4 B`) is `~92 MB` (`~110 MB` on disk with `N2` `sorted_tr`).
   - With `max_resident_products = 4` LRU cache (`~368 MB` banks + `~357 MB` backbones = `< 1.0 GiB` total VRAM), product switches (`~342 ms` disk load) are amortized while staying well under the `3.5 GiB` VRAM budget.
3. **Router & Stage 3 Compatibility:**
   - Keep `Stage 1` (`closed_set_router.joblib`) and `Stage 3` (`ad1_demo_defect_classifiers.joblib`, which consumes the full RGB image independently of `P0`'s map) intact; replace only the `P0` detector call with `S058Adapter.predict(pred_cat, pil_img)` and feed `native_map` to `render_display_overlay_jpeg`.
   - Handle `toothbrush` explicitly as disabled/unsupported under `S0_58` (or route to a separately labeled fallback if ever approved).

