# Phase 6H Addendum — Baseline Clarification & Correlation Audit

Preserves all original `docs/phase6h/` files unchanged.

1. **Within-Product Correlation Definition:** In `model/stage2/phase6h_analyze.py`, `corr_alpha_vs_cnn_adv_sep_within_product` (`-0.5569` on `tiny_scar`, `-0.2865` on `medium_patch`) was computed as a **category-demeaned pooled Pearson correlation** across all 5 products (`x - mean_cat(x)`), using output-level proxies `sep_FIXED - sep_B1`.
2. **Gate-Choice Accuracy vs. Always-CNN / Always-Swin (`docs/phase6i/phase6i_6h_confusion_baselines.csv`):**
   - `primary_2026 tiny_scar` (`valid=112`, excluding `15` neither-useful): `ADAPTIVE_S2` (`alpha_in_mask > 0.5`) accuracy = **`0.6696`** (`bacc = 0.5516`: `rec_CNN = 0.9189`, `rec_Swin = 0.1842`), vs. `always-CNN` = **`0.6607`** (`bacc = 0.5000`) and `always-Swin` = `0.3393`.
   - `primary_2026 medium_patch` (`valid=124`, excluding `3` neither-useful): `ADAPTIVE_S2` accuracy = **`0.4516`** (`bacc = 0.4741`: `rec_CNN = 0.4205`, `rec_Swin = 0.5278`), **worse than `always-CNN` (`0.7097`, `bacc = 0.5000`)**.
   - `secondary_7777 tiny_scar` (`valid=115`): `ADAPTIVE_S2` = `0.6261` (`bacc = 0.5471`) vs. `always-CNN` = `0.6000`.
   - `secondary_7777 medium_patch` (`valid=126`): `ADAPTIVE_S2` = `0.4683` (`bacc = 0.5617`) vs. `always-CNN` = `0.6746`.
3. **Gate Weights vs. Anomaly-Map Coverage:** Observations about `alpha_2` (`alpha_in_mask`, `frac_mask_alpha_gt_0_5`) describe the gate's spatial weights; actual `ADAPTIVE_S2` localization performance (`med_pixel_ap`, `all_aupro_0_05`) reflects the fused 4-scale map after `0.25`-weighted scale aggregation.

