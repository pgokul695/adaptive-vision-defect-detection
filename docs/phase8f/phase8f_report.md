# Phase 8F — DINOv2–CNN Fusion Headroom, Operating-Point Feasibility & Adaptive Design Audit

## 1. Provenance & Parity ([provenance_and_parity_audit.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8f/provenance_and_parity_audit.json))
- `V-T` and `V-M` retain ImageNet-1k `Swin-Tiny` at scales `0, 1, 3` (`75%` map weight); `V-M` runs **three** extractors (`ResNet-50`, `Swin-Tiny`, `DINOv2 ViT-S/14`).
- `S-M` matches Phase 8D `N2_G0_S1` with **`0.0` max diff** across all 11 metrics (`323/437` TP, `15/162` FP, `0.9204` AUROC).

## 2. Explicit Answers to the 8 Required Questions

1. **Is 90% recall at 5% FPR retrospectively attainable with `V-T` or `V-M`?**
   **No** ([operating_point_feasibility.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8f/operating_point_feasibility.csv)).
   - `V-T`: `0.8307` pooled retro recall (`min_fpr_at_90_rec = 0.1852`), `0.8421` (`368/437` TP, `5/162` FP) under separate per-product `<=5%` FPR thresholds (`26` TP short of `394`), `0.8693` macro mean (`screw = 0.6807`, `cable = 0.7826`).
   - `V-M`: `0.6773` pooled retro recall, `0.8238` (`360/437`) per-product aggregate, `0.8440` macro.
2. **Is the principal remaining problem calibration or representation/ranking?**
   **Both:** `grid` (`+0.205..+0.388`) and `wood` (`+0.286..+0.542`) show normal score upward shift from `calib_nominal` (`n=25..26`) to `test_final` ([calibration_stability.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8f/calibration_stability.csv)), causing `19%–42%` test FPR despite `0.983` retro recall on `wood`. Simultaneously, `screw` (`0.6807`) and `cable` (`0.7826`) cannot reach `90/5` even retrospectively because `75%` of the map (scales 0,1,3) uses `Swin-Tiny`.
3. **Does CNN improve detection at matched FPR, or merely reduce recall and false alarms together?**
   **Principally an operating-point shift** ([fixed_weight_diagnostics.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8f/fixed_weight_diagnostics.csv)): `V-M` cuts FPs (`27 -> 13`) while dropping recall (`0.8902 -> 0.8169`), and at matched `<=5%` retro FPR `V-T` (`0.8307` pooled, `0.8693` macro) outperforms `V-M` (`0.6773` pooled, `0.8440` macro).
4. **How much localization headroom exists beyond the strongest fixed fusion control?**
   `V-T` (`alpha=0.0`, `0.6264` pooled AP) is the strongest single fixed `alpha`; per-product constant `alpha` adds `+0.0018` (`0.6282`), and per-image `alpha` oracle adds `+0.0206` (`0.6488`; `+0.0305` on `tiny`) ([conditional_oracle_headroom.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8f/conditional_oracle_headroom.csv)).
5. **Is there substantial within-product adaptive headroom, rather than only between-product variation?**
   At scale 2 alone, within-product per-image oracle headroom over product-constant `alpha` is modest (`+0.0206` overall, `+0.0305` on `tiny`), while `10.3%` of all defects (`19.15%` of `tiny`) remain `both_poor (<0.25)` because scales 0,1,3 are frozen Swin-Tiny.
6. **What research claim can we currently defend about hierarchical and adaptive fusion?**
   We can defend that (a) `N2` empirical tail normalization + `top_1pct_mean` aggregation resolves branch scale mismatch (`+0.0712` AUROC for `S-M`), (b) scale-2 DINOv2 yields `+0.0354` to `+0.0662` AUROC and `+0.0448` to `+0.1127` AP gains over Swin, and (c) CNN and DINOv2 exhibit genuine defect/FP complementarity, **but** adaptive weighting at scale 2 alone with `75%` Swin-Tiny scales is insufficient to beat `V-T`.
7. **Should Phase 8G prioritize adaptive reliability learning, stronger multi-scale DINOv2 features, or calibration?**
   **Stronger multi-scale DINOv2 intermediate features paired with CNN fine scales ([phase8g_protocol_draft.yaml](file:///home/gokul-p/Project/Main%20Project/docs/phase8f/phase8g_protocol_draft.yaml))** (Option C/D), removing the `75%` Swin-Tiny bottleneck before training a new adaptive gate.
8. **What can we realistically expect to fit on our local hardware?**
   `DINOv2 ViT-S/14` multi-block extraction (`~1.8 GB` VRAM, `~4.5 GiB` RSS, `~25–40 min`) fits comfortably on the GTX 1650 (4 GB VRAM, 32 GB RAM).

## 3. Diagnostic Figures
- [low_fpr_roc_comparison.png](file:///home/gokul-p/Project/Main%20Project/docs/phase8f/figures/low_fpr_roc_comparison.png)
- [frozen_recall_vs_fpr.png](file:///home/gokul-p/Project/Main%20Project/docs/phase8f/figures/frozen_recall_vs_fpr.png)
- [fixed_weight_tradeoff.png](file:///home/gokul-p/Project/Main%20Project/docs/phase8f/figures/fixed_weight_tradeoff.png)
- [product_complementarity.png](file:///home/gokul-p/Project/Main%20Project/docs/phase8f/figures/product_complementarity.png)
- [normal_vs_anomalous_scores.png](file:///home/gokul-p/Project/Main%20Project/docs/phase8f/figures/normal_vs_anomalous_scores.png)

