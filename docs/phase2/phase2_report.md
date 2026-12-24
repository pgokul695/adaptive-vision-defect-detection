# Phase 2 Execution Summary — Product Category Identification & Open-Set Recognition

- **Closed-Set (`R-CLOSED`, 15 categories, `test_final` N=1,725)**: `mobilenetv3_small` + L2-norm `LogisticRegression` achieved **`99.94%`** overall accuracy (`100.0%` normal, `99.92%` anomalous), **`0.9995`** Macro-F1, **`100.0%`** Top-3 accuracy, and **`0.0004`** ECE.
- **Open-Set (`R-OPEN`, 9 known vs 3 held-out `eval_unknown` categories)**: `mobilenetv3_small` + `MSP` achieved **`0.9977`** Unknown AUROC, **`0.9944`** OSCR AUC, **`100.0%`** Unknown Recall (`330/330` rejected), and **`12.73%`** Known FRR (`5.19%` normal, `15.26%` anomalous).
- **Runtime (GTX 1650 / CPU)**: `41.76 ms` P50 CUDA (`9.15 MB` peak VRAM) / `29.96 ms` P50 CPU; artifact size `8.54 MB`.
- **Recommendation**: Use Architecture A (independent `mobilenetv3_small` router) ahead of Stage 2 in Phase 3.

