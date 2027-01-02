# 10. Novelty, Contributions, Limitations and Future Work

## 1. Defensible Contributions (By Category)
1. **Algorithmic:** Multi-depth `ResNet-50` (`112×112`) + self-supervised `DINOv2 ViT-S/14` (`[6, 11, 9]`) memory-bank fusion with `N2` empirical tail-rank normalization, top-`2,008` pooling, and rank-58-of-59 strict `>` normal-only calibration (`S0_58`: `95.52%` recall at `3.52%` FPR on `eligible_14`).
2. **Experimental & Methodological:** Rigorous protocol-locked negative-result falsification of synthetic-supervised spatial gating (`D_RELIABILITY_BALANCED`, `G2`, `Q6 T=2`) against matched static, product-mean, and shuffled controls; plus paired `E0–E3` routing/typing evaluation (`Phase 9E–9G`).
3. **Explainability:** Exact additive top-`2,008` numerical explanation with cutoff-tie disclosure and strict separation of scoring support from display regions (`1,683/1,683` verified in `Phase 9B`).
4. **Software Engineering:** Bounded-queue (`1` active + `2` waiting), `flock` GPU-owned, idempotent-accounting `/v3/predict` and `/v3/predict/auto` endpoints with opt-in `Change product` dashboard workflow.
5. **Negative Findings & Lessons:** Stronger self-supervised representations (`DINOv2`) and tail-rank/top-1% aggregation mattered far more than learned synthetic gating; `F2` guided crops boosted typing `+10.99 pp` (`70.93%`) yet selective display (`86.12%` at `26.66%` cov) remains short of deployment thresholds.

## 2. Explicit Discussion Questions
- **Did adaptive fusion beat static fusion?** No — `D_RELIABILITY_BALANCED` trailed `D_MEAN_S2` (`-0.01366` AP), `G2` trailed `G3`, and `Q6 T=2` trailed `Q2_EQUAL_STATIC` (`-0.0204` AP). Thus the final detector `S0_58` is fixed equal-weight fusion, not a learned adaptive gate.
- **Why did `VisA` decline (`64.42%` vs `95.52%`)?** Cross-dataset domain shift, smaller/subtler defects, and rank-57-of-59 (`G3_J3`) vs rank-58-of-59 (`S0_58`) calibration.
- **What blocks production deployment?** `4/14` products (`screw`, `carpet`, `wood`, `zipper`) miss individual `90/5` limits; closed-set router cannot reject unknown products (`rejection_threshold = None`); `typing_status = "not_run"`; human evaluation `NOT CONDUCTED`; and hard `SIGKILL` crash accounting recovery is unimplemented.
- **Future Work:** Independent MVTec AD2 evaluation (when authorized), open-set product rejection, stronger Stage 3 representations for `F2` crops, and human evaluation of Phase 9B explanations.

