# Phase 8A — Real-Defect Evaluation Planning & Final Human-Review Packaging Report

**Status:** Offline planning and reviewer packaging complete (`0` real-defect evaluation, `0` Gemini calls, `0` GPU inference, `0` calibration/test_final/AD2/VisA data opening). Stopped before final protocol lock and execution.

---

## 1. Finalized Isolated Human-Review Packages (Phase 7C.1)
Preserved `runs/phase7c/review_kit/` (`v1`) and `runs/phase7c1/review_kit_v2/` (`v2`) untouched. Built three isolated single-reviewer packages (`24` assigned presentations each: `8 X0`, `8 X1`, `8 X2`, no reviewer switcher, distinct export filenames, blank ratings):
- **`R1`:** `runs/phase8a/reviewer_packages/R1/review_interface_R1.html` (exports `phase8a_responses_R1.json`)
- **`R2`:** `runs/phase8a/reviewer_packages/R2/review_interface_R2.html` (exports `phase8a_responses_R2.json`)
- **`R3`:** `runs/phase8a/reviewer_packages/R3/review_interface_R3.html` (exports `phase8a_responses_R3.json`)
- **Instructions:** Each reviewer opens only their assigned `review_interface_<ID>.html` locally offline, completes all `24` cases, and exports `phase8a_responses_<ID>.json`.
- **Offline Packaging Tests ([test_phase8a_packaging.py](file:///home/gokul-p/Project/Main%20Project/tests/test_phase8a_packaging.py)):** `2 passed in 0.02s`.

---

## 2. Explicit Answers to Phase 8A Planning Questions

1. **Can the five-product real-defect comparison run using existing frozen artifacts?**  
   **No, not without deterministic bank reconstruction and frozen forward inference.** The trained gate checkpoints (`runs/phase6j/d_reliability_balanced.pt` `a928c3cd958413a9`, `runs/phase6j/static_balanced.pt` `145806694216e9b8`) exist, **but** the `B_16384` paired normal banks were not saved to disk, and `calib_nominal` (`127` images) / `test_final` (`599` images) have never been evaluated under these 448×448 models.
2. **What would require new fitting or inference?**  
   Zero new model training is needed. Running the 5-product comparison requires: (a) deterministic reconstruction of `B_16384` paired banks from `train_nominal` (`1,020` images), (b) frozen forward inference on `calib_nominal` (`127` images) to freeze normal-only thresholds and compute `D_MEAN_S2` (`train_nominal` constant `0.6755` already verified), and (c) frozen forward inference on `test_final` (`599` images) with label-free `D_SHUFFLED_S2_LABEL_FREE` within-product derangement.
3. **Which data can still support independent evaluation?**  
   - **MVTec AD1 `test_final`** and **MVTec AD2 `test_public`** are **previously exposed, exploratory comparisons**.
   - **MVTec AD2 `test_private` / `test_private_mixed`** remain **independent evaluation candidates** (unexposed locally, subject to provenance/evaluation-server rules).
   - **VisA** is **unavailable locally** and remains reserved as a future independent candidate once acquired.
4. **How will we decide whether the 90% recall / 5% FPR target is met?**  
   Both **pooled** (`>= 394/437` recall and `<= 8/162` normal FA) and **category-macro** (`>= 0.90` recall and `<= 0.05` FPR) must be met on `test_final` using **thresholds frozen exclusively on `calib_nominal`** (noting `calib_nominal` has `22–32` normals per product, giving coarse `3.1%–4.5%` quantile steps). Retrospective ROC recall and AUROC are reported separately and never used to claim target satisfaction.
5. **What would establish an adaptive-fusion benefit over static fusion?**  
   `D_RELIABILITY_BALANCED` must outperform **both** `D_MEAN_S2` / `D_SHUFFLED_S2_LABEL_FREE` (proving input-dependent adaptation matters) **and** `STATIC_BALANCED` / `B1_SWIN_ONLY_NN` / `FIXED_0010_NN` on paired `test_final` comparisons without degrading `AUPRO@0.05` or `tiny` Pixel AP below `FIXED_0010_NN` by more than `-0.02`.
6. **What compute, storage and execution approval are needed?**  
   Local GTX 1650 (`4 GB` VRAM, `2.59 GB` free) + `32 GB` RAM (`20.88 GB` free) + `81.75 GiB` free disk are sufficient when processing **one category at a time** (~`18–28` GPU minutes + ~`10–15` CPU AUPRO minutes, ~`1.4 GB` FP32 maps, `< 8 GB` peak RSS). Explicit user approval is required to lock `phase8a_protocol_draft.yaml` and execute frozen `calib_nominal` + `test_final` inference.

