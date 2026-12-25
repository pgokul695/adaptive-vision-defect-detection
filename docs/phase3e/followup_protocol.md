# Phase 3E Proposed Follow-Up Experiment (Not Executed)

## 1. Objective & Compared Methods
Compare the existing synthetic-trained decoders against a **normal-patch nearest-neighbor baseline** using the exact same frozen pretrained ResNet-50 backbone (`IMAGENET1K_V1`), `224×224` input resolution, and `P1_ONE_CLASS` `train_nominal` images (`N=2,905`):
1. **`A0_CNN_ONLY` (Existing Synthetic Decoder)**: Frozen ResNet-50 stages 1–4 + learned projections/FPN/LocalizationHead trained on CutPaste synthetic anomalies.
2. **`A3_FIXED_FUSION` (Existing Synthetic Decoder)**: Frozen ResNet-50 + Swin-Tiny fixed equal-weight fusion + learned FPN/LocalizationHead trained on CutPaste synthetic anomalies.
3. **`P0_PATCH_NN` (Normal-Patch Nearest-Neighbor Baseline — Simplified, Not Exact PatchCore)**:
   - **Feature Extraction**: Frozen ResNet-50 stages 2 & 3 (`512 + 1024 = 1536` channels, or `256`-d random/PCA-free subsampled or L2-normalized features at `28×28` spatial grid = `784` patches/image). Note: changes **only the scoring mechanism** (non-parametric k-NN distance in frozen CNN feature space instead of learned synthetic decoder); backbone weights, preprocessing, and `224×224` input are identical to `A0`.
   - **Memory Bank Budget**: Category-specific memory banks built strictly from `P1 train_nominal` (`~60–391` images/category). Subsampled coreset or random `10%` patch retention (`~78` patches/image):
     - Per category (`~200` images × `78` patches × `1536` FP16 dims): `~46 MB` per category.
     - Total across all 15 categories: `~670 MB` RAM/disk (vs `135.6 MB` for shared `A0` checkpoint). Reported separately from shared-model results.

## 2. Independent Real-Defect Evaluation Source
- **Verified Local Availability**: `mvtec_ad_2/` is already present locally with all 8 categories (`can`, `fabric`, `fruit_jelly`, `rice`, `sheet_metal`, `vial`, `wallplugs`, `walnuts`), containing `train/good`, `validation/good`, and `test_public` (with ground-truth masks) plus `test_private` / `test_private_mixed` (unlabeled).
- **Protocol**: Evaluate on `mvtec_ad_2` `test_public` (never tuning on `test_private`) as an independent real-defect confirmation, while labeling any follow-up on MVTec AD1 as **exploratory** (post-Phase 3D).

