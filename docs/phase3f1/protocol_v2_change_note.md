# Phase 3F.1 Protocol v2 Change Note

## 1. Preservation & Discrepancy Record of Original `phase3f_protocol.yaml`
- Original `docs/phase3e1/phase3f_protocol.yaml` and `docs/phase3e1/phase3f_protocol_lock.json` are preserved untouched.
- Recorded hash in `phase3f_protocol_lock.json`: `2c5c8efa4936b362d28ee03749cdb689917b1f001dc7cd912a48e391fe709272`.
- Actual SHA-256 on disk: `454cca850969415879507b05583ed74d644f2d6af40434b5247ba1b5b7ea03c7`.
- `git log -n 1 -- docs/phase3e1/phase3f_protocol.yaml` returned empty (the file is untracked in Git), so the original locked bytes cannot be recovered from Git history. The exact cause of the hash discrepancy is unknown.

## 2. Explicit Amendments in `phase3f1_protocol_v2.yaml`
1. **Backbone Weights**: Updated from `torchvision.models.ResNet50_Weights.IMAGENET1K_V1` to `timm.create_model('resnet50', pretrained=True, features_only=True, out_indices=(2, 3))` (`timm/resnet50.a1_in1k`, `timm==1.0.28`, `torch==2.13.0+cu130`), verified bit-for-bit (`max_abs_diff = 0.0` across all 258 tensors) against archived `A0_CNN_ONLY` and `A3_FIXED_FUSION` checkpoints.
2. **Feature Extraction & Distance**: Bilinearly resize `layer3` (`14×14×1024`) to `layer2` (`28×28×512`) with `align_corners=False`, concatenate to `28×28×1536`, and compute exact FP32 chunked 1-NN Euclidean distance directly on the `1,536`-d vectors (no L2 normalization, no coreset).
3. **Memory Sampling**: Sort each category's `P1 train_nominal` images by stable manifest `sample_id`, flatten patches in row-major order, and select `floor(0.10 * category_patch_count)` patches uniformly without replacement using `numpy.random.Generator(PCG64(SeedSequence([42, stable_category_id])))`.
4. **Image Scoring & Calibration**: Primary image score is `max` valid pixel score from the bilinearly upsampled `224×224` map (`top_1pct_mean` reported as diagnostic only). Global `95th`-percentile threshold (`np.quantile` linear, `>=` operator) on `P1 calib_nominal` (`N=362`). Note: `A3` uses `LocalizationHead`'s learned `top_k` image-score aggregation rather than `max`.
5. **Exploratory Decision Criteria**: Predeclared screening criteria vs unrounded `A3` 3-seed mean (`macro_pixel_ap >= +0.005`, `aupro_ref_0_30 >= +0.005`, `pooled_recall >= +0.03`, `macro_fpr <= 0.127584`, `pooled_fpr <= 0.135617`). Phase 3F.2 is not altered or executed.

