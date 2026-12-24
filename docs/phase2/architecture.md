# Phase 2 — Stage 1 Architecture Specification

## Overview
`model/category_classifier/` implements Stage 1 product category identification and open-set unknown rejection:

- **`features.py` (`Stage1FeatureExtractor`)**: Wraps independently ImageNet-pretrained, permanently frozen backbones (`mobilenetv3_small_100`, `resnet50`, `swin_tiny_patch4_window7_224`, `cnn_swin_combined`). Never loads legacy anomaly-fine-tuned weights.
- **`cache.py` (`EmbeddingCache`)**: Deterministic, resumable `.npz` + `.meta.json` cache keyed by `(backbone_key, feature_mode, split, manifest_hash)` with automatic invalidation on config/preprocessing/sample-order mismatch.
- **`openset.py` (`OpenSetScorer`)**: Implements MSP, Margin, Cosine Distance, Euclidean Distance, Regularized Mahalanobis Distance, and Energy scoring with explicit `score_direction` (`higher_is_known` vs `higher_is_unknown`).
- **`calibration.py`**: `TemperatureScaler` (NLL minimization on `calib` / `known_calib`) and quantile-based `select_rejection_threshold`.
- **`classifier.py` (`CategoryClassifier`)**: Supports artifact validation, non-contiguous `category_id_map`, single/batch image & precomputed-feature inference, CPU/CUDA execution, and explicit `unknown` status.
- **`router.py` (`Stage1Router`)**: Routes incoming images automatically or via explicit category selection; rejects unknown categories without silently falling back to `bottle`.

