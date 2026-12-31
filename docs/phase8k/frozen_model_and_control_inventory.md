# Phase 8K — Frozen Model & Control Inventory

## 1. Primary Operational Detector: `G3 + J3`
- **Backbones (frozen `eval()`):**
  - `resnet50.a1_in1k` (`timm`, scale 0: `112×112`, `256-dim`)
  - `vit_small_patch14_dinov2.lvd142m` (`timm`, `Apache-2.0`, 0-based blocks `6, 11, 9` aligned via `bilinear, align_corners=False` from `32×32` to `56×56`, `28×28`, `14×14`, `384-dim`, L2-normalized)
- **Preprocessing:** `PairedTransform(profile="test", image_size=448)`
- **Bank & Normalization:** `16,384` patches per scale from `rebuilt_fit`; `N2` empirical upper-tail evidence fit on `rebuilt_fit` (`source_img_idx != i`).
- **Map & Score:** `0.25 * (s0_cnn + s1_b6 + s2_b11 + s3_b9)` at `448×448`; `S1` = mean of top `2,008` pixels; `C1` threshold `k=57` of `59`, strict `>`.

## 2. Secondary Adaptive-Fusion Research Controls (Optional Budgeted Suite)
- **Recipe transfer (NOT AD1 checkpoint transfer):** `Phase 8H` `ADAPTIVE_SPATIAL` (`Scale0SpatialGate`, 6 channels) and `LEARNED_PRODUCT` (`12` product logits) require target-product `train_nominal` (`rebuilt_fit` clean + synthetic thin scars & medium patches, seed `42`), plus `ADAPTIVE_SHUFFLED` (within-image spatial shuffle, seed `8842`).
- **Budget note:** Because training + extracting synthetic `train_nominal` across 12 VisA categories adds `~160 min` GPU beyond `G3 + J3` (`~78 min` GPU), this suite is costed separately in [compute_and_storage_estimate.md](file:///home/gokul-p/Project/Main%20Project/docs/phase8k/compute_and_storage_estimate.md) for explicit authorization.

