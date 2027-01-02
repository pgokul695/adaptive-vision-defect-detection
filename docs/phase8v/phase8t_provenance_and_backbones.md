# Phase 8T Provenance & Cached Backbone Verification

## 1. Phase 8T Lock Discrepancy Resolution
- **Three Authored Files Differing from `docs/phase8t/phase8t_protocol_lock.json`:**
  1. `docs/phase8t/phase8t_protocol.yaml`: locked `63e04873cf16ec34ee33b469af0b09714b790ac242b0a76ff2d0424914b59bbf` vs current `5ebf353ca8cf42bda3ddbb2834dd7a90d9ce2762277a8781e76ca7d8fa4fcd8b`.
  2. `model/stage2/phase8t_eval.py`: locked `0e528e1be9df717f0b0692e79dbd144f4b2cd965b1ed2f3b22eb5a0bb543a400` vs current `29855c4ccb597a85eba3d0647c1a1c80aa053f5773b080607b5914180880b661`.
  3. `tests/test_phase8t_eval.py`: locked `cc1560dcc4fe34a145a2afc2c8044588628732f1ce9b8acbe777e81a8320c3bd` vs current `7405aca2be773171d9a99bf212293e40105da9b54fbd12e9bd5aa8bd426aa3ee`.
- **Unchanged Locked Inputs:** `model/data/manifests/v1/p1_one_class_mvtec_ad1.json`, `docs/phase8j/nominal_source_inventory.json`, `docs/phase8s/calibration_threshold_lock.json`, and `docs/phase8t/calibration_thresholds_lock.json` (`3be8bb03e2d9868ddbda0742cb6dfe2bd26ac6da0bc6f4770fd47fbe6819f1da`) all match.
- **Recoverable Historical Versions & Chronology:** Commit `0767064` was the initial commit of Phase 8T, so the pre-`11:44:57` file bytes are not recoverable from Git. Filesystem `stat` and `transcript.jsonl` establish that:
  - All 3 files were created at `11:44:26–11:44:27+05:30`, `phase8t_protocol_lock.json` was written at `11:44:43`, and the 3 files' `Modify` timestamps are `11:44:57–11:44:58` (zero `edit_file` or `write_file` tool calls touched them after `11:44:27`).
  - `calibration_thresholds.json` was computed and hashed at `11:45:57` (**after** `11:44:58`), and `--eval-test` ran at `12:16:00–12:39:09` (**after** `calibration_thresholds.json` was locked).
- **Scientific Verification:** Replaying `S0_57`, `S0_58`, `S3_57`, and `S3_58` from `model/stage2/phase8t_eval.py` matches `docs/phase8s/calibration_threshold_lock.json` to `< 1e-12` (`S0_57 = 403/17`, `S3_57 = 407/18`) and reproduces the exact rank-58 strict `>` rule (`S0_58 = 394/7`, `S3_58 = 403/9`). No scientific protocol rule or outcome was altered.

## 2. Cached Backbone Identities & Weight Hashes (Exact Match to `G3_J3`)
- **CNN (`CNNBackbone("resnet50", pretrained=True, out_indices=(1,))`):**
  - Resolves in `timm` to **`resnet50.a1_in1k`** (`s0`: `112×112`, `256-dim`).
  - Note: Phase 8U prose cited `~/.cache/torch/hub/checkpoints/resnet50-11ad3fa6.pth`, which is a `torchvision` cache, whereas `CNNBackbone` uses `timm` (`resnet50.a1_in1k`).
  - Verified HuggingFace snapshot `767268603ca0cb0bfe326fa87277f19c419566ef`, `model.safetensors` SHA-256: **`773525d5821de224f8f30c33377b7a795d7863e08522698200d3217d3f2a41bb`** (exact match to `docs/phase8k/step_a_report.md`).
- **ViT (`MultiBlockDINOv2`):**
  - `timm` model **`vit_small_patch14_dinov2.lvd142m`** (`blocks [6, 11, 9]`, `384-dim`, aligned via `bilinear, align_corners=False`, L2-normalized).
  - Verified HuggingFace snapshot `4610ca143709d58a633b6397a74412c2c3842454`, `model.safetensors` SHA-256: **`04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081`** (exact match to `docs/phase8k/step_a_report.md`).

