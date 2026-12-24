# Phase 3B — Training Stability & Failure Analysis

1. **`float16` AMP Overflow (Resolved in Task 3B.0)**: Under `torch.amp.autocast("cuda")` (`float16` on Turing GTX 1650), `ResNet-50` stage 4 (`C4`) and `LocalizationHead` overflowed `float16` (`> 65504`), producing `NaN`s. Switching local Mode F training to FP32 (`use_amp=false`) with `batch_size=4, grad_accum_steps=2` eliminated all `NaN`s (`0` failed trajectories, `0` skipped steps across all `20,880` updates).
2. **Negligible `A5_CATEGORY_GATE` Conditioning Effect**: `A5` gate weights (`[0.558, 0.506, 0.485, 0.461]` on seed 42) differed by `< 0.004` from `A4` (`[0.558, 0.505, 0.484, 0.461]`). Shuffling or corrupting `category_ids` changed V1 Pixel AUPR by `<= 0.0001` (`0.9610 -> 0.9609`). Because `cat_emb` only modulates the channel-gate MLP (and is zero-initialized), it lacks direct feature-level expressive power.
3. **Synthetic Proxy Caveat**: All V1/V2 metrics (`~0.95–0.96` Pixel AUPR) reflect synthetic anomaly localization and must not be interpreted as official real-defect MVTec AD performance.

