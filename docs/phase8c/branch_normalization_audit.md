# Phase 8C — Normal-Reference Normalization Audit

## 1. Empirical Evidence of Tail Mismatch Under Scalar-Mean Normalization
In `phase8b_run.py`, CNN and Swin distances at each scale $s$ are divided only by their leave-one-image-out `train_nominal` scalar mean $\mu_{c,s,b}$. Measured on `test_final` normal images at scale 2 (`28×28`) in [branch_norm_tail_stats.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8c/branch_norm_tail_stats.csv):

| Category | Branch | Normal Mean | Normal Median | Normal MAD | Normal p95 | Normal p99 | Normal Max |
|---|---|---:|---:|---:|---:|---:|---:|
| `screw` | `CNN_S2_dc2` / `SWIN_S2_dv2` | 1.0356 / 1.0212 | 0.8034 / 0.7450 | 0.2026 / 0.2760 | 2.6245 / 2.9213 | 4.1929 / 4.4914 | 10.2750 / 17.3081 |
| `cable` | `CNN_S2_dc2` / `SWIN_S2_dv2` | 1.0043 / 0.9866 | 0.9105 / 0.9264 | 0.1810 / 0.3033 | 1.7330 / 1.8231 | 2.1318 / 2.3861 | 3.7528 / 15.3423 |
| `grid` | `CNN_S2_dc2` / `SWIN_S2_dv2` | 1.1290 / 1.2021 | 0.9306 / 0.9935 | 0.2840 / 0.2339 | 2.3633 / 2.1692 | 3.3954 / **6.5802** | 6.9591 / 14.4187 |
| `capsule` | `CNN_S2_dc2` / `SWIN_S2_dv2` | 1.0139 / 1.0086 | 0.8486 / 0.7900 | 0.2291 / 0.2795 | 2.1089 / 2.3216 | 3.2797 / **4.5556** | 16.7284 / 24.1466 |
| `wood` | `CNN_S2_dc2` / `SWIN_S2_dv2` | 1.0319 / 1.1123 | 0.9520 / 0.9807 | 0.1898 / 0.2951 | 1.6964 / 2.0287 | 2.2501 / **3.8590** | 4.2646 / **27.8217** |

**Diagnosis:** Scalar-mean normalization aligns only the first moment ($\approx 1.0$), leaving Swin's normal `p99` and `max` systematically heavier than CNN's (`wood` normal max `27.82` vs `4.26`; `grid` p99 `6.58` vs `3.40`). Consequently, any linear blend $\alpha d_{\text{CNN}} + (1-\alpha) d_{\text{Swin}}$ is distorted in the upper tail, and `max` image scoring amplifies single-patch normal spikes.

## 2. Assessment of Proposed Tail-Rank & Robust Normalization Formulations
- **A / C. Training-normal empirical tail ranks ($p_b(x) = \frac{1 + \text{count}(d_{\text{normal}} \ge d_b(x))}{N_{\text{normal}} + 1}$, $e_b(x) = -\log p_b(x)$):**
  - *Scientific validity:* Converts heterogeneous branch distances onto a common $-\log p$ tail-surprise scale estimated strictly on leave-one-image-out `train_nominal` distances (excluding self-matches).
  - *Critical caveats:* (1) With $N_{\text{normal}} \approx 250 \times 28^2 \approx 196{,}000$ correlated patches per category, $p_b(x)$ is an **empirical tail rank**, NOT an independent calibrated probability; (2) $e_b(x)$ saturates at $\log(N_{\text{normal}}+1) \approx 12.2$ for extreme defects beyond all normal distances, which can compress large-defect dynamic range unless combined with a continuous tail-extrapolation or robust z-score; (3) must distinguish marginal branch distances from distances to a jointly indexed paired reference.
- **B. Robust Median / MAD normalization:** $\tilde{d}_b(x) = \max(0, (d_b(x) - \text{median}_{c,s,b}) / (1.4826 \cdot \text{MAD}_{c,s,b}))$ avoids saturation for extreme defects while aligning scale and center on `train_nominal` only.
- **E. Spatially conditional normalization:** Requires aligned object pose across images; invalid for unaligned/rotated categories like `screw`, `wood`, or `grid` unless conditioned on spatial/patch neighborhood banks.

## 3. Proposed Controlled Ablation (No Fitting in Phase 8C)
Compare on `train_nominal` leave-one-image-out references (using the exact same `B_16384` banks and `top_1pct_mean` image aggregator): (i) scalar-mean normalization (baseline), (ii) category+scale-specific Median/MAD z-scoring, and (iii) empirical tail-rank $-\log p_b(x)$ + Median/MAD hybrid.

