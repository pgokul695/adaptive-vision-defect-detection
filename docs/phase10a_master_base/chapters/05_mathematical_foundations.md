# 05. Mathematical Foundations

## 1. Stage 1 Closed-Set Routing (`CategoryClassifier`)
Given an RGB image $I$, `PairedTransform(INFERENCE, 224)` maps $I \mapsto x_{\text{r}} \in \mathbb{R}^{3 \times 224 \times 224}$. The frozen `MobileNetV3-Small` global-average-pooled feature $f_{\text{r}}(x_{\text{r}}) \in \mathbb{R}^{576}$ is L2-normalized (`l2_norm=True`):
$$z_{\text{r}} = \frac{f_{\text{r}}(x_{\text{r}})}{\max(\|f_{\text{r}}(x_{\text{r}})\|_2, \epsilon)}$$
and scored by 15-class logistic regression (`model/category_classifier/classifier.py`, `CategoryClassifier.predict`).

## 2. Final `S0_58` Multi-Scale Detection Pipeline (`S058Adapter`)
Given EXIF-transposed RGB image $I$, `tf448` produces $x \in \mathbb{R}^{3 \times 448 \times 448}$.
- **Scale 0 (`ResNet-50` stage 0):** $F^{(0)} \in \mathbb{R}^{112 \times 112 \times 256}$ (`c0`, cast `.contiguous().half().float()`).
- **Scales $s \in \{1, 2, 3\}$ (`DINOv2 ViT-S/14` blocks $b \in \{6, 11, 9\}$):** Patch tokens $B^{(b)} \in \mathbb{R}^{32 \times 32 \times 384}$ are bilinearly aligned (`_align_norm`) to grids $(H_s, W_s) \in \{(56, 56), (28, 28), (14, 14)\}$ and L2-normalized along channel dimension $d_s = 384$.
- **1-NN Squared Distance & Scalar Normalization** (`chunked_min_sq_dist`): For each query patch $q_p^{(s)} \in \mathbb{R}^{d_s}$ and reference bank $M^{(s)} \in \mathbb{R}^{N_s \times d_s}$ ($N_s = 16,384$ for $s \in \{0,1,2\}$, $4,900$ for $s=3$):
$$d_p^{(s)} = \frac{1}{\nu_s} \min_{m \in M^{(s)}} \|q_p^{(s)} - m\|_2^2$$
- **Empirical Tail-Rank Normalization (`N2`, `_n2_apply`):** Using sorted LOSO training distances $r^{(s)}_{1} \le \dots \le r^{(s)}_{K_s}$ and quantile scores $u^{(s)}_j$, $d_p^{(s)}$ is mapped monotonically via piecewise-linear interpolation (`np.interp`) to $d_{\text{N2}, p}^{(s)}$.
- **Fixed Equal-Weight Fusion & Top-k Pooling** (`topk_mean_score`):
$$A_{448}(u, v) = \frac{1}{4} \sum_{s=0}^{3} \operatorname{Resize}_{448 \times 448}^{\text{bilinear}}\!\left(d_{\text{N2}}^{(s)}\right)(u, v), \quad S(I) = \frac{1}{k} \sum_{i=1}^{k} A_{448}^{(i)}, \quad k = 2008$$
where $A_{448}^{(1)} \ge A_{448}^{(2)} \ge \dots \ge A_{448}^{(200704)}$ (top $1\%$ of $448^2 = 200,704$ pixels).
- **Normal-Only Calibration & Strict Decision:** For $n_{\text{cal}} = 59$ held-out calibration normals sorted ascending $S_{(1)} \le \dots \le S_{(59)}$, $\tau_c = S_{(58)}$, and the decision is:
$$\hat{y}(I) = \mathbb{I}\!\left[S(I) > \tau_c\right]$$

### Worked Numerical Example (`mvtec_ad1:bottle:train/good/061.png`)
- Locked threshold for `bottle` (`Phase 8V`): $\tau_{\text{bottle}} = S_{(58)} = 4.778005160658483$.
- Live `S0_58` score on `061.png` (`Phase 9C.3` & `9D.1`): $S(I) = 4.778005160658483$.
- Signed margin: $S(I) - \tau_{\text{bottle}} = 0.0$. Because the rule is strict $>$, $4.778005160658483 > 4.778005160658483$ is **False**, yielding **`normal`** (`No anomaly detected`). Conversely, `132.png` scores $5.325148028206541 > \tau_{\text{bottle}}$ (margin $+0.547143$), yielding **`anomaly`**.

## 3. Experimental Variants (Not in Final `S0_58`)
- **Learned Spatial Gating (`Phase 6G–6M, 8H, 8Q.2`):** $\alpha(u, v) = \sigma(g_\theta(x(u, v)) / T)$, $A_{\text{adapt}} = \alpha A_{\text{CNN}} + (1 - \alpha) A_{\text{ViT}}$.
- **Overlapping Tiled Multi-Resolution Blend (`Q2_EQUAL_STATIC`, `Phase 8O–8Q.2`):** $A_{\text{Q2}} = 0.5 A_{448} + 0.5 C_{\text{overlap}, 896}$ using `3×3` `448×448` tiles with stride `224` and Hann-weighted blending.
- **Phase 9B Additive Explanation:** $S(I) = \sum_{p \in \text{Top-}k} \frac{A_{448}(p)}{k}$, with reconstruction error $|\sum - S| \approx 10^{-7}$.
- **Phase 9F/9G Guided-Crop & Selective Margin:** $m(x) = s_{(1)}(x) - s_{(2)}(x)$ from raw `LogisticRegression.decision_function`, displayed iff $m(x) \ge c_{\text{inner}}$ (`90%` inner-OOF target).

