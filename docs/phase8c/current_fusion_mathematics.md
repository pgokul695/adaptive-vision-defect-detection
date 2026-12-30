# Exact Mathematical Formulation of the Current Stage 2 Pipeline

## 1. Feature Extraction & Paired Normal Banks (`model/stage2/phase8b_run.py`)
For input image $I \in \mathbb{R}^{3 \times 448 \times 448}$ (`PairedTransform(profile="test", image_size=448)`, direct bilinear resize, ImageNet normalization):
- **CNN branch** (frozen `timm` `resnet50.a1_in1k`, ImageNet-1k): 4-scale feature maps $\{F_s^{\text{CNN}}(I)\}_{s=0}^3$ at grids $(112\times 112, 56\times 56, 28\times 28, 14\times 14)$ and channels $(256, 512, 1024, 2048)$.
- **Transformer branch** (frozen `timm` `swin_tiny_patch4_window7_224.ms_in1k`, ImageNet-1k, 448×448 input with window/positional interpolation): 4-scale feature maps $\{F_s^{\text{Swin}}(I)\}_{s=0}^3$ aligned to $(112\times 112, 56\times 56, 28\times 28, 14\times 14)$ and channels $(96, 192, 384, 768)$.
- **Paired `B_16384` bank:** At each scale $s$, $16{,}384$ spatial patch locations (`sel_b`) are subsampled identically from `train_nominal` images for both CNN ($B_s^{\text{CNN}}$) and Swin ($B_s^{\text{Swin}}$).
- **Scalar-mean normalization:** For each $(c, s, b)$, $\mu_{c,s,b}$ is the leave-one-image-out mean of minimum squared Euclidean distances across `train_nominal`:
  $$d_{s,b}(p) = \frac{\min_{k \in B_s^b} \| q_{s,b}(p) - B_s^b[k] \|_2^2}{\mu_{c,s,b}}$$

## 2. Scale Aggregation, Adaptive Gate & Fusion Mechanism
In `extract_branch_features_and_gates` and `score_arm_maps` (`phase8b_run.py` lines 187–245):
- **Scales $s \in \{0, 1, 3\}$ (`112×112`, `56×56`, `14×14`):** All fused arms (`FIXED_0010_NN`, `STATIC_BALANCED`, `D_RELIABILITY_BALANCED`, `D_MEAN_S2`, `D_SHUFFLED_S2_LABEL_FREE`) use **Swin only**:
  $$M_{013}(x) = \frac{1}{4}\sum_{s \in \{0,1,3\}} \text{Resize}_{448}^{\text{bilinear}}\big(d_{s,\text{Swin}}\big)(x)$$
- **Scale $s = 2$ (`28×28`, 25% of map weight):** `PerPatchScale2Gate` (`phase6g_models.py`) computes $\alpha_2(p) \in (0, 1)$ from L2-normalized local descriptors and $\log(1 + d_{2,b}(p))$:
  $$\alpha_2(p) = \sigma\big(\text{MLP}([\hat{q}_{2,\text{CNN}}(p),\; \hat{q}_{2,\text{Swin}}(p),\; \log(1+d_{2,\text{CNN}}(p)),\; \log(1+d_{2,\text{Swin}}(p))])\big)$$
  Then `score_arm_maps` forms:
  $$M(x) = M_{013}(x) + \frac{1}{4}\,\text{Resize}_{448}^{\text{bilinear}}\big(\alpha_2 \odot d_{2,\text{CNN}} + (1-\alpha_2) \odot d_{2,\text{Swin}}\big)(x)$$
- **Image-level score:** $S(I) = \max_{x \in 448 \times 448} M(x)$.

## 3. Classification of Fusion Mechanism
1. **What it actually is:** **Distance-level adaptive fusion at scale 2 only (25% weight)**, computed *after* independent nearest-neighbor search in each branch (`d_{2,CNN}` and `d_{2,Swin}` are minimized independently over $B_2^{\text{CNN}}$ and $B_2^{\text{Swin}}$).
2. **What it is NOT:** It is **not** feature-level adaptive fusion (no joint CNN–Swin feature representation or cross-attention enters the NN metric), **not** multi-scale adaptive fusion (scales 0, 1, 3 are fixed Swin-only), and **not** even jointly indexed reference selection (unlike `Scale2AdaptiveHead.fuse_scale2`, `phase8b_run.py` minimizes each branch separately).
3. **Methodology alignment:** It preserves explicit spatial gating $\alpha_2(p)$ and explainable branch evidence, but restricts adaptive fusion to 25% of the distance sum on weak ImageNet-1k backbones with a noisy `max` image aggregator.

