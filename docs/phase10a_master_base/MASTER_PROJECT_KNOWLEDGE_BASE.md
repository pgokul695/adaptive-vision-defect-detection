# Master Project Knowledge Base — DefectLens (`S0_58`)

**Human Evaluation:** `NOT CONDUCTED` | **Default Production Endpoint:** `POST /v2/predict` (`P0`) | **Opt-In Preview:** `v3` (`OFF` by default)

## Table of Contents

- [Executive Summary](#executive-summary)
- [01. Project Overview](#01-project-overview)
- [02. Literature and Research Gap](#02-literature-and-research-gap)
- [03. System Architecture](#03-system-architecture)
- [04. Datasets and Methodology](#04-datasets-and-methodology)
- [05. Mathematical Foundations](#05-mathematical-foundations)
- [06. Research Evolution and Ablations](#06-research-evolution-and-ablations)
- [07. Final Model and Benchmarks](#07-final-model-and-benchmarks)
- [08. Explainability](#08-explainability)
- [09. Software Implementation](#09-software-implementation)
- [10. Contributions and Discussion](#10-contributions-and-discussion)
- [11. Report Blueprint](#11-report-blueprint)
- [12. Presentation Blueprint](#12-presentation-blueprint)
- [13. Viva Question Bank](#13-viva-question-bank)
- [14. Resources and Effort](#14-resources-and-effort)
- [Claims and Limitations](#claims-and-limitations)
- [Glossary](#glossary)
- [Reproduction](#reproduction)

---

# Executive Summary — DefectLens (`S0_58`)

**Recommended Project Title:** Multi-Scale CNN–Vision Transformer Surface Defect Detection with Normal-Only Calibration, Deterministic Explainability, and Guided-Crop Typing  
**Human Evaluation:** `NOT CONDUCTED` | **Production Default:** `POST /v2/predict` (`P0`); `v3` (`S0_58`) is opt-in (`OFF` by default).

## Key Findings
1. **Primary Detector (`S0_58`, `eligible_14` MVTec AD1, `1,683` test images):** Frozen `ResNet-50` (`112×112`) + `DINOv2 ViT-S/14` (`[6, 11, 9]`) at `448×448`, `16,384`-patch `FP32` banks, `N2` empirical tail-rank normalization, `top-2,008` pooling, and rank-58-of-59 strict `>` calibration achieved **`1,173 / 1,228` TP (`95.52%` pooled recall)**, **`16 / 455` FP (`3.52%` pooled FPR)**, **`98.65%` precision**, **`97.06%` F1**, **`0.992170` macro AUROC**, and **`10 / 14`** products individually meeting `>=90%` recall at `<=5%` FPR. (`additional_9`: `779/791 TP, 9/293 FP`; `dev_5`: `394/437 TP, 7/162 FP`; `toothbrush` separate `S0_TOOTHBRUSH_ALT_29_25`: `30/30 TP, 2/12 FP`.)
2. **Adaptive Gating Negative Result:** Synthetic-supervised spatial gating (`D_RELIABILITY_BALANCED`, `G2`, `Q6 T=2`) consistently underperformed matched static equal-weight fusion (`Q6 T=2` trailed `Q2_EQUAL_STATIC` by `-0.020395` macro Def-Img AP on `dev_5`).
3. **External VisA (`G3_J3`, Rank 57/59, `2,162` images):** `773 / 1,200` TP (`64.42%` recall), `47 / 962` FP (`4.89%` FPR), `0.9286` macro AUROC — confirms cross-dataset domain gap.
4. **Routing, Explainability & Guided-Crop Typing:** Stage 1 routing achieved `1,682 / 1,683` (`99.94%`) with `0` alarm flips (`1,172 / 1,228` joint); Phase 9B additive top-`2,008` explainer achieved `1,683 / 1,683` (`100%`) numerical validity; `F2` guided-crop typing raised joint OOF typing from `594/1,228` (`P0`) and `736/1,228` (`F0`) to **`871/1,228` (`70.93%`)**, yet failed the `>=90%` at `>=50%` selective display screen (`86.12%` at `26.66%` cov), so `v3` keeps `typing_status="not_run"`.

---

# 01. Project Overview

## Recommended Academic Project Title
**Multi-Scale CNN–Vision Transformer Surface Defect Detection with Normal-Only Calibration, Deterministic Explainability, and Guided-Crop Typing**

## Original Project Title & Scope (Historical)
- **Original Title:** *Adaptive Vision Defect Detection: Hierarchical Adaptive Fusion of CNNs and Vision Transformers for Explainable Industrial Surface Defect Detection* (`README.md`).
- **Original Proposed Scope:** A three-stage inspection system ("DefectLens") combining:
  - Stage 1: Multi-product category router (`closed_set_router.joblib`),
  - Stage 2: Learned spatially adaptive CNN (`ResNet-50`) + Vision Transformer (`Swin-Tiny`) fusion anomaly detector,
  - Stage 3: Localized defect-type subclassifier,
  - Explainability: Grad-CAM, Attention Rollout, Fusion Gate Importance, and Google Gemini multimodal natural-language reasoning.
- **Evidence-Supported Final Architecture:** Controlled ablations (Phases 6H–6M, 8B–8H) established that learned synthetic-supervised spatial gating did not outperform matched static fusion on real defects (`D_RELIABILITY_BALANCED` trailed `D_MEAN_S2` by `-0.01366` native Pixel AP on `dev_5`, and `Q6 T=2` trailed `Q2_EQUAL_STATIC` by `-0.020395`). Conversely, replacing the scale-2 Swin branch with self-supervised **DINOv2 ViT-S/14** blocks `[6, 11, 9]`, applying per-scale **N2** empirical tail-rank normalization, **top-2,008** (1%) score pooling, and **rank-58-of-59** strict `>` normal-only calibration (`S0_58`) achieved **`95.52%` pooled recall at `3.52%` pooled FPR** (`1,173/1,228 TP`, `16/455 FP`) across `14` eligible MVTec AD1 products. Stage 3 typing (`F2`, `70.93%` joint) remains disabled (`typing_status="not_run"`) after failing the selective-display screen (`86.12%` precision at `26.66%` coverage vs. `>=90%` at `>=50%`), and Gemini XAI was halted after `8/8` (`7B.1`) and `1/2` (`7B.2`) truncation/503 failures in favor of deterministic additive top-`k` explanations (`100%` numerical validity across `1,683` cases).

---

## Abstracts

### 150-Word Abstract
Industrial surface inspection requires high defect recall at low false-alarm rates without relying on scarce defect labels during training. This project investigates a three-stage defect inspection pipeline built around frozen multi-scale CNN (`ResNet-50`) and Vision Transformer (`Swin-Tiny`, later `DINOv2 ViT-S/14`) representations on MVTec AD1 and VisA. While learned synthetic-supervised spatial adaptive gates failed to surpass matched static fusion on real defects, replacing scale-2–3 Swin features with intermediate `DINOv2 ViT-S/14` blocks, empirical tail-rank (`N2`) normalization, top-1% (`k=2,008`) pooling, and rank-58-of-59 normal-only calibration (`S0_58`) achieved `95.52%` pooled recall (`1,173/1,228`) at `3.52%` false-positive rate (`16/455`) and `0.9922` macro AUROC across 14 eligible MVTec AD1 categories. Paired with deterministic additive explanations (`100%` verified across `1,683` cases) and a bounded FastAPI/Next.js local preview, this work establishes both where frozen multi-depth CNN–DINOv2 fusion excels and where external transfer (`VisA` `64.42%` recall) and defect typing (`86.12%` selective precision) remain limited.

### 250-Word Abstract
Automated optical inspection in manufacturing must detect subtle, diverse surface defects using normal-only training data while maintaining strict false-alarm limits (`<=5%` FPR) and interpretable outputs. Starting from a hierarchical adaptive CNN–Swin fusion architecture, we conducted a systematic, protocol-locked empirical investigation across MVTec AD1 (`15` categories) and external VisA (`12` categories). Controlled ablations revealed three decisive bottlenecks in the initial pipeline: raw `max` image pooling diluted localized signals, ImageNet-1k `ResNet-50 + Swin-Tiny` representations missed `25.4%` of real defects on a 5-product development subset, and synthetic-supervised spatial gates failed to transfer reliably to real defects. Addressing representation and calibration directly, the selected `S0_58` architecture pairs frozen `ResNet-50` stage-0 features (`112×112`) with `DINOv2 ViT-S/14` blocks `[6, 11, 9]` (`56×56`, `28×28`, `14×14`), `16,384`-patch `FP32` memory banks, `N2` empirical tail-rank normalization, top-`2,008` spatial pooling, and rank-58-of-59 strict `>` normal-only thresholding. Across `14` eligible MVTec AD1 products (`1,683` test images), `S0_58` achieved `1,173/1,228` true positives (`95.52%` recall), `16/455` false positives (`3.52%` FPR), and `0.992170` macro AUROC, with `10/14` products individually meeting `>=90%` recall at `<=5%` FPR. On sealed external VisA (`G3_J3`, rank 57/59), recall dropped to `64.42%` (`773/1,200`) at `4.89%` FPR (`47/962`). A deterministic Phase 9B explainer verified exact additive top-`k` attribution (`1,683/1,683`), while an `S0_58`-guided crop classifier (`F2`) improved joint typing from `59.93%` to `70.93%` (`+10.99 pp`) yet failed the `>=90%` selective precision screen (`86.12%` at `26.66%` coverage) and remains disabled (`typing_status="not_run"`).

### 350-Word Abstract
Visual surface defect detection in industrial quality control demands high defect sensitivity (`>=90%` recall), tight false-alarm control (`<=5%` FPR), normal-only training, and faithful explanations under modest single-GPU compute (`4 GB` VRAM). This project documents the end-to-end design, empirical evolution, and software realization of **DefectLens**, a multi-stage inspection system evaluated on MVTec AD1 and VisA. Initially conceived around learned spatially adaptive gating between `ResNet-50` and `Swin-Tiny` branches, controlled experiments (Phases 6H–6M, 8B–8H) demonstrated that synthetic-supervised spatial gates saturated on simple cues and underperformed matched equal-weight static fusion (`Q6 T=2` trailed `Q2_EQUAL_STATIC` by `-0.020395` macro Pixel AP on `dev_5`). Guided by representation bottleneck audits, we replaced scale-2–3 Swin features with frozen self-supervised `DINOv2 ViT-S/14` intermediate blocks (`[6, 11, 9]`) alongside `ResNet-50` (`112×112`), introduced per-scale median/MAD (`N1`) and empirical tail-rank (`N2`) normalizations, and replaced raw `max` pooling with top-1% (`k=2,008` of `448×448`) mean pooling. Under strict rank-58-of-59 normal-only calibration (`S0_58`), frozen evaluation on `14` eligible MVTec AD1 products (`1,683` images, `toothbrush` separated due to `n_cal=29` alternate recipe) yielded `1,173/1,228` TP (`95.52%` pooled recall, `96.50%` macro recall), `16/455` FP (`3.52%` pooled FPR, `4.13%` macro FPR), and `0.992170` macro AUROC (`779/791` TP, `9/293` FP on the `additional_9` transfer subset). On sealed external VisA (`2,162` images, rank 57/59), the `G3_J3` detector attained `773/1,200` TP (`64.42%` recall) and `47/962` FP (`4.89%` FPR), confirming cross-dataset domain gap. Integrating `S0_58` with the Phase 2 `MobileNetV3-Small` closed-set router achieved `1,682/1,683` (`99.94%`) routing accuracy with zero alarm-decision changes (`1,172/1,228` joint product+alarm). For explainability, LLM generation (`Gemini`) suffered truncation and `503` failures during preflight, prompting a deterministic additive top-`k` explainer (`100%` numerical validation across `1,683` cases; human evaluation not conducted). Finally, while `S0_58`-guided crop typing (`F2`) raised out-of-fold joint typing from `59.93%` to `70.93%` (`+10.99 pp` over full-image `F0`), nested CV selective display reached `86.12%` precision at `26.66%` coverage, below the `>=90%` at `>=50%` criterion; consequently, the opt-in `/v3/predict` and `/v3/predict/auto` endpoints keep `typing_status="not_run"` behind bounded queueing, `flock` GPU ownership, and idempotent credit accounting.

---

## Industrial Motivation, Problem Definition & Limitations of Existing Systems
- **Industrial Motivation:** Manual visual inspection is fatiguing, inconsistent, and slow; supervised defect classifiers fail on rare or unseen defect types and cannot collect balanced defect datasets prior to production ramp-up.
- **Problem Definition:** Given only normal (defect-free) reference images per product and an unlabeled test image, (1) identify the product (optional closed-set routing), (2) decide whether the specimen is anomalous under a normal-only calibrated `<=5%` FPR operating point, (3) localize anomalous regions in original image coordinates, and (4) provide faithful, grounded numerical/textual evidence without fabricating unsupported probabilities or defect classes.
- **Existing-System Limitations:** Single-backbone ImageNet models miss fine textures/tiny scars; naive `max` pooling amplifies isolated normal-background spikes; global thresholds fail across heterogeneous categories; and unconstrained VLM/LLM explanations risk hallucinating confidence percentages, masks, or unseen defect causes.

## Research Questions, Objectives, Scope & Outcomes
- **Primary Research Questions:**
  1. Does learned synthetic-supervised spatial adaptive CNN–Transformer gating outperform matched static fusion on real industrial defects? *(Answered: No — negative result across Phases 6H–6M, 8B, 8H, 8Q.2.)*
  2. Does pairing `ResNet-50` fine features with self-supervised `DINOv2` intermediate blocks, `N2` normalization, top-1% pooling, and normal-only rank calibration achieve `>=90%` recall at `<=5%` FPR across MVTec AD1? *(Answered: Yes on pooled `eligible_14` — `95.52%` recall at `3.52%` FPR, `10/14` products individually.)*
  3. Does `S0_58` preserve parity under automatic product routing, and does `S0_58`-guided cropping enable reliable defect-type display? *(Answered: Routing preserves `1,173/1,228` alarms at `99.94%` routing accuracy; `F2` guided crops boost typing `+10.99 pp` to `70.93%` but fail the `>=90%` selective-display screen, so typing stays `not_run`.)*
- **Non-Technical Evaluator Explanation:** Think of the system as a careful quality-control inspector who first memorizes what thousands of small patches of *good* products look like at four zoom levels. When a new part arrives, it compares every patch of the new part to its memory of good parts, highlights the most unusual 1% of patches, and flags the part only if its score strictly exceeds the 58th-worst score seen on 59 known-good calibration parts. It explains *which pixels drove the score* using exact arithmetic, rather than guessing a defect name when it is not confident enough.

---

# 02. Literature Review and Research Gap

## 1. Protocol & Comparison Caveat
Published metrics summarized in `tables/literature_comparison.csv` reflect **author-reported** MVTec AD numbers under standard 15-category official splits (often with `WideResNet-50-2` or `DINOv2-B/14`, Gaussian smoothing, and multi-patch neighborhood pooling). They must **not** be directly equated with our 5-product hard development subset (`screw`, `cable`, `grid`, `capsule`, `wood`) or our strict normal-only rank-58 calibration protocol without matched evaluation conditions.

## 2. Core Literature Families Reviewed
1. **Patch Memory-Bank & Nearest-Neighbor Methods (PatchCore, PaDiM):**
   - *PatchCore* (Roth et al., CVPR 2022) extracts mid-level `WideResNet-50-2` features, builds a greedy coreset memory bank, and scores via locally aggregated nearest-neighbor distances (`0.991–0.996` reported image AUROC). Relevant directly to our `P0` baseline and `S0_58` memory-bank pipeline.
   - *PaDiM* (Defard et al., ICPR 2021) models per-location multivariate Gaussians (`~0.95–0.98` reported image AUROC), efficient but sensitive to spatial misalignment (e.g., `screw`).
2. **Distillation, Student-Teacher & Discriminative Synthesis (EfficientAD, RD4AD, SimpleNet, DRAEM):**
   - *EfficientAD* (Batzner et al., WACV 2024), *RD4AD* (Deng & Li, CVPR 2022), *SimpleNet* (Liu et al., CVPR 2023), and *DRAEM* (Zavrtanik et al., ICCV 2021) achieve strong standard-split AUROC (`~0.98–0.998`), but student-teacher/UNet training couples representation learning to synthetic anomaly distributions — a key failure mode we observed directly when synthetic-supervised spatial gates failed to transfer to real defects.
3. **Self-Supervised Vision Transformer & Unified Methods (AnomalyDINO, Dinomaly, UniAD, WinCLIP, AnomalyCLIP):**
   - *AnomalyDINO* (Damm et al., WACV 2025) and *Dinomaly* (Guo et al., CVPR 2025) demonstrate that self-supervised `DINOv2` (`LVD-142M`) representations capture fine semantic and structural anomalies far better than ImageNet-1k supervised backbones (`ResNet-50`/`Swin-T`). Our Phase 8E–8G ablations directly confirmed this: replacing scale-2–3 Swin features with `DINOv2 ViT-S/14` blocks `[6, 11, 9]` unlocked `0.9922` macro AUROC on `eligible_14`.
4. **CNN–Transformer Fusion, Adaptive Gating, Calibration & Explainability:**
   - Multi-scale CNN + Transformer fusion aims to combine high-frequency CNN edge/texture sensitivity (`ResNet-50` `112×112`) with global/mid-level Transformer context (`DINOv2` `56×56`, `28×28`, `14×14`).
   - Normal-only rank calibration (split-conformal / order-statistic thresholding) avoids test-label leakage, while deterministic additive top-`k` explanations eliminate VLM hallucination risk.

## 3. Identified Research Gaps Addressed
1. **Unverified Synthetic-to-Real Gate Transfer:** Prior adaptive fusion designs rarely test whether synthetic-trained spatial gates beat matched static controls (`mean`/`equal` blend) on real defects. We tested this explicitly with shuffled-gate, product-mean, and static-blend controls.
2. **Operating-Point vs. AUROC Gap:** High AUROC (`>0.90`) does not guarantee `>=90%` recall at `<=5%` FPR under strict normal-only calibration (`screw` and tiny `<0.5%` defects).
3. **Faithful Explainability Without Hallucination:** VLM narratives frequently fabricate calibrated probabilities or region rules; deterministic additive top-`k` attribution provides auditable, 100% numerically grounded explanations.
4. **End-to-End Routing & Selective Typing:** Evaluating detection, closed-set routing, and out-of-fold typing *jointly* under strict no-leakage accounting reveals bottlenecks invisible in isolated benchmarks.

---

# 03. System Architecture

## A. Original Proposed Research Architecture
Originally specified as a three-stage pipeline (`README.md`, `docs/architecture.md`):
1. **Stage 1 (Product Router):** Closed-set 15-class classifier (`MobileNetV3-Small` + L2-normalized logistic regression).
2. **Stage 2 (Adaptive CNN–Swin Fusion):** Multi-scale `ResNet-50` + `Swin-Tiny` with learned spatial gating (`conv` gate predicting `alpha(x, y) in [0, 1]`) and `max` image pooling.
3. **Stage 3 (Defect Typing):** Localized defect-type subclassifier on detected anomalies.
4. **Explainability & Application:** Grad-CAM, Attention Rollout, Gate Importance, Gemini multimodal reasoning, FastAPI backend, and Next.js DefectLens dashboard.

## B. Experimental Research Architecture Evolution
- **Phases 6G–6M:** Tested reliability-supervised spatial gating (`D_RELIABILITY_BALANCED`), size-balanced synthetic streams, pooled cross-scale context (`M_POOL`), and local cross-attention (`M_ATTN`). None surpassed matched static fusion on real AD1 defects (`Phase 8B.2`: `D_RELIABILITY_BALANCED` trailed `D_MEAN_S2` by `-0.013660` AP).
- **Phases 8C–8H:** Identified representation and aggregation bottlenecks; introduced median/MAD (`N1`) and empirical tail-rank (`N2`) normalizations, top-1% (`k=2,008`) pooling, and replaced scale-2–3 Swin features with `DINOv2 ViT-S/14` blocks `[6, 11, 9]`. Tested learned CNN–DINOv2 spatial gate `G2` (`Phase 8H`) and multi-res gate `Q6 T=2` (`Phase 8Q.2`): both trailed matched static baselines (`G3` / `Q2_EQUAL_STATIC`).
- **Phases 8I–8X:** Froze `G3` + `N2` + `S1` top-2,008 + rank-58-of-59 normal-only calibration as **`S0_58`** (`eligible_14`), evaluated `Q2` equal-blend localization (`dev_5`), and separated `toothbrush` (`S0_TOOTHBRUSH_ALT_29_25`).

## C. Final Implemented Architecture (15 Stages & Endpoint Matrix)

| Endpoint | Default? | Stage 1 Router | Stage 2 Detector | Stage 3 Typing | XAI |
|---|---|---|---|---|---|
| **`POST /v2/predict`** | **YES (Default)** | `AD1LivePipeline` (`closed_set_router.joblib`) | `P0` (`ResNet-34` / `P0` 224×224 banks) | Linear SVM (5-view TTA) | Display overlay only |
| **`POST /v3/predict`** | Opt-in (`ENABLE_V3_PREDICT=False`) | User-supplied (`14` eligible, no `toothbrush`) | **`S0_58`** (`S058Adapter`, 448×448, FP32 banks) | **`not_run`** | Phase 9B additive top-2,008 |
| **`POST /v3/predict/auto`** | Opt-in (`ENABLE_V3_AUTO_ROUTE=False`) | `CategoryClassifier.load` (`closed_set_router.joblib`); abstains on `toothbrush`/unsupported | **`S0_58`** (`S058Adapter`, original-res RGB) | **`not_run`** | Phase 9B additive top-2,008 |

### Stage-by-Stage Specification of the Final `S0_58` Pipeline
1. **Image Acquisition & Bounded Validation** (`backend/app/api/routes/predict_v3.py`): `_read_bounded_upload` (`64 KiB` chunks, max `10 MiB`), `_validate_image_bytes` (`<= 1` frame, `<= 4096 × 4096`, `<= 16,777,216` px, `im.verify()` + `im.load()`).
2. **Decoding & Orientation** (`_run_v3_sync`, `_run_v3_auto_sync`): `ImageOps.exif_transpose(im).convert("RGB")` ensures original image, `orig_hw`, and overlay share identical orientation.
3. **Product Routing** (`model/category_classifier/classifier.py`): `CategoryClassifier.load("runs/phase2/artifacts/closed_set_router.joblib")`, `PairedTransform(INFERENCE, 224)`, `mobilenetv3_small` `final_gap`, `l2_norm=True`, 15-class logistic regression (`rejection_threshold=None`). Abstains (`status="abstained"`, `0` net charge) if `toothbrush` or not in `ELIGIBLE_14`.
4. **Product-Specific Detector Admission** (`S058Adapter`, `model/stage5/s0_58_adapter.py`): Cross-process `fcntl.flock` GPU ownership + `BoundedInferenceQueue` (`1` active, `<=2` waiting, `HTTP 503 + Retry-After: 5`).
5. **Multi-Scale Feature Extraction** (`S058Adapter.predict`): `448×448` ImageNet-normalized input; Scale 0: frozen `ResNet-50` (`resnet50`) stage-0 (`112×112×256`, `.contiguous().half().float()`); Scales 1–3: frozen `DINOv2 ViT-S/14` (`vit_small_patch14_dinov2.lvd142m`) blocks `[6, 11, 9]` (`32×32×384` aligned to `[56×56, 28×28, 14×14]`, `.contiguous().half().float()`).
6. **Normal Reference Memory Banks**: Per-product `FP32` banks (`16,384` patches at scales `0–2`, `4,900` at scale `3`), LRU cache (`max_resident_products = 4`).
7. **Distance Computation & Normalization**: Squared Euclidean 1-NN distance (`chunked_min_sq_dist`), scalar variance normalization (`_norm_v`), and `N2` empirical tail-rank normalization (`_n2_apply`).
8. **Multi-Scale Anomaly-Map Fusion**: Fixed equal-weight average (`0.25` per scale) resized bilinearly to `448×448` (`map_448`).
9. **Image-Level Scoring**: Top-1% (`k = 2,008` of `200,704` pixels) mean (`topk_mean_score(map_448, 2008)`).
10. **Product-Specific Thresholding**: Rank-58-of-59 locked calibration normal threshold with strict `>` (`score > tau`).
11. **Localization & Overlay** (`render_display_overlay_jpeg`): Bilinear resize of `map_448` to `(orig_w, orig_h)`, min-max display normalization, `COLORMAP_JET` alpha blend (`max_dim=512`, JPEG quality `85`).
12. **Explainability** (`model/explainability/s0_58_explainer.py`): Deterministic additive top-2,008 evidence (`kth_cutoff`, `ties_at_kth_cutoff`, connected components, `>= 0.85 * peak` display bbox, `scale_attribution_status = "UNAVAILABLE"`).
13. **Defect Typing**: `typing_status = "not_run"` (`F2` guided-crop research prototype only).
14. **API Response**: Sanitized `PredictV3Response` / `PredictV3AutoResponse` with idempotent `consume_credits` / `refund_credits_once`.
15. **Dashboard Presentation**: Opt-in Next.js `InspectPage` + `InspectionV3ResultView` (`Model-selected product`, `Change product` invalidation, aspect-preserved overlay toggle/opacity, collapsible technical details).

---

# 04. Datasets and Experimental Methodology

## 1. Dataset & Evaluation Population Register

| Population | Products | Train / Fit Normals | Calibration Normals | Test Defective | Test Normal | Total Test | Exposure Status |
|---|---:|---:|---:|---:|---:|---:|---|
| **`dev_5`** (`screw, cable, grid, capsule, wood`) | 5 | 1,036 (`rebuilt_fit`) | 295 (`59 × 5`) | 437 | 162 | 599 | Previously exposed (AD1) |
| **`additional_9`** (`bottle, carpet, hazelnut, leather, metal_nut, pill, tile, transistor, zipper`) | 9 | 1,568 | 531 (`59 × 9`) | 791 | 293 | 1,084 | Previously exposed (AD1) |
| **`eligible_14`** (`dev_5 + additional_9`) | 14 | 2,604 | 826 (`59 × 14`) | 1,228 | 455 | 1,683 | Previously exposed (AD1) |
| **`toothbrush`** (`S0_TOOTHBRUSH_ALT_29_25`) | 1 | 25 | 29 (`+6 val_nominal` reserved) | 30 | 12 | 42 | Previously exposed (AD1), separate recipe |
| **VisA (`G3_J3`, Phase 8K)** | 12 | 8,242 | 708 (`59 × 12`) | 1,200 | 962 | 2,162 | Project-level holdout (sealed once) |
| **MVTec AD2** | — | — | — | — | — | — | **Closed / Never accessed** in Phase 8–10A |

## 2. Why `toothbrush` Cannot Use the `S0_58` Recipe
MVTec AD1 `toothbrush` has only **60** official training normals (`val_nominal = 6` reserved). Reserving `59` calibration normals as required by `S0_58` would leave only `1` fitting image, whereas `S0_58` requires sufficient fit normals to populate `16,384`-patch memory banks. Therefore, Phase 8X evaluated `toothbrush` separately under `S0_TOOTHBRUSH_ALT_29_25` (`25` fit normals, `29` calibration normals, rank `29/29` strict `>`, `tau = 4.366484`), yielding `30/30` TP and `2/12` FP (`16.67%` FPR). It is permanently excluded from `eligible_14` and disabled in `v3`.

## 3. Leakage Prevention & Group-Disjoint Cross-Validation
- **One-Class Normal Fitting:** Memory banks (`16,384` patches at scales `0–2`) and `N2` normalizers exclude every calibration and test image; `N2` empirical ranks are computed with leave-one-source-out (`LOSO`) exclusion during fitting.
- **Stage 3 Typing (`Phase 4A–9G`):** Evaluated via 5-fold `StratifiedGroupKFold(random_state=42)` across `1,228` defects (`72` classes, `0` group leaks across folds). Scaling (`StandardScaler`) and nested margin cutoffs (`Phase 9G`) are fitted strictly inside each training fold.
- **Threats to Validity:** Repeated AD1 development exposure (`eligible_14` is exposed-data replay, not independent validation); `90/5` individual product failures (`4/14` fail: `screw`, `carpet`, `wood`, `zipper`); VisA domain shift (`64.42%` recall); and unknown ImageNet/LVD-142M pretrained-backbone overlap.

---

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

---

# 06. Research Evolution and Ablation Studies

## 1. Narrative Arc: From Learned Spatial Gating to Fixed Multi-Depth `S0_58`
1. **Stage 1 Routing & `P0` Baseline (Phases 2–5B.1):** Established `closed_set_router.joblib` (`1,724/1,725` on AD1 `test_final` after fixing `l2_norm=True` on `missing_cable/006.png -> metal_nut`) and `P0` 224×224 PatchNN (`59%` recall, `0.9062` macro AUROC).
2. **Adaptive CNN–Swin Gate Experiments (Phases 6G–6M, 8B–8B.2):** Investigated reliability-supervised spatial gating (`D_RELIABILITY_BALANCED`), size-balanced synthetic training (`6J`), pooled context (`6K`), and local cross-attention (`M_ATTN`, `6M`). Native-resolution rescoring (`Phase 8B.2`) proved that `D_RELIABILITY_BALANCED` underperformed matched `D_MEAN_S2` (`-0.013660` macro per-image Pixel AP, 95% CI `[-0.019807, -0.007775]`), and no arm met `90/5`.
3. **Representation & Pooling Breakthrough (Phases 8C–8J):**
   - `Phase 8C` diagnosed `25.4%` representation misses in `ResNet-50 + Swin-T` and `+0.0455` AUROC gain from `top_1pct_mean` over raw `max`.
   - `Phase 8D` introduced `N2` empirical tail-rank normalization + `S1` top-2,008 pooling (`N2_G0_S1` reached `0.9204` AUROC).
   - `Phase 8E–8G` replaced scale-2–3 Swin features with `DINOv2 ViT-S/14` blocks `[6, 11, 9]` (`G3`), jumping to `0.976`+ AUROC on `dev_5`.
   - `Phase 8H` tested a learned CNN–DINOv2 spatial gate (`G2`), which trailed fixed `G3` (`397/23` vs `399/19`).
   - `Phase 8I–8J` increased calibration support from `6` to `59` normals (`J3`: `403 TP / 17 FP` on `dev_5`).
4. **Multi-Resolution Localization & Stricter Calibration (Phases 8M–8X):**
   - `Phase 8N–8Q.2` tested 2×2 tiled `896×896`, overlapping `3×3` `896×896` (`C_OVERLAP_896`), and multi-resolution adaptive gate `Q6 T=2`. `Q2_EQUAL_STATIC` (`0.5*A_448 + 0.5*C_896`) achieved `0.786025` macro Def-Img AP on `403` `A`-detected `dev_5` defects (`0.771985` on all `437`), outperforming `Q6 T=2` by `+0.020395`.
   - `Phase 8T–8X` locked rank-58-of-59 (`S0_58`) across `dev_5` (`394/437 TP, 7/162 FP`), `additional_9` (`779/791 TP, 9/293 FP`), `eligible_14` (`1,173/1,228 TP, 16/455 FP`), and `toothbrush` (`S0_TOOTHBRUSH_ALT_29_25`, `30/30 TP, 2/12 FP`).
5. **External Validation, XAI, Local Integration & Typing (Phases 8K, 7A–7C.1, 9A–9G):**
   - `Phase 8K` sealed external VisA (`G3_J3`: `773/1,200 TP, 47/962 FP, 64.42%` recall, `0.9286` AUROC).
   - `Phase 9A–9G` verified `1,683`-image `S0_58` parity, 100% additive XAI validity, local `/v3/predict` + `/v3/predict/auto` (`1,682/1,683` routing), `F2` guided-crop typing (`871/1,228`), and selective-display screen failure (`86.12%` at `26.66%`).

---

# 07. Final Model and Verified Benchmark Results

## 1. Primary Detector (`S0_58`)
- **Architecture:** Frozen `ResNet-50` stage 0 (`112×112×256`) + `DINOv2 ViT-S/14` blocks `[6, 11, 9]` (`56×56`, `28×28`, `14×14`, `384`-d) at `448×448` input; `16,384`-reference `FP32` banks (`4,900` at scale 3); `N2` empirical tail-rank normalization; fixed equal-weight (`0.25`) fusion; top-`2,008` (1%) mean pooling; rank-58-of-59 strict `>` normal-only thresholding.
- **Transfer First (`additional_9`, 9 products, 1,084 images):** `779 / 791` TP (`98.48%` recall), `9 / 293` FP (`3.07%` FPR), `0.998761` macro AUROC, `0.991341` macro pAUROC@0.05, `7 / 9` meeting `90/5`.
- **Development Subset (`dev_5`, 5 products, 599 images):** `394 / 437` TP (`90.16%` recall), `7 / 162` FP (`4.32%` FPR), `0.979267` macro AUROC, `0.942853` macro pAUROC@0.05, `3 / 5` meeting `90/5`.
- **Combined (`eligible_14`, 14 products, 1,683 images):** **`1,173 TP / 55 FN / 16 FP / 439 TN`**; pooled recall **`95.52%`** (`[94.22%, 96.54%]`), pooled FPR **`3.52%`** (`[2.18%, 5.64%]`), precision **`98.65%`**, specificity **`96.48%`**, F1 **`97.06%`**, accuracy **`95.78%`**, macro AUROC **`0.992170`**, macro pAUROC@0.05 **`0.974024`**, **`10 / 14`** products individually meeting `90/5`.
- **Separately Reported `toothbrush` (`S0_TOOTHBRUSH_ALT_29_25`, 42 images):** `30 / 30` TP (`100.00%` recall), `2 / 12` FP (`16.67%` FPR). Never merged into `S0_58`.

## 2. Sealed External VisA (`G3_J3`, Rank 57 of 59, Phase 8K)
- `2,162` test images (`1,200` defective, `962` normal) across `12` VisA products under rank-57-of-59 strict `>` (`G3_J3`, **not** `S0_58` rank-58): **`773 / 1,200` TP (`64.42%` recall)**, **`47 / 962` FP (`4.89%` FPR)**, **`0.9286` macro AUROC** (`0.9193` pooled AUROC). Simultaneous `>= 90%` at `<= 5%` NOT MET.

## 3. Automatic Product Routing (`Phase 9D`)
- `1,682 / 1,683` (`99.94%`) routing accuracy (`0` abstentions; `missing_cable/006.png -> metal_nut`), **`0` alarm decision flips** (`1,173 TP / 55 FN / 16 FP / 439 TN`), and **`1,172 / 1,228` (`95.44%`)** joint product+detection recall.

## 4. Multi-Resolution Localization (`Q2_EQUAL_STATIC`, `dev_5` Only, Phase 8Q.2)
- `0.5 * A_448 + 0.5 * C_OVERLAP_896` achieved **`0.786025`** macro Def-Img AP on the `403` rank-57 `A`-detected `dev_5` defects and **`0.771985`** on all `437` `dev_5` defects (`0.673652` native Pixel AP, `0.877812` AUPRO@0.05). Not attributed to rank-58 `S0_58`, `additional_9`, or `v3`.

## 5. Defect Typing (`Phases 9E–9G`, Supervised OOF)
- Historical `P0` joint typing: **`594 / 1,228`** (`48.37%`).
- Full-image routed `S0_58` (`E3`/`F0`): **`736 / 1,228`** (`59.93%`).
- `S0_58`-guided crop `F2`: **`871 / 1,228`** (`70.93%` joint, `871 / 1,172 = 74.32%` conditional, `+10.99 pp` vs `F0`, `+18.08 pp` vs `F1` control crop).
- `F2` selective display (`Phase 9G` nested CV): **`273 / 317`** (`86.12%` precision) at `317 / 1,189` (`26.66%` coverage) — **failed** `>= 90%` at `>= 50%` screen; typing remains disabled (`typing_status = "not_run"`).

---

# 08. Explainability and Interpretability

## 1. Evolution of Explainability in DefectLens
- **Historical XAI (`v1`):** Grad-CAM on CNN, Attention Rollout on Swin, Fusion Gate Importance (`alpha`), and Google Gemini multimodal reasoning.
- **Gemini XAI Pilot (`Phases 7B–7B.2C`):** In `Phase 7B.1`, `0/16` Gemini requests succeeded (`MAX_TOKENS` truncation and service errors); in `Phase 7B.2`, Flash-Lite produced `1` schema-valid response rejected by the grounding validator (`"above 85 percent"` ambiguity) and Helium returned `503`. External LLM generation was halted and replaced by deterministic evidence-backed explanations.
- **Human Evaluation Status:** Reviewer kits (Phases 7C–8Z) were packaged and audited, but **`Human evaluation = NOT CONDUCTED`**.

## 2. Phase 9B Deterministic `S0_58` Explainer (`model/explainability/s0_58_explainer.py`)
- **Additive Top-k Score Decomposition:** Exact reconstruction $S(I) = \frac{1}{2008} \sum_{p \in \text{Top-}2008} A_{448}(p)$ (`max_abs_reconstruction_diff <= 1e-6`).
- **Scoring Support vs. Display Region:** Explicitly separates the `2,008` highest-scoring `448×448` pixels (that determine `score`) from the `>= 0.85 * peak` connected component (a visual localization guide, **not** a defect segmentation mask or calibrated probability).
- **Cutoff Ties & Strict `>`:** Reports `kth_cutoff_value`, `ties_at_kth_cutoff`, `tie_ambiguity_disclosed`, and `signed_margin = score - threshold`.
- **Unavailable Scale Attribution:** `scale_attribution_status = "UNAVAILABLE"` — because `S0_58` archives only `map_448` and single-request inference aggregates scales online without exposing per-scale weights in the API contract, scale attribution is never fabricated.
- **Phase 9B Audit (`1,683` cases):** **`1,683 / 1,683` (`100%`)** automated schema and numerical grounding validity. *Caveat:* `100%` numerical validity proves arithmetic faithfulness to the detector, **not** `100%` model accuracy or established human usefulness (`Human evaluation = NOT CONDUCTED`).

---

# 09. Software Engineering and Deployment

## 1. Backend & Frontend Architecture
- **Backend (`backend/app/`):** FastAPI + SQLAlchemy Async ORM + PostgreSQL (isolated SQLite for local tests/smoke) with session-cookie + CSRF and API-key authentication (`Principal`), credit ledger (`CreditTransaction`, `UsageLog`, `SELECT ... FOR UPDATE` row locking).
- **Frontend (`frontend/`):** Next.js 16 (App Router, React 19, Tailwind v4, `shadcn/ui`) with typed `apiFetch` client (`frontend/lib/api.ts`), `InspectionV2ResultView`, `InspectionV3ResultView`, and `InspectPage`.
- **Preserved Production Defaults:** `POST /v2/predict` (`P0`) remains the default when preview flags are OFF (`ENABLE_V3_PREDICT=False`, `ENABLE_V3_AUTO_ROUTE=False`, `NEXT_PUBLIC_ENABLE_V3_PREVIEW=false`, `NEXT_PUBLIC_ENABLE_V3_AUTO_PREVIEW=false`).

## 2. Phase 9C.1–9D.1 Hardening on `/v3/predict` and `/v3/predict/auto`
- **Bounded Upload & Decode Validation:** `64 KiB` chunked read capped at `10 MiB` (`HTTP 413`); pre-decode header limits `1` frame, `4096 × 4096` max dimensions, `16,777,216` max pixels, `im.verify()`, `im.load()`, and `ImageOps.exif_transpose` orientation alignment.
- **Bounded Inference Queue (`BoundedInferenceQueue`):** `1` active GPU job and at most `2` waiting jobs; excess requests rejected immediately with `HTTP 503` and `Retry-After: 5`. Canceled waiting jobs exit before inference with `0` charge; disconnects during active inference hold the GPU slot until worker completion.
- **Cross-Process GPU Ownership (`fcntl.flock`):** Exclusive non-blocking kernel lock acquired before `S058Adapter` allocation (`HTTP 503` if another process holds it; automatic kernel release on process exit; `V3_MAX_RESIDENT_BANKS = 4` LRU cache).
- **Idempotent Accounting:** Unique `charge_reference` and `refund_reference` guards (with `IntegrityError` fallback) ensure `0` net charge for disabled, unauthorized, invalid, oversized, busy, canceled-before-start, abstained (`toothbrush`/unsupported), and server-failed requests (including disconnected active worker failures). *Documented limitation:* hard `SIGKILL` mid-inference has no background reconciliation sweep.

## 3. Measured Latency & Resource Separation (Do Not Extrapolate Production Throughput)
- **Standalone Warmed `S0_58` (`Phase 9A.2`):** `p50 = 339.39 ms`, `p95 = 376.74 ms`, product-switch mean `738.46 ms`, cold start `1.2724 s`, peak VRAM `532.64 MB`, peak RSS `1.859 GiB`.
- **Local Browser Smoke (`Phase 9C.3` manual, `4` uploads):** cold upload `2769.75 ms` API / `2860.31 ms` browser; warmed uploads `395.32–732.97 ms` API / `833.47–852.11 ms` browser.
- **Local Browser Auto Smoke (`Phase 9D.1` auto, `4` uploads):** router `16.48–142.35 ms`, cold API `3161.44 ms` / browser `3400.96 ms`, warmed API `444.27–798.24 ms` / browser `861.09–1457.06 ms`.

---

# 10. Novelty, Contributions, Limitations and Future Work

## 1. Defensible Contributions (By Category)
1. **Algorithmic:** Multi-depth `ResNet-50` (`112×112`) + self-supervised `DINOv2 ViT-S/14` (`[6, 11, 9]`) memory-bank fusion with `N2` empirical tail-rank normalization, top-`2,008` pooling, and rank-58-of-59 strict `>` normal-only calibration (`S0_58`: `95.52%` recall at `3.52%` FPR on `eligible_14`).
2. **Experimental & Methodological:** Rigorous protocol-locked negative-result falsification of synthetic-supervised spatial gating (`D_RELIABILITY_BALANCED`, `G2`, `Q6 T=2`) against matched static, product-mean, and shuffled controls; plus paired `E0–E3` routing/typing evaluation (`Phase 9E–9G`).
3. **Explainability:** Exact additive top-`2,008` numerical explanation with cutoff-tie disclosure and strict separation of scoring support from display regions (`1,683/1,683` verified in `Phase 9B`).
4. **Software Engineering:** Bounded-queue (`1` active + `2` waiting), `flock` GPU-owned, idempotent-accounting `/v3/predict` and `/v3/predict/auto` endpoints with opt-in `Change product` dashboard workflow.
5. **Negative Findings & Lessons:** Stronger self-supervised representations (`DINOv2`) and tail-rank/top-1% aggregation mattered far more than learned synthetic gating; `F2` guided crops boosted typing `+10.99 pp` (`70.93%`) yet selective display (`86.12%` at `26.66%` cov) remains short of deployment thresholds.

## 2. Explicit Discussion Questions
- **Did adaptive fusion beat static fusion?** No — `D_RELIABILITY_BALANCED` trailed `D_MEAN_S2` (`-0.01366` AP), `G2` trailed `G3`, and `Q6 T=2` trailed `Q2_EQUAL_STATIC` (`-0.0204` AP). Thus the final detector `S0_58` is fixed equal-weight fusion, not a learned adaptive gate.
- **Why did `VisA` decline (`64.42%` vs `95.52%`)?** Cross-dataset domain shift, smaller/subtler defects, and rank-57-of-59 (`G3_J3`) vs rank-58-of-59 (`S0_58`) calibration.
- **What blocks production deployment?** `4/14` products (`screw`, `carpet`, `wood`, `zipper`) miss individual `90/5` limits; closed-set router cannot reject unknown products (`rejection_threshold = None`); `typing_status = "not_run"`; human evaluation `NOT CONDUCTED`; and hard `SIGKILL` crash accounting recovery is unimplemented.
- **Future Work:** Independent MVTec AD2 evaluation (when authorized), open-set product rejection, stronger Stage 3 representations for `F2` crops, and human evaluation of Phase 9B explanations.

---

# 11. Academic Report Blueprint & IEEE Paper Outline

## Part A: University B.Tech Project Report Blueprint (~75–90 Pages)

| Ch. | Title | Suggested Pages | Key Content, Equations, Tables & Figures |
|---:|---|---:|---|
| 1 | Introduction | 5–6 | Industrial motivation, problem definition, shift from learned gating to `S0_58`, `fig01`, `fig14` |
| 2 | Literature Survey | 8–10 | PatchCore, PaDiM, EfficientAD, SimpleNet, RD4AD, DRAEM, AnomalyDINO, Dinomaly; `tables/literature_comparison.csv`, `tables/research_gap_matrix.csv` |
| 3 | Problem Definition and Objectives | 4–5 | `>=90%` recall at `<=5%` FPR, normal-only calibration, grounded XAI, objectives vs achieved |
| 4 | System Requirements and Feasibility | 4–5 | Functional/non-functional specs, `4 GB` GTX 1650 VRAM, `<=8 GiB` RSS, bounded queue, `flock` |
| 5 | Proposed Methodology | 8–10 | Multi-scale `ResNet-50 + DINOv2 ViT-S/14`, `N2` normalization, `top-2,008` pooling, rank-58 strict `>`, `fig02`, `fig04–fig08` |
| 6 | System Design and Architecture | 7–8 | 3-stage pipeline, `/v2/predict` vs `/v3/predict` vs `/v3/predict/auto`, `fig03`, `fig13` |
| 7 | Implementation | 8–10 | `S058Adapter`, `BoundedInferenceQueue`, `flock`, idempotent ledger, Next.js UI, `fig24` |
| 8 | Experimental Setup | 6–7 | `dev_5`, `additional_9`, `eligible_14`, `toothbrush` separation, `VisA` (`8K`), 5-fold group-disjoint CV (`9E–9G`), `tables/benchmark_population_register.csv` |
| 9 | Results and Discussion | 12–15 | `S0_58` (`95.52% / 3.52%`, `0.9922` AUROC), `Q2` localization (`0.786025`), `VisA` (`64.42% / 4.89%`), adaptive gate negative results, `F2` typing (`70.93%`) & `9G` screen failure, `fig15–fig22` |
| 10 | Explainable AI and Validation | 5–6 | Phase 9B additive top-`2,008` (`1,683/1,683` valid), Gemini preflight failures (`7B.1/7B.2`), `Human evaluation = NOT CONDUCTED`, `fig12`, `fig23` |
| 11 | Limitations and Future Scope | 3–4 | `4/14` product `90/5` gaps, VisA domain gap, closed-set router, `typing_status=not_run`, AD2 |
| 12 | Conclusion | 2–3 | Summary of verified contributions and honest scope |
| 13 | References | 2–3 | `references/references.bib` (verified per `citation_verification_status.csv`) |
| 14 | Appendices | 6–8 | Protocol locks, discrepancy register, reproduction commands |

## Part B: Compact 6–8 Page IEEE Research Paper Outline
- **Title:** *Frozen Multi-Depth CNN–DINOv2 Fusion with Empirical Tail-Rank Calibration and Additive Attribution for Industrial Surface Defect Detection*
- **Research Question:** Can frozen `ResNet-50 + DINOv2 ViT-S/14` memory-bank fusion with `N2` normalization and normal-only rank calibration outperform synthetic-supervised spatial gating and achieve `>=90%` recall at `<=5%` FPR?
- **Sections:** I. Introduction (`1p`), II. Related Work (`1p`), III. Method (`1.5p`: `S0_58` + `N2` + rank-58 + additive top-`k` XAI), IV. Experiments (`2p`: AD1 `14` products, `dev_5` gate ablations, `VisA` external holdout, `F2` guided-crop typing), V. Limitations & Conclusion (`1p`).

---

# 12. Presentation Blueprints (3 Formats)

## Deck A: 5-Minute Live Demonstration (9 Slides)
1. **Title & Problem** — Industrial defects are rare; normal-only inspection needs `>=90%` recall at `<=5%` FPR. (`fig01`)
2. **Why Adaptive Gates Failed** — Synthetic-supervised spatial gates trailed static equal-weight fusion (`Q6` `-0.0204` AP vs `Q2`). (`fig17`)
3. **Final `S0_58` Architecture** — `ResNet-50` (`112×112`) + `DINOv2 ViT-S/14` `[6, 11, 9]`, `N2`, `top-2,008`, rank `58/59` strict `>`. (`fig04`)
4. **MVTec AD1 Results (`eligible_14`)** — `95.52%` recall (`1,173/1,228`) at `3.52%` FPR (`16/455`), `0.9922` macro AUROC. (`fig15`)
5. **External VisA & `toothbrush` Honesty** — VisA `64.42%` recall (`4.89%` FPR); `toothbrush` separated (`n_cal=29`). (`fig19`)
6. **Deterministic Phase 9B XAI** — Exact additive top-`2,008` evidence (`1,683/1,683` valid); `Human eval = NOT CONDUCTED`. (`fig12`)
7. **Opt-In Auto Routing & `Change product`** — `1,682/1,683` routing; `Change product` clears old score/overlay; `typing_status=not_run`. (`fig13`)
8. **Live Local Demo Walkthrough** — Show `http://127.0.0.1:3104/inspect`, `bottle`/`carpet` rank-58/59, `Change product`. (`fig24`)
9. **Conclusion & Limits** — Strong AD1 detection + bounded local engineering; VisA gap & typing screen remain open.

## Deck B: 15-Minute Department Presentation (16 Slides)
- Slides 1–3: Motivation, Literature Gaps (`PatchCore`, `AnomalyDINO`), Proposed vs Final Evolution (`fig02`, `fig14`).
- Slides 4–7: Stage 1 Router (`fig03`), `S0_58` Multi-Scale Alignment (`fig05`), `FP32` Memory Banks & `N2` (`fig06`, `fig07`), Rank-58 Calibration (`fig08`).
- Slides 8–10: Negative Results on Spatial Gates (`8B.2`, `8H`, `8Q.2`, `fig09`, `fig17`), Overlapping Tiled `Q2` (`fig10`), Representation Breakthrough (`fig16`).
- Slides 11–13: `eligible_14` Per-Product & Tiny Results (`fig15`, `fig18`), VisA External Validation (`fig19`, `fig22`), `F2` Guided-Crop Typing & `9G` Screen Failure (`fig11`, `fig20`, `fig21`).
- Slides 14–16: Phase 9B XAI (`fig12`, `fig23`), Bounded Backend/Frontend Engineering (`fig13`, `fig24`), Contributions & Limitations.

## Deck C: Final Project / Research Defense (26 Slides)
Expands Deck B with dedicated slides for: `dev_5` vs `additional_9` vs `eligible_14` (`toothbrush` `8X` rationale), `8B-R`/`8K Step A.1`/`9A.1` numerical parity recoveries, `9E` `E0–E3` typing error breakdown (`436` typing vs `55` detection vs `1` routing), `9G` nested-CV selective display (`2/14` products pass), `9C.2–9D.1` bounded queue/`flock`/idempotent ledger, and Threats to Validity & Future AD2 Plan.

---

# 13. Viva & Technical Defense Question Bank (80 Questions)

## Beginner (Q1–Q20)
1. **What problem does DefectLens solve?** Detecting and localizing surface defects on industrial parts using only normal training images (`<=5%` FPR target).
2. **Why is this a one-class anomaly detection problem?** Real defects are rare, diverse, and unavailable when a new production line starts.
3. **What is MVTec AD1?** A 15-category industrial surface/object benchmark (`1,725` test images across `14` eligible categories + `toothbrush`).
4. **What are the three stages of the pipeline?** Stage 1 product routing, Stage 2 `S0_58` anomaly detection/localization, Stage 3 defect typing (currently `not_run` in `v3`).
5. **What is `S0_58`?** Frozen `ResNet-50` (`112×112`) + `DINOv2 ViT-S/14` (`[6, 11, 9]`) at `448×448`, `16,384`-patch `FP32` banks, `N2` normalization, top-`2,008` pooling, rank `58/59` strict `>`.
6. **What is a patch memory bank?** A stored collection of normal patch feature vectors from defect-free training images used for 1-NN comparison.
7. **Why use `448×448` input instead of `224×224`?** Tiny scratches (`<0.5%` area) vanish at `224×224`; `448×448` preserves fine spatial detail (`S0_58` beats `P0` `95.52%` vs `~72%` recall).
8. **What is the Stage 1 router?** A `MobileNetV3-Small` + L2-normalized 15-class logistic regression classifier (`1,682/1,683` accuracy on `eligible_14`).
9. **What is the default endpoint in production?** `POST /v2/predict` (`P0`); `/v3/predict` and `/v3/predict/auto` are opt-in and disabled by default.
10. **What does `typing_status="not_run"` mean?** `v3` intentionally skips defect subclassification rather than displaying unreliable labels.
11. **What is `top-2,008` pooling?** Taking the mean of the highest `1%` (`2,008` of `200,704`) pixels in the `448×448` anomaly map.
12. **Why `strict >` instead of `>=`?** Under rank-58-of-59 calibration, the 58th calibration normal ties `tau` (`score == tau`); `strict >` classifies it as `normal` (`1/59` exceedance).
13. **What is the Phase 9B explainer?** A deterministic explainer computing exact additive top-`2,008` pixel contributions (`1,683/1,683` valid).
14. **Is the anomaly score a probability?** No — it is an unbounded mean normalized 1-NN distance.
15. **Is the heatmap a segmentation mask?** No — the `>=0.85 * peak` display region is only a visual guide.
16. **Was human evaluation conducted?** No (`Human evaluation = NOT CONDUCTED`).
17. **What hardware ran the experiments?** A single workstation with an NVIDIA `GTX 1650` (`4 GB` VRAM) and `<= 8 GiB` process RSS.
18. **What is VisA used for?** External project-level holdout validation (`2,162` images across `12` products).
19. **Was MVTec AD2 evaluated?** No — AD2 private splits remained closed.
20. **What frontend/backend stack is used?** FastAPI + SQLAlchemy Async + PostgreSQL/SQLite, and Next.js 16 + React 19 + Tailwind.

## Intermediate (Q21–Q40)
21. **Why combine ResNet-50 and DINOv2 ViT-S/14?** ResNet-50 stage 0 (`112×112`) captures fine high-frequency edges/textures, while DINOv2 (`LVD-142M`) blocks `[6, 11, 9]` capture semantic and structural context.
22. **Why nearest-neighbor banks instead of a supervised classifier?** Supervised classifiers cannot generalize to unseen defect types and require balanced defective training data.
23. **Why did `N2` empirical tail-rank normalization help?** Raw 1-NN distances have different scales and heavy tails across CNN vs ViT layers; `N2` maps them monotonically onto comparable empirical quantiles.
24. **Why replace raw `max` pooling with `top-2,008` mean?** Raw `max` is sensitive to single-pixel normal-background spikes; `top-1%` mean improved `D_MEAN_S2` AUROC by `+0.0455` in Phase 8C.
25. **How was `N2` fitted without leakage?** Using leave-one-source-out (`LOSO`) exclusion so no image's own patches appear in its reference distribution.
26. **Why `FP32` banks instead of `FP16`?** In Phase 8K, `FP16` bank quantization shifted `visa:pcb1:Normal/0224.JPG` by `1.57e-5`, flipping a `strict >` boundary decision.
27. **Why did `.contiguous().half().float()` matter in `S058Adapter`?** Non-contiguous tensor views altered `fp16` rounding by `8.098e-8` on `carpet/052.png`, flipping `strict >` in Phase 9A.1.
28. **How does `S058Adapter` keep VRAM under `533 MB`?** By keeping only `max_resident_products = 4` banks in an LRU cache and using `chunked_min_sq_dist`.
29. **Why does the UI require `EXIF` transposition?** Browser `<img>` applies EXIF orientation automatically; `ImageOps.exif_transpose` ensures backend coordinates and overlays match.
30. **What happens if the user clicks `Change product` in `v3 Auto`?** Previous score, explanation, and overlay are cleared, the original image stays staged, and manual rerun requires explicit submit (`1` credit).
31. **What happens if `/v3/predict/auto` predicts `toothbrush`?** It abstains (`status="abstained"`, no score/overlay/verdict, `0` net charge) with zero `toothbrush` inference.
32. **Why reject contradictory requests on `/v3`?** Passing `product_id` to `/v3/predict/auto` or `routing_mode=auto` to `/v3/predict` creates ambiguous billing/audit provenance.
33. **How does `BoundedInferenceQueue` handle disconnects?** Waiting jobs are removed before inference (`0` charge); active jobs retain the GPU slot until worker completion so concurrent GPU work never exceeds `1`.
34. **What happens if a disconnected active worker fails?** `_on_disconnected_worker_done` triggers an idempotent `refund_credits_once` (`0` net charge).
35. **How is multi-worker GPU double-loading prevented?** `fcntl.flock(LOCK_EX | LOCK_NB)` on a device lockfile blocks a second process before `S058Adapter` allocates VRAM.
36. **What is `Q2_EQUAL_STATIC`?** `0.5 * A_448 + 0.5 * C_OVERLAP_896` (`3×3` overlapping `896×896` tiles with Hann blending), achieving `0.786025` Def-Img AP on `403` `dev_5` defects.
37. **Why wasn't `Q2_EQUAL_STATIC` shipped in `v3`?** `3×3` tiled inference adds ~9× compute/latency and `Q2` was only evaluated on `dev_5`, not `additional_9`.
38. **Why was Gemini XAI halted?** `7B.1` had `0/16` valid generations (`MAX_TOKENS`/errors) and `7B.2` had a grounding failure and `503`.
39. **Why is `scale_attribution_status` set to `UNAVAILABLE`?** `S0_58` archives only fused `map_448`, so per-scale attribution cannot be reconstructed post-hoc and is never fabricated.
40. **What is the difference between `dev_5`, `additional_9`, and `eligible_14`?** `dev_5` (`5` hard products) was used for iterative development; `additional_9` (`9` products) tested frozen transfer; `eligible_14` (`14` products) combines both.

## Advanced (Q41–Q60)
41. **Why does the project title mention adaptive fusion when `S0_58` is fixed?** Because the research program systematically tested adaptive CNN–Transformer gating (`6G–6M`, `8H`, `8Q.2`) and honestly reported that fixed equal-weight fusion (`G3`/`S0_58` and `Q2`) outperformed synthetic-supervised spatial gates.
42. **Why did synthetic-supervised spatial gates fail to transfer to real defects?** Synthetic defects (`CutPaste`/Perlin) have sharper artificial contrast/statistics; gates saturated on simple cues and misweighted subtle real defects (`Q6` `-0.0204` AP vs `Q2`).
43. **Why did `14` products replace `15` products in `S0_58`?** `toothbrush` has only `60` training normals (`6` val reserved), leaving too few fit normals (`1`) if `59` are held out for calibration; hence `S0_TOOTHBRUSH_ALT_29_25` (`25` fit / `29` cal) is reported separately.
44. **Why is macro AUROC `0.9922` while `4/14` products fail `90/5`?** AUROC measures rank ordering across all thresholds, whereas `90/5` requires a *specific* normal-only calibrated cutoff to simultaneously hit `<=5%` FPR (`carpet` `7.14%`, `wood` `15.79%`, `zipper` `9.38%`) and `>=90%` recall (`screw` `73.11%`).
45. **Why did `VisA` (`G3_J3`) drop to `64.42%` recall?** Cross-dataset domain shift (multi-object/PCB/capsule textures, tiny defects) and `G3_J3`'s rank-57-of-59 calibration vs `S0_58`'s rank-58-of-59.
46. **Explain the difference between VisA `G3_J3` and AD1 `S0_58`.** Same `G3` `ResNet-50 + DINOv2` architecture and `N2` + `top-2,008` scoring, but `G3_J3` uses rank `57/59` (`3.39%` nominal exceedance) while `S0_58` uses stricter rank `58/59` (`1.69%` nominal exceedance).
47. **How does `Phase 9D` handle `missing_cable/006.png`?** `closed_set_router.joblib` routes it to `metal_nut`; `S058Adapter("metal_nut")` scores `9.7467 > 4.5990` (`anomaly`), so alarm accuracy is unchanged (`1,173/1,228`), while joint routing+detection is `1,172/1,228`.
48. **In `Phase 9E`, why did conditional typing accuracy drop from `67.12%` (`P0`) to `62.80%` (`S0_58`)?** `S0_58` recovered `298` harder/smaller defects missed by `P0`, on which the full-image classifier only scored `49.66%`, pulling down the conditional average while raising net joint typing `+11.56 pp` (`594 -> 736`).
49. **In `Phase 9F`, why did `F1` (matched control crop) score *worse* than `F0` (`52.85%` vs `59.93%`)?** Concatenating `2,048` unguided background-crop features adds noise and doubles dimensionality without defect signal, proving `F2`'s `+10.99 pp` gain (`70.93%`) comes from `S0_58`-guided localization.
50. **Why did `F2` still fail `Phase 9G`'s `>=90%` at `>=50%` selective-display screen?** Under honest nested group-disjoint CV, inner-fold `90%` cutoffs yielded `86.12%` outer precision at `26.66%` coverage (`2/14` products passed; `screw`/`pill`/`grid` abstained `100%`).
51. **Why is `F2` not independent or zero-shot typing?** It uses 5-fold supervised cross-validation on previously exposed MVTec AD1 defect labels.
52. **How did Phase 8B-R/8B.2 fix the 32 GB OOM and metric bug?** Replaced full-array in-memory sort/merge with bounded-memory CPU native-resolution rescoring.
53. **What is the Phase 8T provenance limitation?** Three authored Phase 8T files differed from `phase8t_protocol_lock.json` hashes and historical bytes were unrecoverable; documented transparently without rewriting locks.
54. **What is the Phase 9C.3A resolution of `5.159913` vs `4.578360`?** `5.159913063049316` was `visa:pcb1:Normal/0224.JPG` (Phase 8K), whereas MVTec `carpet` rank-58 is `4.57836032531176` across Phases 8V, 9A.1, 9C.1, and 9C.3.
55. **How does `S0_58` handle `top-2,008` ties at the `k`-th pixel?** `Phase 9B` computes `ties_at_kth_cutoff` and discloses tie ambiguity explicitly in `technical_evidence`.
56. **Why does `/v3/predict/auto` not reject unknown objects?** `closed_set_router.joblib` has `rejection_threshold = None` (closed-set 15-class softmax/logreg), so unfamiliar objects are forced into one of the 15 known classes.
57. **What happens if `SIGKILL` hits the server mid-inference after `consume_credits`?** The `-1` charge remains in the ledger because no background crash-reconciliation sweep exists; this is an explicitly documented limitation.
58. **Why is `S0_58` `dev_5` score parity `6.71e-7`–`1.65e-6` vs `0.0` on `additional_9`?** `dev_5` FP32 banks were reconstructed in `Phase 9A.1` (matching `8M` maps to `0.0` and `8J` scores within `1.65e-6`), whereas `additional_9` reused exact `Phase 8V` `.npz` files (`0.0`).
59. **Why is `Phase 9B` `100%` validity not `100%` trustworthiness?** It proves arithmetic consistency with `map_448` and `score`, not that the detector is right or that human operators understand the text.
60. **What are the exact `55` missed defects in `S0_58`?** `32` in `screw`, `9` in `pill`, `6` in `capsule`, `5` in `cable`, `1` each in `hazelnut`, `transistor`, `zipper` (`0` in `bottle, carpet, grid, leather, metal_nut, tile, wood`).

## Critical Research-Defense (Q61–Q80)
61. **If you had to defend why this thesis is still valuable despite negative adaptive-gate results, what is your core argument?** Rigorous falsification against matched static, product-mean, and shuffled controls prevented false claims, pinpointed the true bottleneck (representation + tail-rank normalization + top-1% pooling), and delivered a `95.52%`-recall, `3.52%`-FPR detector with verified explainability.
62. **Isn't `eligible_14` exposed-data replay rather than true independent validation?** Yes — we explicitly label `eligible_14` as exposed-data replay and separately report sealed external `VisA` (`64.42%` recall) and keep `MVTec AD2` closed until separate authorization.
63. **Why didn't you just tune `k` or `tau` per product on test images to get `14/14` passing `90/5`?** Tuning on test labels leaks test information; we locked a single uniform normal-only rule (`rank 58/59`) across all 14 products.
64. **Can you claim SOTA against PatchCore or Dinomaly?** No — our evaluation uses different splits (`P1`), `448×448` single-GPU `4 GB` constraints, and strict `rank 58/59` calibration without Gaussian smoothing.
65. **Why is `screw` recall only `73.11%` (`87/119`)?** `screw` has unaligned part orientations and tiny scratches (`<0.5%` area) that are difficult without rotation alignment or higher-resolution features.
66. **Why did `wood` have `15.79%` FPR (`3/19`)?** Natural wood grain variation with only `19` test normals means `3` false alarms equals `15.79%`.
67. **Why did `Phase 9D` have `0` decision flips despite `1` misroute?** Because `missing_cable/006.png` has a high-contrast missing-cable anomaly that strongly triggered `metal_nut`'s bank too (`9.75 > 4.60`). In general (`Phase 9D.1` synthetic tests), wrong routes *can* flip decisions.
68. **How do you prevent `F2` from leaking test labels?** `F2` uses `S0_58` predicted maps (normal-only detector) and fits `StandardScaler` + `LogisticRegression` strictly inside each of the 5 `StratifiedGroupKFold` training folds.
69. **Why not enable `F2` on `metal_nut` and `tile` only?** Enabling per-product typing without passing the full screen adds complexity and still fails on `missing_cable/006.png -> metal_nut` (`1/1` misroute displayed a wrong `metal_nut` label in `9G`).
70. **What single architectural change would most likely fix `VisA` (`64.42%`) and `screw` (`73.11%`)?** Stronger orientation-invariant / multi-resolution self-supervised features (e.g., `DINOv2-B/14` or rotation-augmented memory banks) with greedy coreset subsampling.
71. **What prevents immediate industrial deployment of `v3`?** Single-worker `flock` GPU throughput (`1` active + `2` waiting), lack of open-set unknown-product rejection, `4/14` product `90/5` misses, disabled typing, and unconducted human evaluation.
72. **How do you know `S058Adapter` doesn't accidentally use `test` images in its banks?** Verified in `Phase 9A.1/9A.2`: all `rebuilt_fit` and `calibration` `sample_id` sets are disjoint from `test_final` (`0` overlap).
73. **What is the Wilson 95% CI on `S0_58` pooled FPR (`16/455`)?** `[2.18%, 5.64%]` — note that the upper bound (`5.64%`) slightly exceeds `5%`, which we report transparently.
74. **Why did `Phase 8O` (`C_OVERLAP_896`) improve localization (`Q2`) yet hurt image detection (`378/437` vs `403/437`)?** High-res `896×896` tiles sharpen defect boundaries (helping Pixel AP) but also amplify background texture variance on normal images, raising normal scores under `rank 57/59`.
75. **How do you guarantee `Phase 9B` explanations don't hallucinate?** `s0_58_explainer.py` is 100% deterministic Python arithmetic checked by `validate_s0_58_explanation` (`|sum - score| <= 1e-6`).
76. **If a user uploads a `4000×4000` decompression-bomb PNG under `10 MiB`, what happens?** `_validate_image_bytes` reads header `im.size` before `im.load()` and rejects (`> 16,777,216` px or `> 4096` side -> `HTTP 400`).
77. **If `10` concurrent requests hit `/v3/predict/auto`, what happens?** `1` runs, `2` wait in `_V3_QUEUE`, and `7` are immediately rejected with `HTTP 503` and `Retry-After: 5` with `0` credit charge.
78. **Why is `E0` (`762/1,228`) a diagnostic ceiling rather than a deployable model?** It assumes an oracle product router and an oracle `100%`-recall anomaly detector.
79. **What is the exact difference between `Phase 9C.3` and `Phase 9D.1` browser smoke tests?** `9C.3` tested manual `/v3/predict` (user supplies `product_id`); `9D.1` tested automatic `/v3/predict/auto` with anonymized filenames (`upload_01.png`–`upload_04.png`) and `Change product` correction.
80. **What is the next authorized scientific milestone?** Independent `MVTec AD2` evaluation (when separately approved) and human evaluation of the `Phase 9B` explanations.

---

# 14. Compute, Time and Resource Profile

## 1. Workstation Hardware & Environment
- **OS / Python / Stack:** Ubuntu Linux, Python `3.11.5`, PyTorch `2.13.0+cu130`, `timm 1.0.28`, Next.js `16.3.7`.
- **GPU:** Single consumer GPU (`GTX 1650 4 GB` VRAM class; peak `S0_58` VRAM `532.64 MB` <= `3.5 GiB` budget).
- **Host RAM & Storage:** Peak process RSS stayed `0.996–3.881 GiB` (`<= 8.0 GiB` limit; after Phase 8B-R bounded-memory recovery from an earlier 32 GB OOM); free disk maintained `>= 42 GiB` (`>= 15 GiB` limit).

## 2. Measured Execution Benchmarks (Non-Overlapping)
- **Phase 9A.1 (`dev_5` FP32 Bank Recovery + 826 Calibration Replay):** `screw` `130.04 s`, `cable/grid/capsule/wood` `95.09–105.87 s` each; `verify_826` `294.2 s` (`1.631 GiB` RSS).
- **Phase 9A.2 (`1,683`-Image `S0_58` Replay):** `589.19 s` (`9.82 min`), `p50 = 339.39 ms`, `p95 = 376.74 ms`, `532.64 MB` VRAM, `1.859 GiB` RSS.
- **Phase 8K Step B (`2,162`-Image VisA Sealed Run):** Prediction `26m12s` (`2.22 GiB` RSS); bounded native scoring `1h26m45s` (`1.27 GiB` RSS).
- **Phase 9D (`1,683`-Image Offline Routing):** Router sweep `144.94 s`, `1` new `S0_58` inference `716.79 ms`, `243.12 MB` VRAM, `1.573 GiB` RSS.
- **Phase 9E (`1,228` Paired Typing):** CPU-only, `0.996 GiB` RSS.
- **Phase 9F (`1,228` Guided-Crop Features + 5-Fold OOF):** `bottle` profile `4.059 s`; full feature extraction `78.88 s` (`123.84 MB` VRAM); OOF fitting + bootstrap ~`6m` (`1.565 GiB` RSS).
- **Phase 9G (`1,189` Alarms Nested-CV Selective Typing):** `20m04s` (`2.152 GiB` RSS).

*(Note: Individual human working hours and monetary cloud costs are unavailable/not invented; all compute was local workstation execution.)*

---

# Claims and Limitations

1. **Exposed-Data Replay vs. Independent Validation:** MVTec AD1 (`eligible_14`) was used repeatedly across development; only `VisA` (`Phase 8K`) is a project-level holdout, and `MVTec AD2` remains closed.
2. **Negative Results Preserved:** Learned spatial gating (`D_RELIABILITY_BALANCED`, `G2`, `Q6 T=2`) did not beat static fusion; `F2` selective typing (`86.12%` at `26.66%`) failed the `>=90%@50%` screen; Gemini XAI failed preflight (`7B.1/7B.2`).
3. **Human Evaluation:** `NOT CONDUCTED`.
4. **Closed-Set Router:** `closed_set_router.joblib` has `rejection_threshold = None` and cannot reject unfamiliar objects.
5. **Hard-Crash Accounting:** `SIGKILL`/power-loss mid-inference has no background ledger-reconciliation daemon.

---

# Glossary

- **`S0_58`:** Frozen primary detector (`ResNet-50` stage 0 + `DINOv2 ViT-S/14` `[6,11,9]`, `448×448`, `16,384` `FP32` banks, `N2`, `top-2,008`, rank-58-of-59 strict `>`).
- **`G3_J3`:** Same `ResNet-50 + DINOv2` architecture calibrated at rank `57/59` (used on VisA in `Phase 8K` and `dev_5` in `Phase 8J`).
- **`P0`:** Historical `224×224` PatchNN baseline (`POST /v2/predict` default).
- **`N2`:** Empirical tail-rank normalization mapping 1-NN distances onto LOSO training quantiles.
- **`Q2_EQUAL_STATIC`:** `0.5 * A_448 + 0.5 * C_OVERLAP_896` multi-resolution localization blend (`dev_5` only).
- **`F0 / F1 / F2`:** Stage 3 5-fold OOF typing arms (full image / full + matched control crop / full + `S0_58`-guided crop).
- **`dev_5 / additional_9 / eligible_14`:** `5` development AD1 categories / `9` transfer AD1 categories / combined `14` AD1 categories (`toothbrush` excluded).
- **`90/5` Target:** Operational target of `>= 90%` defect recall at `<= 5%` normal false-positive rate.

---

# Reproduction Index (Offline CPU/GPU Verification)

- **Phase 9A.2 `S0_58` Replay:** `python -m model.stage5.s0_58_adapter` (see `docs/phase9a2/reproduction.md`).
- **Phase 9B XAI Audit:** `python -m pytest tests/test_phase9b_explainer.py -q`.
- **Phase 9C.3 / 9D.1 Isolated Backend Tests:** `python -m pytest backend/tests/test_predict_v3_isolated.py backend/tests/test_predict_v3_auto_isolated.py -q`.
- **Phase 9D Offline Routing:** `python -m pytest tests/test_phase9d_routed_eval.py -q && python -m model.stage2.phase9d_routed_eval`.
- **Phase 9E Paired Typing:** `python -m pytest tests/test_phase9e_typing_eval.py -q && python -m model.stage2.phase9e_typing_eval`.
- **Phase 9F Guided-Crop Typing:** `python -m pytest tests/test_phase9f_crop_typing.py -q && python -m model.stage4.phase9f_crop_typing --run-all`.
- **Phase 9G Selective Typing:** `python -m pytest tests/test_phase9g_selective_typing.py -q && python -m model.stage4.phase9g_selective_typing`.

---
