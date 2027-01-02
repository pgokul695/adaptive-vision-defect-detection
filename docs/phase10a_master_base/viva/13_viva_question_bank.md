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

