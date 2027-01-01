# Phase 8Q Report — Controlled Adaptive Multi-Resolution CNN–DINOv2 Fusion (Stopped at Dev Screen)

**Status:** STOPPED AT FROZEN DEVELOPMENT SCREEN (`dev_screen_passed = false`). Per Section 7 of [phase8q_protocol.yaml](file:///home/gokul-p/Project/Main%20Project/docs/phase8q/phase8q_protocol.yaml), `Q5_ADAPTIVE_IMAGE` and `Q6_ADAPTIVE_SPATIAL` were **NOT** evaluated on `test_final`. No VisA, AD2, Gemini, or production changes were made.

## 1. Phase 8P Reconciliation & Feasibility Audit
- **Phase 8P Counts Verified:** `437` defect, `162` normal, `188` tiny; `A` (`403 TP, 17 FP`), `C` (`378 TP, 18 FP`); `Both TP = 370`, `A-only = 33`, `C-only = 8`, `Both missed = 26`.
- **`A`-Detected Macro AP (`403`):** `A = 0.7294`, `C = 0.7608` (`+0.0313`), Per-product fixed oracle = `0.7786` (`+0.0179` over `C`), Per-image oracle = `0.7969` (`+0.0183` over product-fixed). Product identity explains `~49.3%` of the `0.0362` oracle-over-`C` gap; within-product image/spatial variation explains `~50.7%`.
- **Map Scale Compatibility (`rebuilt_fit` clean normals):** `A` `N2` mean = `1.000`; `C` `N2` mean = `0.8604` (`screw`), `0.8408` (`cable`), `0.9541` (`grid`), `0.9224` (`capsule`), `1.0508` (`wood`).

## 2. Protocol, Gates & Stream Extraction
- **Protocol & Lock:** [phase8q_protocol.yaml](file:///home/gokul-p/Project/Main%20Project/docs/phase8q/phase8q_protocol.yaml), [phase8q_protocol_lock.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8q/phase8q_protocol_lock.json).
- **Compact Gates:** `ResolutionSpatialGate` (`6,161` trainable params) and `ResolutionImageGate` (`6,161` trainable params) operating on 8 label-free channels at `224×224`, trained on `685` `train_fit` clean+synthetic pairs (`seed=42`, 20 epochs, `AdamW`), evaluated on `167` source-disjoint `dev_val` pairs (`59` `calib_nominal` and `test_final` untouched).
- **Extraction Profile (`rebuilt_fit`):** Total `99.5 GPU min` across all 5 categories (`screw` `1542.84s`, `cable` `978.47s`, `grid` `1293.11s`, `capsule` `1008.54s`, `wood` `1146.99s`), peak RSS `3.48 GiB` (`<= 6 GiB` target / `8 GiB` hard stop).

## 3. Held-Out Development Screen Results ([dev_screen.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8q/dev_screen.json))

| Metric / Arm | Observed | Frozen Screen Criterion | Pass? |
|---|---:|---|---|
| `dev_gate_mean` | `0.5520` | `[0.10, 0.90]` | **PASS** |
| `dev_within_img_std` | `0.4105` | `>= 0.03` | **PASS** |
| `dev_saturation_frac` (`<0.05` or `>0.95`) | `0.5942` | `<= 0.50` | **FAIL** |
| `dev_branch_choice_bal_acc` | `0.9382` | Diagnostic | — |
| `Q6_ADAPTIVE_SPATIAL` `dev_syn_ap` | **`0.5846`** | `> Q6_SHUFFLED` & `> Q6_IMAGE_MEAN` | **PASS** |
| `Q4_LEARNED_PRODUCT` `dev_syn_ap` | `0.5530` | Comparator (`Q6` `+0.0317`) | — |
| `Q6_IMAGE_MEAN` `dev_syn_ap` | `0.5505` | Comparator (`Q6` `+0.0341`) | — |
| `Q3_LEARNED_GLOBAL` `dev_syn_ap` | `0.5481` | Comparator (`Q6` `+0.0366`) | — |
| `Q6_SHUFFLED` `dev_syn_ap` | `0.5034` | Comparator (`Q6` `+0.0812`) | — |

- **Why the Screen Failed:** While `Q6_ADAPTIVE_SPATIAL` achieved `93.82%` branch-choice balanced accuracy and beat `Q4`, `Q6_IMAGE_MEAN`, and `Q6_SHUFFLED` by `+0.0317` to `+0.0812` on `dev_val`, `59.42%` of gate pixels saturated near `0` or `1` (`<0.05` or `>0.95`), exceeding the predeclared `<= 0.50` saturation cap.
- **Strict Protocol Adherence:** Per Section 7, execution stopped here without evaluating `Q5`/`Q6` on `test_final` or altering the frozen criteria.

## 4. Tests & Next Step
- `python -m pytest tests/test_phase8q_fusion.py tests/test_phase8p_audit.py tests/test_phase8o_overlap.py tests/test_phase8n_tiled.py tests/test_phase8m_aggregation.py tests/test_phase8l_audit.py tests/test_phase8k*.py -q`: **29 passed**.
- **Recommended Next Action (Awaiting Approval):** Either (a) add a mild logit temperature / soft-margin penalty (`clamp(-2.5, 2.5)` or `beta * (alpha*(1-alpha))`) in a revised Phase 8Q.1 so `dev_saturation_frac <= 0.50` is satisfied while preserving the `+0.03` dev AP gain, or (b) authorize evaluating the existing `phase8q_gates.pt` checkpoint on `test_final` as an explicit saturation-waived run.

