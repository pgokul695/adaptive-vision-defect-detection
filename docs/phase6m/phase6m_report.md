# Phase 6M — Local CNN–Swin Cross-Attention at Scale 2 (`448×448`, `B_16384`)

**Scope & Constraints:** Final planned architecture pilot before the explainability phase (`screw`, `cable`, `grid`, `capsule`, `wood`, `448×448`, `B_16384`, frozen backbones, Phase 6J size-balanced training stream, reliability objective, 5 epochs, `seed=42`). Zero access to `calib_nominal`, `test_final`, or MVTec AD2. Zero threshold tuning, production changes, paid compute, or LLM calls.

---

## 1. Phase 6K Audit & Native Scale-1 CNN Availability

- **Phase 6K Context:** Phase 6K's 4 context channels were `dv1_56` (scale-1 Swin distance) and `dv3_14` (scale-3 Swin distance), not native scale-1 CNN descriptors.
- **Lock & Runner History:** Phase 6K `task-2246` failed on `protocol_sha256` + server restart; `task-2250` re-locked `3976a6f469ebb874...` and hit `30.55 > 30.0` projected GPU min; `task-2257` increased `chunked_min_sq_dist` chunks (`1024, 8192`) and completed at `25.81` projected GPU min.
- **Native Scale-1 CNN Descriptors (`cf[1]`):** Verified `[B, 512, 56, 56]` directly from `AlignedBackbonesRes(448).extract_4scales(x)`.

---

## 2. Local Cross-Attention Architecture (`model/stage2/phase6m_models.py`)

```mermaid
flowchart LR
  S2V["Scale-2 Swin (384, 28x28)"] --> Q["W_q (384->32)"]
  S1C["Scale-1 CNN (512, 56x56)"] --> UNF["4x4 Unfold (stride=2, pad=1)"]
  UNF --> K["W_k (512->32)"]
  UNF --> V["W_v (512->32)"]
  Q --> ATTN["Masked Softmax (1 head, d=32, pad=-1e9)"]
  K --> ATTN
  ATTN --> FATT["Attended Fine Descriptor (32, 28x28)"]
  V --> FATT
  FATT --> GATE["Scale-2 Branch Gate MLP -> alpha_2 (28x28)"]
  S2C["Scale-2 CNN+Swin+Dists+Coarse (1412)"] --> GATE
  GATE --> FUSE["Paired B_16384 Min: alpha_2*dc2 + (1-alpha_2)*dv2"]
```

- **Capacity Report:** `M_POOL` has **`62,691`** trainable parameters (`v_proj + mlp + margin + logit_scale`); `M_ATTN` has **`91,427`** trainable parameters (`+28,736` in `q_proj` and `k_proj`). Shared parameters were identically initialized (`load_state_dict(..., strict=False)`).
- **Protocol Lock:** SHA-256 `23b3ea5cddef9777b9bdc53aabbb9fd8ab7ebfc15425fcd09fa79fa34af8ba98` (`docs/phase6m/phase6m_protocol_lock.json`).
- **Unit & Geometry Tests:** `tests/test_phase6m_cross_attn.py` (`2 passed`) verifies exact center mapping, `9/12/16` valid border counts, zero padding weight, uniform-attention parity with `M_POOL`, and gradients on `q_proj`, `k_proj`, `v_proj`, and `mlp`.

---

## 3. Macro Results & Interventions (`docs/phase6m/phase6m_macro_summary.csv`)

### Primary Dev Fixtures (`primary_2026`, `n=381`: `127` clean, `254` synthetic defects)
| Arm | Macro AUROC | Tiny AUROC | Med AUROC | **All AUPRO@0.05** | **Tiny Pixel AP (Primary)** | **Med Pixel AP** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `M_POOL` | 0.906850 | 0.910834 | 0.902866 | 0.897162 | 0.204362 | 0.607818 |
| **`M_ATTN`** | 0.906948 | 0.910834 | 0.903062 | **0.897175** | **0.204293** | **0.607943** |
| `M_ATTN_UNIFORM` | **0.907155** | 0.910834 | **0.903475** | 0.897172 | 0.204290 | 0.607932 |
| `M_ATTN_TRANSFERRED` | **0.907155** | 0.910834 | **0.903475** | 0.897172 | 0.204291 | 0.607933 |
| `M_ATTN_MEAN_S2` (`alpha=0.6593`) | 0.879253 | 0.895830 | 0.862675 | 0.889647 | **0.243162** | 0.580503 |
| `M_ATTN_SHUFFLED_S2` | 0.882568 | 0.891301 | 0.873835 | 0.888724 | 0.222395 | 0.582249 |

- **Secondary Fixtures (`secondary_7777`, `n=381`, shared 127 sources):** `M_ATTN` (`image_auroc=0.924891`, `tiny_pixel_ap=0.203149`, `med_pixel_ap=0.621775`, `all_aupro_0_05=0.909650`) vs. `M_POOL` (`0.203181` tiny AP), `M_ATTN_UNIFORM` (`0.203150`), and `M_ATTN_TRANSFERRED` (`0.203150`).
- **Pooled Detection & Descriptive `<=5%` FPR Recall (`docs/phase6m/phase6m_summary.json`):**
  - `primary_2026`: `pooled_image_auroc = 0.790471` (`M_ATTN` and `M_POOL`); at `6/127` (`4.724%`) attainable pooled FPR, `M_ATTN` and `M_POOL` achieve `124/254` detections (`48.819%` recall; `secondary_7777`: `125/254 = 49.213%`, `pooled_image_auroc = 0.810559`).

---

## 4. Advancement Screen, Compute Recovery & Recommendation

- **Advancement Screen: FAILED (`advancement_screen_passed: false`).**
  - `M_ATTN` (`0.204293` tiny AP) fails against `FIXED_0010` (`0.240984`), `STATIC_BALANCED` (`0.232059`), `M_POOL` (`0.204362`), `M_ATTN_MEAN_S2` (`0.243162`), and `M_ATTN_SHUFFLED_S2` (`0.222395`).
  - `M_ATTN`, `M_POOL`, `M_ATTN_UNIFORM`, and `M_ATTN_TRANSFERRED` are identical within `±0.00007` tiny AP, proving that neither access to fine scale-1 CNN tokens nor learned local cross-attention changes the scale-2 branch-selection outcome.
- **Compute & Recovery Record:**
  - `task-2333` completed all 5 training epochs (`29.21` projected GPU min, `815.92 MB` VRAM) and archived all 5 `primary_2026` `.npz` files (`1.5 GB`) before `compute_bounded_aupro` hit `OSError` due to low root disk (`937 MB` free).
  - `phase6m_eval_resume.py` (`task-2361`) resumed cleanly from saved `m_pool.pt`, `m_attn.pt`, and `primary_2026/*.npz` using `/dev/shm/phase6m_scratch` (`16 GB` tmpfs) and compact `secondary_7777/*.npz` archives (`3,280.67 s` total, `1,750.68 s` CPU AUPRO, `930.52 MB` peak VRAM, `17,835.3 MB` peak RSS). All 10 SHA-256 hashes recorded in `phase6m_summary.json`.

### Recommendation for the Upcoming Explainability Phase
Carry forward:
1. **Fixed baselines:** **`B1_SWIN_ONLY_NN`** (best fixed image-level detector, `0.9032` dev AUROC) and **`FIXED_0010_NN`** (strongest fixed tiny-defect localizer, `0.2410` tiny AP).
2. **Adaptive model:** **`D_RELIABILITY_BALANCED` (Phase 6J)** (or `RELIABILITY_S2` Phase 6I), which achieves the strongest overall image AUROC (`0.9067` / `0.9254`), `AUPRO@0.05` (`0.8972` / `0.9098`), and `med_pixel_ap` (`0.6078` / `0.6215`) without the unused `q_proj/k_proj` attention overhead of `M_ATTN`.

