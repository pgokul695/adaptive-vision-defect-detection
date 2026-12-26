# Phase 4B Execution Report — Separating Crop Mismatch from Localization Errors

## 1. Cache & Threshold Verification
- Verified `runs/phase4a/embeddings_cache.npz` (`9,643` FP32 `2048`-d embeddings = `1,228 × 6` anomalous + `455 × 5` normal) matches `phase4a_cv_manifest.json` (`hash: 0da916608814...`).
- Note: `calib_nominal` scores for `P0` per-category thresholds were recomputed in Phase 4A from frozen archived banks (`runs/phase3f1/banks/*.pt`), not loaded from `calibration_lock.json` (which archived only the global threshold).
- Froze `docs/phase4b/phase4b_protocol.yaml` (`sha256: e258ae8eb9b92b81ccdae87fe59464280eeb88b3ea53aa625a091ecf5b68366b`).

## 2. Primary Comparison: `D (pred -> pred)` vs `C (GT -> pred)` (1,228 Ungated Defective Images)
| Crop Source | `C` Macro F1 | `D` Macro F1 | `Δ (D − C)` | Group-Bootstrap 95% CI | Both OK | Newly OK | Newly Wrong |
|---|---:|---:|---:|---|---:|---:|---:|
| `P0` | `0.2788` | **`0.6020`** | **`+0.3232`** | `[0.2875, 0.3497]` | `294` | `441` | `117` |
| `A3_s42` | `0.4016` | **`0.5599`** | **`+0.1583`** | `[0.1240, 0.1890]` | `370` | `310` | `131` |
| `A3_s123` | `0.4284` | **`0.5402`** | **`+0.1118`** | `[0.0802, 0.1367]` | `372` | `282` | `152` |
| `A3_s456` | `0.4364` | **`0.5540`** | **`+0.1176`** | `[0.0876, 0.1513]` | `393` | `271` | `154` |
- *(Note: Group-bootstrap intervals resample saved OOF predictions and do not capture classifier-refitting variability.)*
- Under `P0_percat_diag` (`missed=342`, `normal FPs=42`), out of the `526` detected-but-misclassified cases in `C`, **`D` corrects `293` and loses `87` (`net +206`)**, and **`E` corrects `306` and loses `79` (`net +227`)**.

## 3. Operational Comparison: `D` and `E` vs `A (Full Image)` Under Identical Gates
| Gate | `A` E2E Acc | `C` E2E Acc | `D` E2E Acc | `E` E2E Acc | Missed | Normal FPs |
|---|---:|---:|---:|---:|---:|---:|
| `P0_global_orig` | **`0.3673`** | `0.2362` | `0.3412` | `0.3559` | `584` | `37` |
| `P0_percat_diag` | **`0.4845`** | `0.2932` | `0.4609` | `0.4780` | `342` | `42` |
| `A3_s42_global` | **`0.4691`** | `0.3632` | `0.4251` | **`0.4691`** | `382` | `78` |
| `A3_s123_global` | `0.4739` | `0.3803` | `0.4121` | **`0.4796`** | `387` | `52` |
| `A3_s456_global` | `0.4218` | `0.3502` | `0.3844` | **`0.4283`** | `490` | `53` |

## 4. Retrospective Region-Quality Audit (`0.5 * map_max` Crop Rule)
| Crop Source | GT Recall in Crop | Crop Area Frac | Defect Density in Crop | Peak Inside GT | Crop Missed Defect |
|---|---:|---:|---:|---:|---:|
| `P0` | `0.9992` | `0.8405` | `0.0543` | `0.6702` | `0 / 1228` (`0.0%`) |
| `A3_s42` | `0.7673` | `0.3748` | `0.2013` | `0.5375` | `79 / 1228` (`6.43%`) |
| `A3_s123` | `0.7670` | `0.3493` | `0.2092` | `0.5350` | `66 / 1228` (`5.37%`) |
| `A3_s456` | `0.7544` | `0.3013` | `0.2129` | `0.5570` | `88 / 1228` (`7.17%`) |

## 5. Direct Answers
1. **Does training on predicted crops recover the Phase 4A performance gap?** Partially — `D` recovers `+0.3232` Macro F1 on `P0` (`0.2788 → 0.6020`) and `+0.1118` to `+0.1583` on `A3`, but remains well below `B` GT-crop (`0.7734`) and still slightly below `A` full-image (`0.6268`).
2. **Does either predicted-crop method beat full images under the same gate?** **`D` never beats `A`** under any gate (`0.341–0.461` vs `0.367–0.485`). **`E` (`[full, pred]`, `4096`-d)** ties `A` on `A3_s42` (`0.4691`), edges `A` slightly on `A3_s123` (`0.4796` vs `0.4739`) and `A3_s456` (`0.4283` vs `0.4218`), and trails `A` on both `P0` gates (`0.3559` vs `0.3673`; `0.4780` vs `0.4845`).
3. **How often does the selected crop actually miss the defect?** Under `0.5 * map_max`, `P0` misses **`0%` (`0/1228`)** because its non-zero background distance baseline causes the bbox to span `84.05%` of the image (`5.43%` defect density), whereas `A3` misses **`5.37%–7.17%` (`66–88 / 1228`)** and its peak lands outside the GT mask on `44%–46%` of images. High AUPRO (`P0`: `0.8976`) does **not** guarantee a tight classification crop under a naive `0.5 * map_max` rule.
4. **Which next step is supported?** **A revised crop selector (paired with independent AD2 detector validation)** — specifically, `P0` has strong localization (`0.8976` AUPRO) and peak-in-GT (`67.0%`) but `0.5 * map_max` includes `84%` background due to positive baseline distances; subtracting background/calibration quantiles or using a top-quantile/peak-centered crop selector is needed before `pred_crop` can approach GT-crop (`0.7734`) performance, while `A` (`full_image`) remains the strongest operational classifier today.

