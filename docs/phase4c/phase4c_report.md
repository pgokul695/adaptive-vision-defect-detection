# Phase 4C Execution Report — Anomaly-Guided (`112×112`) vs Full-Image (`A`) vs Center Crop (`F`)

## 1. Phase 4B Baseline Verification & Protocol
- Verified `P0_percat_diag` counts (`docs/phase4c/phase4b_baseline_verification.json`): `1,228` eligible defects, `886` detected, `342` missed, `455` eligible normals, `42` false alarms; `A = 595`, `D = 566`, `E = 587`.
- **Paired `A` vs `E` on the `886` detected defects**: `both_correct = 536`, `only_A_correct = 59`, `only_E_correct = 51`, `both_wrong = 240`.
- Froze `docs/phase4c/phase4c_protocol.yaml` (`sha256: 2e2bae6cfbe56cc06e27917200a044194d15a498e63fe9b614addb93db3a73d8`).
- **Compute**: Profiled `0.79s / 100` crops (`0.45 min` projected); extracted `3,366` `F`/`G` embeddings in `25.43s` on GTX 1650; total Phase 4C runtime `332.70s` (`5.55 min`, well under `15 min` GPU cap).

## 2. Main Results (`A` Full Image vs `F` Center `112×112` vs `G` Anomaly `112×112`)
| Gate | Method | Missed | Det Wrong | Det Correct | E2E Acc | Cond Acc | Ungated Macro F1 | Normal FPs |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `P0_percat_diag` | **`A_full`** | `342` | `291` | **`595`** | **`0.4845`** | **`0.6716`** | **`0.6268`** | `42` |
| `P0_percat_diag` | `F_center_112` | `342` | `382` | `504` | `0.4104` | `0.5688` | `0.5368` | `42` |
| `P0_percat_diag` | `G_anom_112` | `342` | `292` | `594` | `0.4837` | `0.6704` | `0.6150` | `42` |
| `P0_global_orig` | `A_full` | `584` | `193` | `451` | `0.3673` | `0.7003` | `0.6268` | `37` |
| `P0_global_orig` | `F_center_112` | `584` | `257` | `387` | `0.3151` | `0.6009` | `0.5368` | `37` |
| `P0_global_orig` | `G_anom_112` | `584` | `197` | `447` | `0.3640` | `0.6941` | `0.6150` | `37` |

- **Paired `G` vs `F` (`886` detected)**: `both_correct = 404`, `only_G = 190`, `only_F = 100`, `both_wrong = 192` (`+90` E2E, `95% CI [+54.0, +125.0]`; ungated Macro F1 `+0.0782`, `95% CI [+0.0450, +0.1142]`).
- **Paired `G` vs `A` (`886` detected)**: `both_correct = 466`, `only_G = 128`, `only_A = 129`, `both_wrong = 163` (`-1` E2E, `95% CI [-33.0, +30.1]`; ungated Macro F1 `-0.0118`, `95% CI [-0.0453, +0.0195]`).
- **Per-Category Tradeoffs**: `G` improves localized objects (`bottle` `52 vs 45`, `pill` `38 vs 31`, `transistor` `14 vs 10`, `screw` `22 vs 17`), but regresses on textures/global-context categories (`carpet` `52 vs 61`, `leather` `71 vs 77`, `wood` `34 vs 38`, `capsule` `42 vs 47`).

## 3. Mask Coverage (`F` vs `G`)
- **`F_center_112`**: `55.55%` mean GT recall, `9.84%` defect density, `192 / 1,228` (`15.64%`) complete misses.
- **`G_anom_112`**: `82.61%` mean GT recall, `12.53%` defect density, `61 / 1,228` (`4.97%`) complete misses (`50` defects are larger than `112×112` pixels).

## 4. Decision Rule Outcome
- **Target**: `G >= A + 25` (`>= 620 / 1,228`) AND `G > F`.
- **Actual**: `G` (`594`) beats `F` (`504`) by `+90`, **but fails `>= 620` vs `A` (`595`)**.
- **Conclusion**: **Retain `A` (full image) as the default research defect-type classifier, and keep the `P0` anomaly map as a separate localization output.** Do not launch another AD1 crop optimization round; the next logical step is independent validation on `mvtec_ad_2` (Phase 3F.2) when authorized.
