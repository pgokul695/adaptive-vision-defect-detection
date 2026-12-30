# Phase 8G — Controlled DINOv2 Multi-Depth & CNN Scale-0 Ablation Report

## 1. Setup, Bank Audit & Resource Profile
- **Arms (`448×448`, `N2` train-normal empirical tail, `S1` top-1% = 2,008 px, `calib_nominal` 95th-percentile `>=` thresholds):**
  - `G0`: `V-T` reproduction (Swin `0, 1, 3` + DINOv2 block `11` at scale `2`).
  - `G1`: DINOv2 final-block (`11`) interpolated to `(112×112, 56×56, 28×28, 14×14)`.
  - `G2`: DINOv2 multi-depth (`s0 = block 3`, `s1 = block 6`, `s2 = block 11`, `s3 = block 9`).
  - `G3`: Static CNN + DINOv2 multi-depth (`s0 = ResNet-50 112×112`, `s1 = block 6`, `s2 = block 11`, `s3 = block 9`).
- **Bank duplicate audit ([bank_coverage_audit.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8g/bank_coverage_audit.json)):** Interpolating `32×32 -> 112×112` introduces `6.70%` (`b3_s0`) to `11.65%` (`b11_s0`) near-duplicate bank descriptors (`cos_sim >= 0.999`) on `screw` (vs `0.0%` at `56×56`).
- **Resources ([resource_profile.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8g/resource_profile.json)):** `24.12 min` GPU (`345.39 MB` peak VRAM, `6.03 GiB` peak RSS) + `15.68 min` CPU (`2.88 GiB` peak RSS) = `39.80 min` total (caps: `60 GPU min`, `120 wall min`, `8 GiB` RSS).

## 2. Aggregate & Paired Results ([aggregate_results.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8g/aggregate_results.csv), [paired_comparisons.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8g/paired_comparisons.csv))

| Arm | Pooled TP/437 (Recall) | Pooled FP/162 (FPR) | TP>=394 & FP<=8? | Macro Img AUROC | Macro Retro Rec@5%FPR | Native Pooled Px AP | Native Per-Img AP | Native Tiny AP | Native AUPRO@0.05 |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `G0` | 389 (0.8902) | 27 (0.1667) | False | 0.9741 | 0.8693 | 0.4945 | 0.6457 | 0.6282 | 0.7894 |
| `G1` | 361 (0.8261) | **19 (0.1173)** | False | 0.9604 | 0.8273 | 0.5330 | 0.6466 | 0.6022 | 0.7696 |
| `G2` | 397 (0.9085) | 23 (0.1420) | False | 0.9694 | 0.8858 | 0.6199 | 0.6923 | 0.6742 | 0.8375 |
| `G3` | **399 (0.9130)** | **19 (0.1173)** | False | **0.9756** | **0.9176** | **0.6231** | **0.7130** | **0.6933** | **0.8514** |

- **`G1 - G0` (final-block replacement):** Hurts detection (`-0.0420` macro retro recall @ 5% FPR, `-0.0137` AUROC) and tiny AP (`-0.0260`).
- **`G2 - G1` (intermediate-depth contribution):** Strong gain across every metric (`+0.0584` macro retro recall @ 5% FPR, `+0.0457` per-image AP `[0.0315, 0.0600]`, `+0.0719` tiny AP, `+0.0679` AUPRO@0.05).
- **Primary (`G2 - G0`):** `+0.0165` macro retro recall @ 5% FPR (just below the `+0.02` screen because `screw` drops from `0.6807` to `0.5798` without fine native `112×112` features), while improving localization strongly (`+0.0466` per-image AP `[0.0292, 0.0643]`, `+0.0460` tiny AP, `+0.0481` AUPRO@0.05).
- **`G3 - G2` (native ResNet-50 `112×112` scale-0 contribution):** **Decisive complementary gain:** `+0.0318` macro retro recall @ 5% FPR (`0.8858 ->` **`0.9176`**, with `screw` jumping `0.5798 -> 0.7731`), `+0.0063` AUROC (`[0.0022, 0.0106]`), `+0.0208` per-image AP (`[0.0138, 0.0274]`), `+0.0191` tiny AP, `+0.0138` AUPRO@0.05, and `-0.0247` pooled FPR (`9` defects recovered, `7` missed, `4` FPs removed, **`0` FPs introduced**).

## 3. Advancement Decision
- Although `G3` achieves `399/437` (`0.9130`) frozen recall and `0.9176` macro retro recall @ 5% FPR, frozen `calib_nominal` FPR is `19/162` (`0.1173`, `9` of `19` FPs on `wood` due to normal shift; [per_product_results.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8g/per_product_results.csv)), so `TP >= 394 & FP <= 8` simultaneously is not met under frozen `calib_nominal`.
- Because `G3` establishes genuine, statistically supported complementarity between native fine CNN (`112×112`) and multi-depth DINOv2 (`6, 11, 9`), **Phase 8H** ([phase8h_protocol_draft.yaml](file:///home/gokul-p/Project/Main%20Project/docs/phase8g/phase8h_protocol_draft.yaml)) is drafted to evaluate hierarchical adaptive CNN–DINOv2 fusion against matched static and control baselines. Stopping here for review.

