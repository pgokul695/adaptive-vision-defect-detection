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

