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

