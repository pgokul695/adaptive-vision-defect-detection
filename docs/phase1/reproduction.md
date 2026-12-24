# Phase 1 — Reproduction & CLI Guide

## 1. Run Phase 1 & Phase 0 Test Suites

```bash
PYTHONPATH=. pytest tests/test_phase1_dataset_infra.py tests/test_phase0_regression.py -v
```

## 2. Dataset Inventory, Validation & Statistics

```bash
python3 -m model.data.cli validate --dataset mvtec_ad1 --out docs/phase1/dataset_inventory.json
```

## 3. Generate Deterministic Manifests (P1–P4)

```bash
python3 -m model.data.cli manifest --dataset mvtec_ad1 --protocol P1_ONE_CLASS --seed 42 --out model/data/manifests/v1/p1_one_class_mvtec_ad1.json
python3 -m model.data.cli manifest --dataset mvtec_ad1 --protocol P2_FEW_SHOT --budget 3 --seed 42 --out model/data/manifests/v1/p2_few_shot_3_mvtec_ad1.json
python3 -m model.data.cli manifest --dataset mvtec_ad1 --protocol P3_SUBCLASSIFICATION --seed 42 --out model/data/manifests/v1/p3_subclassification_mvtec_ad1.json
python3 -m model.data.cli manifest --dataset mvtec_ad1 --protocol P4_CROSS_CATEGORY --budget 5 --seed 42 --out model/data/manifests/v1/p4_cross_category_mvtec_ad1.json
```

## 4. Audit Manifests & Smoke-Test Multi-Category DataLoader

```bash
python3 -m model.data.cli audit --manifest model/data/manifests/v1/p1_one_class_mvtec_ad1.json --protocol P1_ONE_CLASS
python3 -m model.data.cli smoke-test --manifest model/data/manifests/v1/p1_one_class_mvtec_ad1.json --split train_nominal --batch-size 4
```

## 5. Package Lightweight Code + Manifests Bundle (for Colab)

```bash
python3 -m model.data.cli package --out runs/avdd_phase1_bundle.tar.gz
```

