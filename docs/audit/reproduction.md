# Phase 0 Reproduction Guide

All commands below were executed and verified on **2026-12-23** on Linux with Python 3.11.5, PyTorch `2.13.0+cu130`, `timm 1.0.28`, and NVIDIA GeForce GTX 1650 (4 GB VRAM).

---

## 1. Environment & Import Verification

```bash
# Backend import check
python3 -c "from backend.app.main import app; print(app.title, len(app.routes))"

# Frontend production build check
cd frontend && npm run build
```

## 2. Phase 0 Regression & Smoke Tests (Isolated, Zero DB/API Side Effects)

```bash
PYTHONPATH=. pytest tests/test_phase0_regression.py -v
```
Verified result: **4 passed in 10.21s** (`test_stage2_and_explainability_cpu_deterministic`, `test_svm_artifact_compatibility`, `test_reasoning_template_fallback`, `test_predict_api_contract_isolated`).

## 3. Legacy Bottle Baseline Reproduction

Run `model/evaluate.py` (non-destructive evaluation of `stage2_finetuned.pt` on `bottle` benchmark split):
```bash
python3 model/evaluate.py --category bottle --checkpoint model/checkpoints/stage2_finetuned.pt
```

Full metric suite (Image/Pixel AUROC, Pixel AUPR, AUPRO@0.3, Precision/Recall/F1/FPR/FNR at `0.617`, Seg Dice/IoU at `0.5`, latency, peak GPU memory, and Stage 3 SVM 5-view TTA LOOCV) is recorded in `docs/audit/baseline_results.json`.

### Resource Consumption (Observed)
- **Stage 2 Forward Latency**: `38.33 ms` mean per image on GTX 1650.
- **Peak GPU Memory**: `876.8 MB` during Stage 2 evaluation.
- **CPU Smoke + Regression Suite**: `10.21s`.

