# Phase 9C.3 Reproduction Guide

## 1. Isolated Backend & Model Regressions

```bash
python -m py_compile backend/app/api/routes/predict_v3.py backend/app/services/credits.py backend/app/core/config.py backend/app/main.py
python -m pytest backend/tests/test_predict_v3_isolated.py tests/test_phase9b_explainer.py -q
```

## 2. Mocked Playwright Regression & Disabled Production Build

```bash
cd frontend
NEXT_PUBLIC_ENABLE_V3_PREVIEW=true npm run build
npx next start -p 3103 &
PID=$!
PHASE9C2_BASE_URL=http://127.0.0.1:3103 PHASE9C2_EXPECT_V3_ENABLED=true python test_phase9c2_v3_preview.py
kill $PID

# Restore default disabled build and lint
NEXT_PUBLIC_ENABLE_V3_PREVIEW=false npm run build
npx eslint lib/api.ts components/inspection-v3-result-view.tsx "app/(app)/inspect/page.tsx"
```

## 3. Conditional 4-Upload Live Local GPU Smoke Test

1. Start an isolated local backend (`workers=1`, SQLite test DB, `ENABLE_V3_PREDICT=True`) on `127.0.0.1:8103`.
2. Build and start `frontend/` with `NEXT_PUBLIC_ENABLE_V3_PREVIEW=true NEXT_PUBLIC_API_URL=http://127.0.0.1:8103` on `127.0.0.1:3103`.
3. Run `PHASE9C3_BASE_URL=http://127.0.0.1:3103 python frontend/test_phase9c3_live_smoke.py`.
4. Stop both servers and rebuild `frontend/` with `NEXT_PUBLIC_ENABLE_V3_PREVIEW=false`.

