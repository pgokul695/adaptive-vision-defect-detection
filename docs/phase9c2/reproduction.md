# Phase 9C.2 Reproduction Guide

## 1. Mocked Playwright Browser Verification

Run the flag-disabled verification (`NEXT_PUBLIC_ENABLE_V3_PREVIEW=false`):

```bash
cd frontend
NEXT_PUBLIC_ENABLE_V3_PREVIEW=false npm run build
npx next start -p 3102 &
PID=$!
PHASE9C2_BASE_URL=http://127.0.0.1:3102 PHASE9C2_EXPECT_V3_ENABLED=false python test_phase9c2_v3_preview.py
kill $PID
```

Run the flag-enabled mocked `v3` suite (`NEXT_PUBLIC_ENABLE_V3_PREVIEW=true`):

```bash
cd frontend
NEXT_PUBLIC_ENABLE_V3_PREVIEW=true npm run build
npx next start -p 3103 &
PID=$!
PHASE9C2_BASE_URL=http://127.0.0.1:3103 PHASE9C2_EXPECT_V3_ENABLED=true python test_phase9c2_v3_preview.py
kill $PID
```

Restore the default safe production build (`NEXT_PUBLIC_ENABLE_V3_PREVIEW=false`):

```bash
cd frontend
NEXT_PUBLIC_ENABLE_V3_PREVIEW=false npm run build
```

## 2. Lint & Backend Regression Checks

```bash
cd frontend
npx eslint lib/api.ts components/inspection-v3-result-view.tsx "app/(app)/inspect/page.tsx"
cd ..
python -m pytest backend/tests/test_predict_v3_isolated.py backend/tests/test_real_inference_pipeline.py tests/test_phase9b_explainer.py -q
```

