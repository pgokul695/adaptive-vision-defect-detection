# Phase 9D.1 Reproduction Guide

1. Run isolated backend and model tests:
   ```bash
   python -m pytest backend/tests/test_predict_v3_auto_isolated.py backend/tests/test_predict_v3_isolated.py tests/test_phase9b_explainer.py tests/test_phase9d_routed_eval.py -q
   ```
2. Run mocked Playwright tests:
   ```bash
   cd frontend
   NEXT_PUBLIC_ENABLE_V3_PREVIEW=true NEXT_PUBLIC_ENABLE_V3_AUTO_PREVIEW=true npm run build
   npx next start -p 3104 &
   PID=$!
   PHASE9D1_BASE_URL=http://127.0.0.1:3104 python test_phase9d1_v3_auto.py
   kill $PID
   ```
3. Restore default disabled build and lint:
   ```bash
   cd frontend
   NEXT_PUBLIC_ENABLE_V3_PREVIEW=false NEXT_PUBLIC_ENABLE_V3_AUTO_PREVIEW=false npm run build
   npx eslint lib/api.ts components/inspection-v3-result-view.tsx "app/(app)/inspect/page.tsx"
   ```

