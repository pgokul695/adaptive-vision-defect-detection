# DefectLens Frontend (`frontend/`)

Next.js 16 (App Router, React 19, TypeScript, Tailwind CSS v4, `shadcn/ui`) inspection dashboard for **DefectLens**.

## Key Features
- **Inspection Modes (`app/(app)/inspect/page.tsx`):**
  - `Auto-Route 15 (v2)`: Default when `v3` feature flags are OFF (`/v2/predict`, `P0`).
  - `S0_58 Auto (v3)`: Opt-in automatic routing (`/v3/predict/auto`, initial mode when both `NEXT_PUBLIC_ENABLE_V3_PREVIEW=true` and `NEXT_PUBLIC_ENABLE_V3_AUTO_PREVIEW=true`). Lists the 14 supported products and displays closed-set caveats (`typing_status="not_run"`).
  - `S0_58 Preview (v3)`: Manual product selection across the 14 eligible products (`/v3/predict`, excluding `toothbrush`).
- **Product Correction & Race Safety:** Clicking **Change product** clears the previous score, explanation, and overlay, preserves the staged upload, and requires explicit resubmission (`1` credit). Uses `AbortController` and request sequence numbers to prevent stale responses from overwriting newer selections.
- **Aspect-Preserved Overlays (`components/inspection-v3-result-view.tsx`):** Original/overlay toggle, opacity slider, `"Explanation unavailable."` fallback on invalid explanations, and collapsible `Technical Details` (strict `>`, top-`2,008`, cutoff ties, `scale_attribution_status=UNAVAILABLE`).
- **Error Handling:** Explicit UI states for `401/403` auth, `402` insufficient credits, `404` disabled endpoint, `413` oversized upload, `422` invalid payload, `429/503` busy queue (`Retry-After`), `500`, and timeouts.

## Environment Variables
Configure in `frontend/.env.production` (or `.env.local`):
- `NEXT_PUBLIC_API_URL`: Backend origin (e.g., `https://defectlens-api.gokulp.tech` or `http://127.0.0.1:4018`)
- `NEXT_PUBLIC_ENABLE_V3_PREVIEW`: `"true"` to enable manual `S0_58` preview (`"false"` by default)
- `NEXT_PUBLIC_ENABLE_V3_AUTO_PREVIEW`: `"true"` to enable automatic `S0_58` preview (`"false"` by default)

## Build, Run & Test
```bash
npm install
npm run build
npx next start -H 127.0.0.1 -p 4017

# Mocked Playwright regression suites (desktop 1280px & mobile 375px)
python test_phase9c2_v3_preview.py
python test_phase9d1_v3_auto.py
```
