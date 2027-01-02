# Phase 9C.3A Reproduction Guide

1. Independently verify `bottle` and `carpet` ranks 58–59 against `docs/phase8v/calibration_thresholds.json`, `docs/phase9c1/smoke_28_parity.csv`, and `docs/phase9c3/live_smoke_results.json`:
   ```bash
   python -c "
   import json, numpy as np
   from pathlib import Path
   from model.stage5.s0_58_adapter import S058Adapter
   v8 = json.loads(Path('docs/phase8v/calibration_thresholds.json').read_text())['thresholds']
   ad = object.__new__(S058Adapter); ad.root = Path('.')
   for cat in ('bottle', 'carpet'):
       with np.load(ad.bank_path_for(cat), allow_pickle=False) as z:
           sc = z['exp_sc'].astype(np.float64)
       s = np.sort(sc)
       assert float(s[57]) == float(v8[cat]['tau'])
       assert float(s[58]) > float(v8[cat]['tau'])
       print(cat, 'rank58==tau:', s[57], 'rank59>tau:', s[58])
   "
   ```
2. Run isolated accounting & readiness tests:
   ```bash
   python -m pytest backend/tests/test_predict_v3_isolated.py tests/test_phase9b_explainer.py -q
   ```

