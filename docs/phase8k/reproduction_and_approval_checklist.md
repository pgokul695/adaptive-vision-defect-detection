# Phase 8K — Reproduction & Approval Checklist

## Offline Readiness Verification
```bash
PYTHONPATH=. pytest tests/test_phase8k_readiness.py -q
```

## Approval Checklist Before Step A
- [ ] Approve VisA `CC BY-NC-SA 4.0` download from `amazon-science/spot-diff`.
- [ ] Choose compute scope: **Option A** (`G3 + J3` primary only, `~78 min` GPU in 2 batches) OR **Option B** (Primary + `Phase 8H` adaptive controls, `~238 min` GPU in 4–5 batches).
- [ ] Authorize **Step A** only (acquire VisA, verify `1cls.csv` hash, build banks/N2, and lock `59`-source `C1` thresholds with zero test access).
- [ ] Separate approval for **Step B** (sealed prediction + hash + single-shot scoring).

