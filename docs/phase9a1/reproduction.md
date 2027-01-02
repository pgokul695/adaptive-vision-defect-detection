# Phase 9A.1 Reproduction

```bash
python -m pytest tests/test_phase9a1_recovery.py tests/test_phase9a_s0_58_adapter.py -q
python -m model.stage2.phase9a1_recover --profile-screw
python -m model.stage2.phase9a1_recover --recover-dev5
python -m model.stage2.phase9a1_recover --verify-826
```

