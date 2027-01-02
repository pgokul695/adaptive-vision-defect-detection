# Phase 9A.2 Reproduction

```bash
python -m pytest tests/test_phase9a2_replay.py -q
python -m model.stage2.phase9a2_replay --prepare-and-reconcile
python -m model.stage2.phase9a2_replay --replay-test
python -m model.stage2.phase9a2_replay --evaluate-parity
```

