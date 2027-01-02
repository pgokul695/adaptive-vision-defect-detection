# Phase 8T Reproduction

```bash
python -m pytest tests/test_phase8t_eval.py -q
python -m model.stage2.phase8t_eval --calibrate-only
python -m model.stage2.phase8t_eval --eval-test
```

Protocol and SHA-256 locks:
- `docs/phase8t/phase8t_protocol.yaml`
- `docs/phase8t/phase8t_protocol_lock.json`
- `docs/phase8t/calibration_thresholds_lock.json`

