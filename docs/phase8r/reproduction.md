# Phase 8R Reproduction

```bash
python -m pytest tests/test_phase8r_audit.py -q
python -m model.stage2.phase8r_audit --max-workers 4
```

Protocol and SHA-256 lock:
- `docs/phase8r/phase8r_protocol.yaml`
- `docs/phase8r/phase8r_protocol_lock.json`

