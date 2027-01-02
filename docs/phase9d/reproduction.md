# Phase 9D Reproduction Guide

1. Run unsupported-route synthetic tests:
   ```bash
   python -m pytest tests/test_phase9d_routed_eval.py -q
   ```
2. Run the offline paired Phase 9D evaluation (`1,683` eligible MVTec AD1 sources, `<= 10` misrouted inference cap):
   ```bash
   python -m model.stage2.phase9d_routed_eval
   ```
3. Outputs are written to `docs/phase9d/phase9d_protocol_lock.json`, `runs/phase9d/router_outputs_sealed.json`, `runs/phase9d/routed_predictions_sealed.json`, `docs/phase9d/phase9d_summary.json`, and `docs/phase9d/phase9d_report.md`.

