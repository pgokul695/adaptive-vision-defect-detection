# Reproduction Index (Offline CPU/GPU Verification)

- **Phase 9A.2 `S0_58` Replay:** `python -m model.stage5.s0_58_adapter` (see `docs/phase9a2/reproduction.md`).
- **Phase 9B XAI Audit:** `python -m pytest tests/test_phase9b_explainer.py -q`.
- **Phase 9C.3 / 9D.1 Isolated Backend Tests:** `python -m pytest backend/tests/test_predict_v3_isolated.py backend/tests/test_predict_v3_auto_isolated.py -q`.
- **Phase 9D Offline Routing:** `python -m pytest tests/test_phase9d_routed_eval.py -q && python -m model.stage2.phase9d_routed_eval`.
- **Phase 9E Paired Typing:** `python -m pytest tests/test_phase9e_typing_eval.py -q && python -m model.stage2.phase9e_typing_eval`.
- **Phase 9F Guided-Crop Typing:** `python -m pytest tests/test_phase9f_crop_typing.py -q && python -m model.stage4.phase9f_crop_typing --run-all`.
- **Phase 9G Selective Typing:** `python -m pytest tests/test_phase9g_selective_typing.py -q && python -m model.stage4.phase9g_selective_typing`.

