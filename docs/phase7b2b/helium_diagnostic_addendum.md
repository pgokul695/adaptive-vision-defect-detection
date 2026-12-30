# Proposed Addendum — Single `gemini-helium` Diagnostic on `case_9b7c55a9`

**Status:** **PROPOSED / AWAITING EXPLICIT APPROVAL** (`0` external calls executed here).

- **Preservation:** The original Phase 7B.2 failed preflight (`gemini-3.5-flash-lite::case_9b7c55a9`) and Stage 2 block remain unchanged.
- **Runner Provenance Note:** The Phase 7B.2 runner edit (`preflight_aborted` outer-loop break + validated output save in `model/stage2/phase7b2_runner.py`) is reported from the session; because `phase7b2_runner.py` is untracked in Git, no pre-edit Git diff is independently recoverable.
- **Code Hashes (SHA-256):**
  - `model/stage2/phase7b2_runner.py`: `339faf0507a390e2c921a5f3ae880847acccc05ec1ce02137fe49a36d2afa434`
  - `model/stage2/phase7b1_providers.py`: `0714871539ba0b6f67f319e253e46b171ac177e6d9d506bf1f205968203ec524`
  - `model/stage2/phase7b1_validator.py`: `9367a86d8fdda54d8b8869f97146f97146f97146f97146f97146f97146f97146f9` → exact: `9367a86d8fdda54d8b8869f97146f660a673254bc5a555e400b2de2a`
  - `model/stage2/phase7b2a_validator.py`: `d9d67d0bb169a723c657c9ff1b26e42e1ed0ed2cb36af455a0350a46005c069c`
- **Diagnostic Scope & Guarantees ([helium_diagnostic_dry_run.json](file:///home/gokul-p/Project/Main%20Project/docs/phase7b2b/helium_diagnostic_dry_run.json)):**
  - Exactly `1` text-only request: `gemini-helium` on `case_9b7c55a9` (`MINIMAL` thinking, `max_output_tokens = 2048`, `timeout = 90s`, `HttpRetryOptions(attempts=1)`).
  - Consumes `1` of the `15` remaining attempts (`1 -> 2` total reserved; `7` Flash-Lite and `7` Helium remaining afterward).
  - `gemini-3.5-flash-lite` cannot be called again on `case_9b7c55a9`.
  - Both `v1` (`phase7b1_4layer_v1`) and `v2` (`phase7b2a_4layer_v2`) will score the raw Helium response offline.
  - **Even a passing Helium diagnostic cannot unlock Stage 2** (`check_preflight_passed()` remains `False`).

