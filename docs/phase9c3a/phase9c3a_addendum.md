# Phase 9C.3A Addendum — Offline Browser Fixture, Threshold & Accounting Audit

**Status:** **GO (for a local preview only)** — Zero threshold, artifact, or fixture discrepancy found.  
**Human Evaluation:** **NOT CONDUCTED**  
**Flags:** `ENABLE_V3_PREDICT=False`, `NEXT_PUBLIC_ENABLE_V3_PREVIEW=false` (both OFF; no live uploads or new inference executed).

---

## 1. Resolution of the Reported `5.159913` vs. `4.578360` Question

- **Finding:** There is **no** discrepancy between Phase 9A.1, Phase 8V, Phase 9C.1, and Phase 9C.3 on `carpet`:
  - `docs/phase9a1/phase9a1_report.md` (line 6) explicitly records:  
    `Boundary Source: mvtec_ad1:carpet:train/good/052.png (hist_sc = 4.57836032531176 == tau).`
  - `docs/phase8v/calibration_thresholds.json` locks `carpet.tau = 4.57836032531176`.
  - `docs/phase9c1/smoke_28_parity.csv` records `carpet,rank58_boundary` with `ref_score = 4.57836032531176`, `api_score = 4.57836032531176`, `threshold = 4.57836032531176`.
  - `docs/phase9c3/live_smoke_results.json` records `carpet_rank58_boundary` with actual HTTP `score = 4.57836032531176` and `threshold = 4.57836032531176` (`0.0` exact float64 difference vs. archived `exp_sc` and `tau`).
- **Origin of `5.159913`:** Searching the repository (`grep -rn "5.1599" docs/ model/`) shows `5.159913063049316` is the **Phase 8K VisA `pcb1`** boundary score (`visa:pcb1:pcb1/Data/Images/Normal/0224.JPG` in `docs/phase8k/step_a1_pcb1_check.json` and `docs/phase8k/step_a_thresholds_lock.json`), not MVTec AD1 `carpet`.
- **Classification of the `6.58e-10` to `4.69e-9` `abs_diff` in `docs/phase9c3/live_smoke_results.json`:** **Report / test-fixture rounding only** — `frontend/test_phase9c3_live_smoke.py` compared the full-precision HTTP `payload["score"]` against an 8-decimal-rounded `ref_score` literal (`4.57836033`, `4.77800516`, `5.32514803`, `5.58346767`), whereas the actual HTTP response scores match the full-precision archived `exp_sc` and locked `tau` values to **`0.0`** exact IEEE-754 float64 difference.

---

## 2. Independent Reconstruction of `bottle` & `carpet` Ranks 58–59

Independently reconstructed ascending ranks (`np.argsort(sc, kind="mergesort")`, 59 calibration normals per product) from `runs/phase8v/banks/bottle/g3_banks_n2_cal.npz` (`sha256: 7aa770f1...`) and `runs/phase8v/banks/carpet/g3_banks_n2_cal.npz` (`sha256: 490362a6...`) and linked to `docs/phase9c1/smoke_28_parity.csv` and `docs/phase9c3/live_smoke_results.json` (see `docs/phase9c3a/source_to_response_table.csv`):

- **`bottle` (`n_calib = 59`, `locked_tau = 4.778005160658483`, `ties_at_tau = 1`, `strict_gt_fp = 1`):**
  - Rank 58: `mvtec_ad1:bottle:train/good/061.png` (`sha256: f40106f40a441d24...`), `score = 4.778005160658483 == tau` (`normal`).
  - Rank 59: `mvtec_ad1:bottle:train/good/132.png` (`sha256: fb22cbb08c73151c...`), `score = 5.325148028206541 > tau` (`anomaly`).
- **`carpet` (`n_calib = 59`, `locked_tau = 4.57836032531176`, `ties_at_tau = 1`, `strict_gt_fp = 1`):**
  - Rank 58: `mvtec_ad1:carpet:train/good/052.png` (`sha256: a5c024af8d016ba7...`), `score = 4.57836032531176 == tau` (`normal`).
  - Rank 59: `mvtec_ad1:carpet:train/good/114.png` (`sha256: 88de2867eefd6125...`), `score = 5.5834676711207845 > tau` (`anomaly`).
- **Independence Check:** Phase 9C.1 (`model/stage2/phase9c1_smoke_test.py`) selected `np.flatnonzero(sc == tau)[0]` and `np.flatnonzero(sc > tau)[0]`, while Phase 9C.3 independently verified via `np.argsort(sc, kind="mergesort")[57]` and `[58]`. Neither shared a fixture-selection mistake; all four browser uploads trace cleanly to their exact intended sources and locked thresholds.

---

## 3. Accounting Audit & Hardening

- **Post-Disconnect Active Worker Failure Refund:** Audited `backend/app/api/routes/predict_v3.py` and added a completion callback (`_on_disconnected_worker_done` -> `_refund_after_disconnect` using `get_background_session_maker()`) so that if a client disconnects mid-inference and the active GPU worker subsequently raises an exception, `refund_credits_once` issues **exactly one** refund (`0` net charge), while a disconnected worker that **succeeds** retains the `1`-credit charge per policy.
- **Tested vs. Untested Recovery:**
  - **Tested (synthetic isolated SQLite tests in `backend/tests/test_predict_v3_isolated.py`):**
    1. Disconnected active job that subsequently fails receives exactly one refund (`9 -> 9`).
    2. Disconnected active job that succeeds keeps its `1`-credit charge (`9 -> 8`).
    3. Concurrent duplicate `consume_credits(..., reference=...)` calls cannot double-charge (`10 -> 9`).
    4. Duplicate `refund_credits_once` calls cannot double-refund, and uncharged requests cannot be refunded.
    5. Kernel `fcntl.flock` GPU ownership lock releases automatically on child process termination.
  - **Untested:** Hard process crash (`SIGKILL` / power loss) occurring *between* `consume_credits` commit and `_run_v3_sync` completion (no background reconciliation sweep exists in the current schema/architecture).

---

## 4. Decision

**GO (for a local preview only)** — Historical thresholds, Phase 9A.1 parity, Phase 9C.1 smoke pairs, and Phase 9C.3 browser smoke evidence are all consistent to `0.0` float64 difference. No corrective uploads are required. **Human evaluation remains `NOT CONDUCTED`**.

