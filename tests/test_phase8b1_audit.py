import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from model.stage2.phase8br_bounded_metrics import compute_bounded_pixel_ap_auroc
import model.stage2.phase8br_bounded_metrics as bm


ROOT = Path(__file__).resolve().parents[1]


def test_phase8b1_protocol_lock_and_artifacts():
    lock = json.loads((ROOT / "docs/phase8b1/phase8b1_protocol_lock.json").read_text())
    assert "protocol_sha256" in lock
    assert "locked_inputs" in lock

    parity = json.loads((ROOT / "docs/phase8b1/external_sort_parity.json").read_text())
    assert parity["all_passed"] is True
    assert parity["ap_diff"] <= 1e-10
    assert parity["auroc_diff"] <= 1e-10
    assert parity["aupro_diff"] <= 1e-6

    comp = json.loads((ROOT / "docs/phase8b1/real_branch_complementarity.json").read_text())
    assert comp["n_def"] == 437
    assert comp["n_norm"] == 162

    eight = pd.read_csv(ROOT / "docs/phase8b1/eight_arm_reconciliation.csv")
    assert len(eight) == 8
    assert all((eight["pooled_tp"] + eight["pooled_fn"]) == 437)
    assert all((eight["pooled_fp"] + eight["pooled_tn"]) == 162)


def test_forced_multi_run_tie_crossing_exact_parity():
    rng = np.random.default_rng(1234)
    scores_list = [rng.uniform(0.0, 10.0, size=(32, 32)).astype(np.float32) for _ in range(4)]
    masks_list = [(rng.uniform(0.0, 1.0, size=(32, 32)) > 0.85).astype(np.uint8) for _ in range(4)]
    # Force an identical score tie group across all 4 images / multiple sorted runs
    for s in scores_list:
        s[4:10, 4:10] = 6.25

    s_all = np.concatenate([s.ravel() for s in scores_list])
    y_all = np.concatenate([m.ravel() for m in masks_list])
    order = np.argsort(-s_all, kind="mergesort")
    y_sorted = y_all[order]
    tp = np.cumsum(y_sorted, dtype=np.float64)
    fp = np.cumsum(1 - y_sorted, dtype=np.float64)
    s_sorted = s_all[order]
    distinct = np.r_[np.nonzero(np.diff(s_sorted))[0], len(s_sorted) - 1]
    tp_d = tp[distinct]
    fp_d = fp[distinct]
    npos = float(y_all.sum())
    nneg = float(len(y_all) - npos)
    rec = tp_d / npos
    prec = tp_d / (tp_d + fp_d)
    ap_ref = float(np.sum((rec - np.r_[0.0, rec[:-1]]) * prec))
    fpr = np.r_[0.0, fp_d / nneg]
    tpr = np.r_[0.0, tp_d / npos]
    auroc_ref = float(np.trapz(tpr, fpr))

    old_cap = bm.RUN_CAP_PIXELS
    try:
        bm.RUN_CAP_PIXELS = 400  # Forces 11 sorted runs on 4,096 pixels
        with tempfile.TemporaryDirectory() as td:
            ap_b, auroc_b = compute_bounded_pixel_ap_auroc(
                iter(zip(scores_list, masks_list)), Path(td)
            )
    finally:
        bm.RUN_CAP_PIXELS = old_cap

    assert abs(ap_b - ap_ref) <= 1e-10
    assert abs(auroc_b - auroc_ref) <= 1e-10
