"""Phase 8J Step 1: CPU-only audit of G3 C0/C1 transitions, 32 combos, and nominal source inventory."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
AD1_DIR = ROOT / "mvtec_anomaly_detection"
CACHE_8E = ROOT / "runs/phase8e/cache"
CACHE_8G = ROOT / "runs/phase8g/cache"
PRED_8B = ROOT / "runs/phase8b/predictions"
DOCS_8J = ROOT / "docs/phase8j"

CATS = ["screw", "cable", "grid", "capsule", "wood"]


def _n2_apply(d_arr: np.ndarray, sorted_ref: np.ndarray, n2_scale: float) -> np.ndarray:
    flat = d_arr.ravel()
    n_tot = len(sorted_ref)
    idx_ge = np.searchsorted(sorted_ref, flat, side="left")
    return (-np.log((1.0 + (n_tot - idx_ge)) / (n_tot + 1.0)) / n2_scale).reshape(d_arr.shape).astype(np.float32)


def _s1_score(m448: np.ndarray) -> float:
    return float(np.sort(m448.ravel())[-2008:].mean())


def main() -> None:
    DOCS_8J.mkdir(parents=True, exist_ok=True)
    p1 = json.loads((ROOT / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text())
    m_by_sid = {str(s["sample_id"]): s for s in p1["samples"]}
    th_8i = json.loads((ROOT / "docs/phase8i/calibration_threshold_lock.json").read_text())["thresholds"]

    # 1. Reproduce G3 C0 and C1 decisions & transitions
    trans_rows = []
    per_cat_counts: Dict[str, Dict[str, tuple[int, int]]] = {c: {} for c in CATS}

    for cat in CATS:
        c8e = np.load(CACHE_8E / cat / "dino_bank_and_splits.npz", allow_pickle=True)
        t8g = np.load(CACHE_8G / cat / "test_n2_maps.npz", allow_pickle=True)
        with np.load(PRED_8B / f"{cat}_predictions.npz", allow_pickle=True) as z:
            sids = [str(x) for x in z["sample_id"].tolist()]
            y = z["is_anomalous"].astype(np.int32)
        s2 = _n2_apply(c8e["dv2_test"], c8e["sorted_dino_tr"], float(c8e["n2_scale"][0]))
        th_c0 = float(th_8i[cat]["G3"]["C0_threshold"])
        th_c1 = float(th_8i[cat]["G3"]["C1_threshold"])

        tp0 = fp0 = tp1 = fp1 = 0
        for i, sid in enumerate(sids):
            m448 = 0.25 * (
                cv2.resize(t8g["cnn_s0"][i], (448, 448))
                + cv2.resize(t8g["b6_s1"][i], (448, 448))
                + cv2.resize(s2[i], (448, 448))
                + cv2.resize(t8g["b9_s3"][i], (448, 448))
            )
            sc = _s1_score(m448)
            p0 = sc >= th_c0
            p1_d = sc > th_c1
            assert not (p1_d and not p0), f"C1 introduced new positive on {sid}!"
            if y[i] == 1:
                tp0 += int(p0); tp1 += int(p1_d)
                m_nat = (np.array(Image.open(AD1_DIR / m_by_sid[sid]["mask_path"]).convert("L")) > 0)
                sbin = "tiny" if float(m_nat.mean()) <= 0.005 else "non_tiny"
            else:
                fp0 += int(p0); fp1 += int(p1_d)
                sbin = "normal"
            if p0 != p1_d:
                trans_rows.append({
                    "category": cat, "sample_id": sid, "is_anomalous": int(y[i]),
                    "size_bin": sbin, "score": round(sc, 6), "c0_pred": int(p0), "c1_pred": int(p1_d),
                    "transition": "TP_lost_C0_to_C1" if y[i] == 1 else "FP_removed_C0_to_C1",
                })
        per_cat_counts[cat]["C0"] = (tp0, fp0)
        per_cat_counts[cat]["C1"] = (tp1, fp1)

    assert sum(per_cat_counts[c]["C0"][0] for c in CATS) == 399
    assert sum(per_cat_counts[c]["C0"][1] for c in CATS) == 19
    assert sum(per_cat_counts[c]["C1"][0] for c in CATS) == 363
    assert sum(per_cat_counts[c]["C1"][1] for c in CATS) == 7
    pd.DataFrame(trans_rows).to_csv(DOCS_8J / "archived_c0_c1_transitions.csv", index=False)

    # 2. Enumerate all 32 product-wise C0/C1 combinations
    combo_rows = []
    for mask in range(32):
        tp_sum = fp_sum = 0
        assign = {}
        for idx, cat in enumerate(CATS):
            rule = "C1" if ((mask >> idx) & 1) else "C0"
            assign[cat] = rule
            t_v, f_v = per_cat_counts[cat][rule]
            tp_sum += t_v; fp_sum += f_v
        combo_rows.append({
            **assign,
            "total_tp": tp_sum, "total_fp": fp_sum,
            "meets_both_394_and_8": bool(tp_sum >= 394 and fp_sum <= 8),
        })
    df_c = pd.DataFrame(combo_rows)
    df_c.to_csv(DOCS_8J / "thirty_two_combinations.csv", index=False)

    # 3. Inventory nominal sources & construct deterministic 59-source calibration + remaining fit split
    inv: Dict[str, Any] = {}
    for cat in CATS:
        by_split: Dict[str, List[Dict[str, Any]]] = {}
        for s in p1["samples"]:
            if s["category"] == cat and s["defect_type"] == "good":
                by_split.setdefault(s["experimental_split"], []).append(s)
        tr_recs = sorted(by_split["train_nominal"], key=lambda x: hashlib.sha256(str(x["sample_id"]).encode()).hexdigest())
        cal_recs = sorted(by_split["calib_nominal"], key=lambda x: str(x["sample_id"]))
        need = 59 - len(cal_recs)
        extra_cal = tr_recs[:need]
        fit_recs = sorted(tr_recs[need:], key=lambda x: str(x["sample_id"]))
        expanded_cal = sorted(cal_recs + extra_cal, key=lambda x: str(x["sample_id"]))

        assert len(expanded_cal) == 59
        assert len({r["sample_id"] for r in expanded_cal} & {r["sample_id"] for r in fit_recs}) == 0
        inv[cat] = {
            "counts_in_manifest": {k: len(v) for k, v in by_split.items()},
            "small_calib_n": len(cal_recs),
            "expanded_calib_n": len(expanded_cal),
            "rebuilt_fit_n": len(fit_recs),
            "small_calib_ids": [str(r["sample_id"]) for r in cal_recs],
            "expanded_calib_ids": [str(r["sample_id"]) for r in expanded_cal],
            "rebuilt_fit_ids": [str(r["sample_id"]) for r in fit_recs],
            "note": "No unused normals exist outside train_nominal/val_nominal/calib_nominal; expanded_calib repurposes train_nominal images deterministically by sha256(sample_id).",
        }
    (DOCS_8J / "nominal_source_inventory.json").write_text(json.dumps(inv, indent=2), encoding="utf-8")

    max_tp_le8 = int(df_c[df_c["total_fp"] <= 8]["total_tp"].max())
    min_fp_ge394 = int(df_c[df_c["total_tp"] >= 394]["total_fp"].min())
    any_both = bool(df_c["meets_both_394_and_8"].any())
    print(f"32 COMBOS: max_tp_at_fp<=8={max_tp_le8}, min_fp_at_tp>=394={min_fp_ge394}, any_meets_both={any_both}")
    for cat in CATS:
        print(cat, inv[cat]["counts_in_manifest"], "-> small=", inv[cat]["small_calib_n"], "exp=", inv[cat]["expanded_calib_n"], "fit=", inv[cat]["rebuilt_fit_n"])


if __name__ == "__main__":
    main()
