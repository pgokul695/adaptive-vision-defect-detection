"""Phase 5A Task 1: Verify cross-study joins, leakage isolation, and known-routing baseline."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent.parent


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    out_dir = ROOT_DIR / "docs/phase5a"
    out_dir.mkdir(parents=True, exist_ok=True)

    p1 = json.loads((ROOT_DIR / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    rc = json.loads((ROOT_DIR / "model/data/manifests/v1/r_closed_stage1_mvtec_ad1.json").read_text(encoding="utf-8"))
    art_inv = json.loads((ROOT_DIR / "docs/phase2/artifact_inventory.json").read_text(encoding="utf-8"))
    router = joblib.load(ROOT_DIR / art_inv["closed_set_router"]["path"])
    assert _sha256_file(ROOT_DIR / art_inv["closed_set_router"]["path"]) == art_inv["closed_set_router"]["sha256"]

    s1_meta = json.loads(
        (ROOT_DIR / "runs/phase2/cache/mobilenetv3_small_final_gap_test_final_e43625ac0048.meta.json").read_text(encoding="utf-8")
    )
    p0_npz = np.load(ROOT_DIR / "runs/phase3f1/p0_patch_nn_test_final.npz", allow_pickle=False)
    bank_inv = json.loads((ROOT_DIR / "docs/phase3f1/bank_inventory.json").read_text(encoding="utf-8"))
    cal_lock = json.loads((ROOT_DIR / "docs/phase4a/p0_per_category_calibration_lock.json").read_text(encoding="utf-8"))
    cv_manifest = json.loads((ROOT_DIR / "docs/phase4a/phase4a_cv_manifest.json").read_text(encoding="utf-8"))
    oof_df = pd.read_csv(ROOT_DIR / "docs/phase4a/oof_predictions.csv")

    # 1. Reconcile 1,725 test_final IDs across P1, R-CLOSED, Stage 1 cache, and P0 NPZ
    p1_test = {s["sample_id"]: s for s in p1["samples"] if s["experimental_split"] == "test_final"}
    rc_test = {s["sample_id"]: s for s in rc["samples"] if s["experimental_split"] == "test_final"}
    s1_ids = list(s1_meta["sample_ids"])
    p0_ids = [str(x) for x in p0_npz["sample_id"].tolist()]

    assert len(p1_test) == 1725
    assert set(p1_test.keys()) == set(rc_test.keys()) == set(s1_ids) == set(p0_ids)
    assert len(set(s1_ids)) == 1725 and len(set(p0_ids)) == 1725

    # Verify image hashes and category IDs match between P1 and R-CLOSED
    for sid, s_p1 in p1_test.items():
        s_rc = rc_test[sid]
        assert s_p1["image_sha256"] == s_rc["image_sha256"]
        assert s_p1["category"] == s_rc["category"]
        assert int(s_p1["category_id"]) == int(s_rc["category_id"])

    # Verify router class_names and category_id_map match P1
    p1_cat_id_map = {s["category"]: int(s["category_id"]) for s in p1["samples"]}
    assert router["category_id_map"] == p1_cat_id_map
    assert set(router["class_names"]) == set(p1_cat_id_map.keys())
    assert router["training_manifest_hash"] == rc["manifest_hash"]

    # 2. Leakage isolation checks
    # 2a. R-CLOSED train/val/calib vs test_final
    rc_non_test = [s for s in rc["samples"] if s["experimental_split"] != "test_final"]
    rc_non_test_ids = {s["sample_id"] for s in rc_non_test}
    rc_non_test_hashes = {s["image_sha256"] for s in rc_non_test}
    rc_test_hashes = {s["image_sha256"] for s in rc_test.values()}
    assert len(rc_non_test_ids & set(rc_test.keys())) == 0
    exact_hash_overlap_rc = len(rc_non_test_hashes & rc_test_hashes)

    # 2b. P0 banks vs test_final
    import torch
    p0_bank_sids = set()
    for b in bank_inv["banks"]:
        bp = ROOT_DIR / f"runs/phase3f1/banks/{b['category']}_bank.pt"
        assert _sha256_file(bp) == b["file_sha256"]
        bk = torch.load(bp, map_location="cpu", weights_only=False)
        p0_bank_sids.update(bk["source_sample_ids"])
    assert len(p0_bank_sids & set(p1_test.keys())) == 0
    p1_train_hashes = {s["image_sha256"] for s in p1["samples"] if s["sample_id"] in p0_bank_sids}
    exact_hash_overlap_p0 = len(p1_train_hashes & rc_test_hashes)

    # 2c. Phase 4A CV fold isolation
    cv_samples = {s["sample_id"]: s for s in cv_manifest["samples"]}
    assert len(cv_samples) == 1228
    assert set(cv_samples.keys()).issubset(set(p1_test.keys()))
    assert set(oof_df["sample_id"].tolist()) == set(cv_samples.keys())
    for _, row in oof_df.iterrows():
        assert int(row["fold"]) == int(cv_samples[row["sample_id"]]["fold"])
        assert row["category"] == cv_samples[row["sample_id"]]["category"]
        assert row["true_class"] == cv_samples[row["sample_id"]]["defect_type"]

    # 3. Reconcile 1,725 detection population vs 1,683 eligible subset + toothbrush
    n_norm_15 = sum(1 for s in p1_test.values() if s["status"] == "normal")
    n_def_15 = sum(1 for s in p1_test.values() if s["status"] == "anomalous")
    tb_norm = sum(1 for s in p1_test.values() if s["category"] == "toothbrush" and s["status"] == "normal")
    tb_def = sum(1 for s in p1_test.values() if s["category"] == "toothbrush" and s["status"] == "anomalous")
    elig_norm = sum(1 for s in p1_test.values() if s["category"] != "toothbrush" and s["status"] == "normal")
    elig_def = sum(1 for s in p1_test.values() if s["category"] != "toothbrush" and s["status"] == "anomalous")
    assert (n_norm_15, n_def_15) == (467, 1258)
    assert (tb_norm, tb_def) == (12, 30)
    assert (elig_norm, elig_def) == (455, 1228)
    assert elig_norm + elig_def == 1683

    # 4. Reproduce known-routing baseline (595 / 291 / 342 / 42) from P0 NPZ + cal_lock + OOF
    p0_idx = {str(sid): i for i, sid in enumerate(p0_npz["sample_id"].tolist())}
    percat_thr = {cat: float(info["threshold_95pct"]) for cat, info in cal_lock["per_category"].items()}

    det_correct = det_mistyped = missed = 0
    for _, row in oof_df.iterrows():
        sid = row["sample_id"]
        cat = row["category"]
        sc = float(p0_npz["anomaly_score"][p0_idx[sid]])
        det = int(sc >= percat_thr[cat])
        assert det == int(row["det_P0_percat"]), f"Mismatch on {sid}"
        if det == 0:
            missed += 1
        elif row["pred_full_image"] == row["true_class"]:
            det_correct += 1
        else:
            det_mistyped += 1

    fa_14 = 0
    fa_15 = 0
    for sid, s in p1_test.items():
        if s["status"] == "normal":
            sc = float(p0_npz["anomaly_score"][p0_idx[sid]])
            if sc >= percat_thr[s["category"]]:
                fa_15 += 1
                if s["category"] != "toothbrush":
                    fa_14 += 1

    assert (det_correct, det_mistyped, missed, fa_14) == (595, 291, 342, 42), (
        det_correct, det_mistyped, missed, fa_14
    )

    report = {
        "p1_manifest_hash": p1["manifest_hash"],
        "r_closed_manifest_hash": rc["manifest_hash"],
        "closed_set_router_sha256": art_inv["closed_set_router"]["sha256"],
        "phase4a_cv_manifest_hash": cv_manifest["manifest_hash"],
        "population_reconciliation": {
            "total_test_final_15": 1725,
            "normal_15": n_norm_15,
            "defective_15": n_def_15,
            "toothbrush_excluded": {"normal": tb_norm, "defective": tb_def, "total": tb_norm + tb_def},
            "eligible_14": {"normal": elig_norm, "defective": elig_def, "total": elig_norm + elig_def},
        },
        "leakage_checks": {
            "r_closed_id_overlap": 0,
            "r_closed_exact_image_hash_overlap": exact_hash_overlap_rc,
            "p0_bank_id_overlap": 0,
            "p0_bank_exact_image_hash_overlap": exact_hash_overlap_p0,
            "phase4a_oof_fold_and_id_verified": True,
        },
        "known_routing_baseline_verified": {
            "detected_and_correctly_typed": det_correct,
            "detected_but_mistyped": det_mistyped,
            "missed": missed,
            "false_alarms_eligible_14": fa_14,
            "false_alarms_all_15": fa_15,
        },
    }
    (out_dir / "join_reconciliation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
