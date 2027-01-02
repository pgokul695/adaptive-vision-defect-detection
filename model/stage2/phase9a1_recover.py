"""Phase 9A.1 — Recover dev_5 S0_58 FP32 Banks/N2 & Verify 826-Source Byte-Level Parity.

Training-normal and calibration-normal access ONLY (zero test-data access).
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import resource
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from model.backbones.cnn_backbone import CNNBackbone
from model.stage2.phase8g_extract import MultiBlockDINOv2
from model.stage2.phase8v_run import _fit_and_save_category_banks
from model.stage5.s0_58_adapter import DEV_5, ELIGIBLE_14, ROOT, S058Adapter

DOCS_8J = ROOT / "docs/phase8j"
DOCS_9A1 = ROOT / "docs/phase9a1"
RUNS_9A1 = ROOT / "runs/phase9a1"


def recover_category_dev5(
    cat: str,
    inv: dict[str, Any],
    by_sid: dict[str, dict[str, Any]],
    dino: MultiBlockDINOv2,
    cnn_s0: CNNBackbone,
    device: torch.device,
) -> dict[str, Any]:
    """Reconstruct lossless FP32 banks & LOSO N2 for one dev_5 product using exact 8J/8M splits."""
    assert cat in DEV_5
    cat_inv = inv[cat]
    split = {
        "fit_sids": list(cat_inv["rebuilt_fit_ids"]),
        "exp_sids": list(cat_inv["expanded_calib_ids"]),
    }
    assert len(set(split["fit_sids"]) & set(split["exp_sids"])) == 0

    # Temporarily write into runs/phase9a1/banks/{cat}/g3_banks_n2_cal.npz
    out_dir = RUNS_9A1 / "banks" / cat
    out_dir.mkdir(parents=True, exist_ok=True)
    bank_path = out_dir / "g3_banks_n2_cal.npz"

    # Reuse exact _fit_and_save_category_banks logic by monkeypatching RUNS_8V -> RUNS_9A1
    import model.stage2.phase8v_run as p8v
    orig_runs = p8v.RUNS_8V
    p8v.RUNS_8V = RUNS_9A1
    try:
        res = _fit_and_save_category_banks(cat, split, by_sid, dino, cnn_s0, device)
    finally:
        p8v.RUNS_8V = orig_runs

    # Verify against Phase 8J archived exp_sc
    z8j = np.load(ROOT / "runs/phase8j/cache" / cat / "rebuilt_scores.npz", allow_pickle=False)
    z9a1 = np.load(bank_path, allow_pickle=False)
    max_8j_diff = float(np.max(np.abs(z9a1["exp_sc"] - z8j["exp_sc"])))
    z8j.close(); z9a1.close()
    assert max_8j_diff < 1e-5, f"{cat}: 8J exp_sc diff {max_8j_diff}"

    res["artifact_origin"] = "reconstructed_phase9a1"
    res["max_abs_diff_vs_8j_exp_sc"] = max_8j_diff
    return res


def cmd_profile_screw(root: Path) -> None:
    DOCS_9A1.mkdir(parents=True, exist_ok=True)
    inv = json.loads((DOCS_8J / "nominal_source_inventory.json").read_text(encoding="utf-8"))
    p1 = json.loads((root / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    by_sid = {str(s["sample_id"]): s for s in p1["samples"]}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dino = MultiBlockDINOv2().to(device)
    cnn_s0 = CNNBackbone("resnet50", pretrained=True, out_indices=(1,)).to(device)
    cnn_s0.eval()

    res = recover_category_dev5("screw", inv, by_sid, dino, cnn_s0, device)
    res["projected_5cat_gpu_min"] = round(res["elapsed_s"] * 5.0 / 60.0, 2)
    res["free_disk_gib"] = round(shutil.disk_usage(root).free / (1024 ** 3), 2)
    (DOCS_9A1 / "profiling_screw.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    assert res["projected_5cat_gpu_min"] <= 60.0
    assert res["peak_rss_gib"] < 8.0 and res["free_disk_gib"] >= 15.0


def cmd_recover_dev5(root: Path) -> None:
    DOCS_9A1.mkdir(parents=True, exist_ok=True)
    inv = json.loads((DOCS_8J / "nominal_source_inventory.json").read_text(encoding="utf-8"))
    p1 = json.loads((root / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    by_sid = {str(s["sample_id"]): s for s in p1["samples"]}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dino = MultiBlockDINOv2().to(device)
    cnn_s0 = CNNBackbone("resnet50", pretrained=True, out_indices=(1,)).to(device)
    cnn_s0.eval()

    logs = []
    for cat in DEV_5:
        bp = RUNS_9A1 / "banks" / cat / "g3_banks_n2_cal.npz"
        if bp.exists():
            logs.append({"category": cat, "resumed": True, "artifact_origin": "reconstructed_phase9a1", "bank_sha256": hashlib.sha256(bp.read_bytes()).hexdigest()})
        else:
            logs.append(recover_category_dev5(cat, inv, by_sid, dino, cnn_s0, device))
        gc.collect()
    (DOCS_9A1 / "dev5_recovery_inventory.json").write_text(json.dumps(logs, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"recovered": len(logs)}, indent=2))


def cmd_verify_826(root: Path) -> None:
    DOCS_9A1.mkdir(parents=True, exist_ok=True)
    ad1_dir = root / "mvtec_anomaly_detection"
    p1 = json.loads((root / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    by_sid = {str(s["sample_id"]): s for s in p1["samples"]}

    adapter = S058Adapter(root=root, max_resident_products=2)
    rows = []
    t0 = time.perf_counter()

    for cat in ELIGIBLE_14:
        bp = adapter.bank_path_for(cat)
        with np.load(bp, allow_pickle=False) as z:
            exp_sids = [str(x) for x in z["exp_sids"]]
            hist_sc = z["exp_sc"].astype(np.float64)
        tau = adapter.thresholds[cat]
        diffs = []
        exact_cnt = 0
        mismatches = 0
        boundary_ties = 0
        for sid, hsc in zip(exp_sids, hist_sc):
            img_bytes = (ad1_dir / by_sid[sid]["image_path"]).read_bytes()
            out = adapter.predict(cat, img_bytes)
            d = abs(out["score"] - float(hsc))
            diffs.append(d)
            if d == 0.0:
                exact_cnt += 1
            if float(hsc) == tau:
                boundary_ties += 1
            if (out["decision"] == "anomaly") != (float(hsc) > tau):
                mismatches += 1
        max_d = float(max(diffs))
        assert max_d <= 1e-5 and mismatches == 0, f"{cat}: max_d={max_d}, mism={mismatches}"
        rows.append({
            "category": cat,
            "origin": "reconstructed_phase9a1" if cat in DEV_5 else "historical_phase8v",
            "n_calib": len(exp_sids),
            "exact_zero_diff_count": exact_cnt,
            "max_abs_score_diff": max_d,
            "boundary_ties_eq_tau": boundary_ties,
            "decision_mismatches": mismatches,
        })

    # Verify repeated requests & product-switch cache eviction
    rep_bytes = (ad1_dir / by_sid[json.loads((root / "docs/phase8v/calibration_splits.json").read_text())["bottle"]["exp_sids"][0]]["image_path"]).read_bytes()
    r1 = adapter.predict("bottle", rep_bytes)
    _ = adapter.predict("carpet", (ad1_dir / by_sid[json.loads((root / "docs/phase8v/calibration_splits.json").read_text())["carpet"]["exp_sids"][0]]["image_path"]).read_bytes())
    _ = adapter.predict("screw", (ad1_dir / by_sid[json.loads((DOCS_8J / "nominal_source_inventory.json").read_text())["screw"]["expanded_calib_ids"][0]]["image_path"]).read_bytes())
    assert "bottle" not in adapter._bank_cache  # evicted due to max_resident_products=2
    r2 = adapter.predict("bottle", rep_bytes)
    assert r1["score"] == r2["score"] and r1["decision"] == r2["decision"]

    with open(DOCS_9A1 / "parity_826_table.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    res_log = {
        "verify_826_duration_sec": round(time.perf_counter() - t0, 2),
        "total_sources_verified": sum(r["n_calib"] for r in rows),
        "total_decision_mismatches": sum(r["decision_mismatches"] for r in rows),
        "max_abs_score_diff_all_14": max(r["max_abs_score_diff"] for r in rows),
        "repeat_after_eviction_exact_match": True,
        "peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2), 3),
        "free_disk_gib": round(shutil.disk_usage(root).free / (1024 ** 3), 2),
    }
    (DOCS_9A1 / "resource_log.json").write_text(json.dumps(res_log, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res_log, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 9A.1 dev_5 recovery & 826-source parity")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--profile-screw", action="store_true")
    parser.add_argument("--recover-dev5", action="store_true")
    parser.add_argument("--verify-826", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.profile_screw:
        cmd_profile_screw(root)
    elif args.recover_dev5:
        cmd_recover_dev5(root)
    elif args.verify_826:
        cmd_verify_826(root)
    else:
        raise SystemExit("Specify --profile-screw, --recover-dev5, or --verify-826")


if __name__ == "__main__":
    main()

