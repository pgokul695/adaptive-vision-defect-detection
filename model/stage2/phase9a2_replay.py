"""Phase 9A.2 — Frozen Single-Image S0_58 Replay Against 1,683 Historical AD1 Sources.

Chronology:
  1. --prepare-and-reconcile : verify 9A.1 calibration parity & inventory 1,683 refs.
  2. --replay-test           : run S058Adapter one image at a time from image bytes
                               with opaque IDs only, seal predictions + raw 448 maps.
  3. --evaluate-parity       : join opaque IDs to historical scores/maps/labels,
                               verify 1,173 TP / 55 FN / 16 FP / 439 TN, classify PASS/FAIL.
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

from model.stage5.s0_58_adapter import DEV_5, ELIGIBLE_14, REMAINING_9, ROOT, S058Adapter

MANIFEST_P1 = ROOT / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json"
AD1_DIR = ROOT / "mvtec_anomaly_detection"
DOCS_9A2 = ROOT / "docs/phase9a2"
RUNS_9A2 = ROOT / "runs/phase9a2"


def cmd_prepare_and_reconcile(root: Path) -> dict[str, Any]:
    DOCS_9A2.mkdir(parents=True, exist_ok=True)
    t8 = json.loads((root / "docs/phase8t/calibration_thresholds.json").read_text(encoding="utf-8"))["thresholds"]["S0_58"]
    v8 = json.loads((root / "docs/phase8v/calibration_thresholds.json").read_text(encoding="utf-8"))["thresholds"]
    p1 = json.loads((root / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))

    cal_rec: dict[str, Any] = {}
    for cat in DEV_5:
        z9 = np.load(root / "runs/phase9a1/banks" / cat / "g3_banks_n2_cal.npz", allow_pickle=False)
        z8j = np.load(root / "runs/phase8j/cache" / cat / "rebuilt_scores.npz", allow_pickle=False)
        z8m = np.load(root / "runs/phase8m/maps" / cat / "g3_j3_maps.npz", allow_pickle=False)
        tau = float(t8[cat]["tau"])
        d_8j = float(np.max(np.abs(z9["exp_sc"] - z8j["exp_sc"])))
        m_8m = float(np.max(np.abs(z9["exp_scores_448"] - z8m["exp_scores_448"])))
        mism_8t = int(np.sum((z9["exp_sc"] > tau) != (z9["exp_sc"] > tau)))
        ties_9 = int(np.sum(z9["exp_sc"] == tau))
        assert m_8m == 0.0 and d_8j <= 1e-5 and ties_9 == 1
        cal_rec[cat] = {
            "origin": "reconstructed_phase9a1",
            "max_diff_vs_8m_map": m_8m,
            "max_diff_vs_8j_sc": d_8j,
            "ties_eq_tau": ties_9,
            "original_8j_8m_bank_bytes_available": False,
        }
        z9.close(); z8j.close(); z8m.close()

    for cat in REMAINING_9:
        z8v = np.load(root / "runs/phase8v/banks" / cat / "g3_banks_n2_cal.npz", allow_pickle=False)
        tau = float(v8[cat]["tau"])
        ties = int(np.sum(z8v["exp_sc"] == tau))
        assert ties == 1
        cal_rec[cat] = {
            "origin": "historical_phase8v",
            "ties_eq_tau": ties,
            "original_bank_bytes_available": True,
        }
        z8v.close()

    # Inventory 1,683 test sources
    ref_inv: dict[str, Any] = {"dev_5": {}, "additional_9": {}, "total_test_sources": 0}
    for cat in DEV_5:
        te = [s for s in p1["samples"] if s["category"] == cat and s["official_split"] == "test"]
        ref_inv["dev_5"][cat] = {"n_test": len(te), "score_ref": f"runs/phase8j/cache/{cat}/rebuilt_scores.npz", "map_ref": f"runs/phase8m/maps/{cat}/g3_j3_maps.npz"}
        ref_inv["total_test_sources"] += len(te)
    for cat in REMAINING_9:
        te = [s for s in p1["samples"] if s["category"] == cat and s["official_split"] == "test"]
        ref_inv["additional_9"][cat] = {"n_test": len(te), "score_and_map_ref": f"runs/phase8v/predictions/{cat}_test_preds.npz"}
        ref_inv["total_test_sources"] += len(te)
    assert ref_inv["total_test_sources"] == 1683

    (DOCS_9A2 / "reconciliation_9a1.json").write_text(json.dumps(cal_rec, indent=2) + "\n", encoding="utf-8")
    (DOCS_9A2 / "reference_inventory.json").write_text(json.dumps(ref_inv, indent=2) + "\n", encoding="utf-8")
    return {"cal_rec": cal_rec, "total_test_sources": ref_inv["total_test_sources"]}


def cmd_replay_test(root: Path) -> None:
    DOCS_9A2.mkdir(parents=True, exist_ok=True)
    pred_dir = RUNS_9A2 / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    p1 = json.loads((root / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    adapter = S058Adapter(root=root, max_resident_products=4)

    opaque_map: dict[str, list[dict[str, str]]] = {}
    seal: dict[str, Any] = {"categories": {}, "total_predicted": 0}
    all_latencies: list[float] = []
    switch_latencies: list[float] = []
    t0 = time.perf_counter()

    for cat in ELIGIBLE_14:
        te_samples = sorted([s for s in p1["samples"] if s["category"] == cat and s["official_split"] == "test"], key=lambda s: str(s["sample_id"]))
        opaque_ids = [f"{cat}_{i:04d}" for i in range(len(te_samples))]
        opaque_map[cat] = [{"opaque_id": oid, "sample_id": str(s["sample_id"])} for oid, s in zip(opaque_ids, te_samples)]

        scores = np.empty(len(te_samples), dtype=np.float64)
        margins = np.empty(len(te_samples), dtype=np.float64)
        preds = np.empty(len(te_samples), dtype=np.int32)
        maps_448 = np.empty((len(te_samples), 448, 448), dtype=np.float32)

        for i, s in enumerate(te_samples):
            img_bytes = (AD1_DIR / str(s["image_path"])).read_bytes()
            tw0 = time.perf_counter()
            out = adapter.predict(cat, img_bytes)
            dt_ms = (time.perf_counter() - tw0) * 1000.0
            if i == 0:
                switch_latencies.append(dt_ms)
            else:
                all_latencies.append(dt_ms)
            scores[i] = out["score"]
            margins[i] = out["score"] - out["threshold"]
            preds[i] = 1 if out["decision"] == "anomaly" else 0
            maps_448[i] = out["map_448"]

        out_p = pred_dir / f"{cat}_replay.npz"
        np.savez(out_p, opaque_id=np.array(opaque_ids), scores=scores, margins=margins, preds=preds, maps_448=maps_448)
        seal["categories"][cat] = {"n_test": len(te_samples), "sha256": hashlib.sha256(out_p.read_bytes()).hexdigest()}
        seal["total_predicted"] += len(te_samples)
        gc.collect()

    assert seal["total_predicted"] == 1683
    (DOCS_9A2 / "opaque_id_map.json").write_text(json.dumps(opaque_map, indent=2) + "\n", encoding="utf-8")
    (DOCS_9A2 / "prediction_seal.json").write_text(json.dumps(seal, indent=2) + "\n", encoding="utf-8")

    prof = {
        "cold_start_sec": adapter.cold_start_sec,
        "total_replay_sec": round(time.perf_counter() - t0, 2),
        "warmed_single_image_p50_ms": round(float(np.percentile(all_latencies, 50)), 2),
        "warmed_single_image_p95_ms": round(float(np.percentile(all_latencies, 95)), 2),
        "product_switch_mean_ms": round(float(np.mean(switch_latencies)), 2),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated(adapter.device) / (1024 ** 2) if adapter.device.type == "cuda" else 0.0, 2),
        "peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2), 3),
        "free_disk_gib": round(shutil.disk_usage(root).free / (1024 ** 3), 2),
    }
    (DOCS_9A2 / "resource_log.json").write_text(json.dumps(prof, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"total_predicted": seal["total_predicted"], "profile": prof}, indent=2))


def cmd_evaluate_parity(root: Path) -> None:
    seal = json.loads((DOCS_9A2 / "prediction_seal.json").read_text(encoding="utf-8"))
    omap = json.loads((DOCS_9A2 / "opaque_id_map.json").read_text(encoding="utf-8"))
    p1 = json.loads((root / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    by_sid = {str(s["sample_id"]): s for s in p1["samples"]}

    t8 = json.loads((root / "docs/phase8t/calibration_thresholds.json").read_text(encoding="utf-8"))["thresholds"]["S0_58"]
    v8 = json.loads((root / "docs/phase8v/calibration_thresholds.json").read_text(encoding="utf-8"))["thresholds"]
    v8_omap = json.loads((root / "docs/phase8v/opaque_id_map.json").read_text(encoding="utf-8"))

    prod_rows = []
    discrepancies = []

    for cat in ELIGIBLE_14:
        out_p = RUNS_9A2 / "predictions" / f"{cat}_replay.npz"
        assert hashlib.sha256(out_p.read_bytes()).hexdigest() == seal["categories"][cat]["sha256"]
        with np.load(out_p, allow_pickle=False) as z:
            oids = [str(x) for x in z["opaque_id"]]
            sc = z["scores"].astype(np.float64)
            preds = z["preds"].astype(np.int32)
            maps_448 = z["maps_448"]

        oid_to_sid = {r["opaque_id"]: r["sample_id"] for r in omap[cat]}
        sids = [oid_to_sid[o] for o in oids]
        ys = np.array([0 if by_sid[sid]["status"] == "normal" else 1 for sid in sids], dtype=np.int32)
        tau = float(t8[cat]["tau"] if cat in DEV_5 else v8[cat]["tau"])

        if cat in DEV_5:
            z8j = np.load(root / "runs/phase8j/cache" / cat / "rebuilt_scores.npz", allow_pickle=False)
            z8m = np.load(root / "runs/phase8m/maps" / cat / "g3_j3_maps.npz", allow_pickle=False)
            j_idx = {str(s): k for k, s in enumerate(z8j["test_sids"])}
            m_idx = {str(s): k for k, s in enumerate(z8m["test_sids"])}
            ref_sc = np.array([float(z8j["test_sc"][j_idx[s]]) for s in sids], dtype=np.float64)
            ref_maps = np.stack([z8m["test_scores_448"][m_idx[s]] for s in sids])
            ref_preds = (ref_sc > tau).astype(np.int32)
            z8j.close(); z8m.close()
        else:
            z8v = np.load(root / "runs/phase8v/predictions" / f"{cat}_test_preds.npz", allow_pickle=False)
            v_sid_to_idx = {r["sample_id"]: k for k, r in enumerate(v8_omap[cat])}
            idxs = [v_sid_to_idx[s] for s in sids]
            ref_sc = z8v["scores"][idxs].astype(np.float64)
            ref_preds = z8v["preds"][idxs].astype(np.int32)
            ref_maps = z8v["maps_448"][idxs]
            z8v.close()

        sc_diffs = np.abs(sc - ref_sc)
        map_diffs = np.max(np.abs(maps_448 - ref_maps), axis=(1, 2))
        mism = int((preds != ref_preds).sum())
        if mism > 0:
            for k in np.flatnonzero(preds != ref_preds):
                discrepancies.append({"category": cat, "sample_id": sids[k], "replay_sc": float(sc[k]), "ref_sc": float(ref_sc[k]), "tau": tau})

        tp = int(((ys == 1) & (preds == 1)).sum()); fn = int(((ys == 1) & (preds == 0)).sum())
        fp = int(((ys == 0) & (preds == 1)).sum()); tn = int(((ys == 0) & (preds == 0)).sum())
        prod_rows.append({
            "subset": "dev_5" if cat in DEV_5 else "additional_9",
            "category": cat, "n_test": len(sids),
            "tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "exact_sc_matches": int((sc_diffs == 0.0).sum()),
            "tol_only_sc_matches": int(((sc_diffs > 0.0) & (sc_diffs <= 1e-5)).sum()),
            "max_abs_sc_diff": float(sc_diffs.max()),
            "decision_mismatches": mism,
            "max_abs_map_diff": float(map_diffs.max()),
            "map_within_1e4": int((map_diffs <= 1e-4).sum()),
        })

    def _sum_sub(rows: list[dict[str, Any]]) -> dict[str, int]:
        return {k: sum(r[k] for r in rows) for k in ("tp", "fn", "fp", "tn", "decision_mismatches")}

    c_dev5 = _sum_sub([r for r in prod_rows if r["subset"] == "dev_5"])
    c_add9 = _sum_sub([r for r in prod_rows if r["subset"] == "additional_9"])
    c_all14 = _sum_sub(prod_rows)

    all_ok = (
        (c_dev5["tp"], c_dev5["fn"], c_dev5["fp"], c_dev5["tn"]) == (394, 43, 7, 155)
        and (c_add9["tp"], c_add9["fn"], c_add9["fp"], c_add9["tn"]) == (779, 12, 9, 284)
        and (c_all14["tp"], c_all14["fn"], c_all14["fp"], c_all14["tn"]) == (1173, 55, 16, 439)
        and c_all14["decision_mismatches"] == 0
        and all(r["max_abs_sc_diff"] <= 1e-5 and r["max_abs_map_diff"] <= 1e-4 for r in prod_rows)
    )
    status = "PASS" if all_ok else "FAIL"

    with open(DOCS_9A2 / "parity_14_products.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(prod_rows[0].keys())); w.writeheader(); w.writerows(prod_rows)

    summary = {
        "status": status,
        "dev_5": c_dev5,
        "additional_9": c_add9,
        "eligible_14": c_all14,
        "pooled_recall_14": round(c_all14["tp"] / (c_all14["tp"] + c_all14["fn"]), 6),
        "pooled_fpr_14": round(c_all14["fp"] / (c_all14["fp"] + c_all14["tn"]), 6),
        "discrepancies": discrepancies,
    }
    (DOCS_9A2 / "parity_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 9A.2 1,683-source S0_58 replay")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--prepare-and-reconcile", action="store_true")
    parser.add_argument("--replay-test", action="store_true")
    parser.add_argument("--evaluate-parity", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.prepare_and_reconcile:
        print(json.dumps(cmd_prepare_and_reconcile(root), indent=2))
    elif args.replay_test:
        cmd_replay_test(root)
    elif args.evaluate_parity:
        cmd_evaluate_parity(root)
    else:
        raise SystemExit("Specify --prepare-and-reconcile, --replay-test, or --evaluate-parity")


if __name__ == "__main__":
    main()

