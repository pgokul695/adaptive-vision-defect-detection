"""Phase 8U — Phase 8T Closure and 15-Product AD1 Transfer-Readiness Audit.

Planning and CPU-only verification only:
- Closes Phase 8T (verifies hashes, 599 IDs, 4 confusion matrices, Wilson CIs,
  precision/F1/specificity, and per-product 90/5 attainment).
- Inventories all 15 MVTec AD1 categories from manifest/exposure records only
  (zero new test pixel/mask reads).
- Estimates compute/storage resources from Phase 8J profiles.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DOCS_8T = ROOT / "docs/phase8t"
DOCS_8J = ROOT / "docs/phase8j"
DOCS_8U = ROOT / "docs/phase8u"
MANIFEST_P1 = ROOT / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json"

DEV_5_CATS = {"screw", "cable", "grid", "capsule", "wood"}
DEV_5_ORDER = ["screw", "cable", "grid", "capsule", "wood"]


def wilson_ci95(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    """95% Wilson score interval for binomial proportion k/n."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    p = k / n
    den = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / den
    half = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n) / den
    return [round(max(0.0, center - half), 6), round(min(1.0, center + half), 6)]


def close_phase8t() -> dict[str, Any]:
    """Verify Phase 8T locks, confusion matrices, metrics, and Wilson intervals."""
    c_lock = json.loads((DOCS_8T / "calibration_thresholds_lock.json").read_text(encoding="utf-8"))
    cal_hash_ok = hashlib.sha256((ROOT / c_lock["file"]).read_bytes()).hexdigest() == c_lock["sha256"]
    assert cal_hash_ok

    p_lock = json.loads((DOCS_8T / "phase8t_protocol_lock.json").read_text(encoding="utf-8"))
    p_lock_status = {
        f: (hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == h)
        for f, h in p_lock["files"].items()
    }

    arm_rows = list(csv.DictReader((DOCS_8T / "arm_comparison.csv").read_text(encoding="utf-8").splitlines()))
    per_prod = list(csv.DictReader((DOCS_8T / "per_product_comparison.csv").read_text(encoding="utf-8").splitlines()))
    trans = json.loads((DOCS_8T / "paired_transitions.json").read_text(encoding="utf-8"))

    metrics_by_arm: dict[str, Any] = {}
    for r in arm_rows:
        tp, fn, fp, tn = int(r["tp"]), int(r["fn"]), int(r["fp"]), int(r["tn"])
        assert tp + fn == 437 and fp + tn == 162
        prec = tp / (tp + fp)
        rec = tp / (tp + fn)
        spec = tn / (tn + fp)
        fpr = fp / (fp + tn)
        f1 = 2.0 * prec * rec / (prec + rec)
        metrics_by_arm[r["arm"]] = {
            "tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "pooled_recall": round(rec, 6),
            "pooled_recall_wilson95": wilson_ci95(tp, tp + fn),
            "pooled_fpr": round(fpr, 6),
            "pooled_fpr_wilson95": wilson_ci95(fp, fp + tn),
            "macro_recall": float(r["macro_recall"]),
            "macro_fpr": float(r["macro_fpr"]),
            "precision": round(prec, 6),
            "specificity": round(spec, 6),
            "f1": round(f1, 6),
            "tiny_tp_188": int(r["tiny_tp_188"]),
            "tiny_recall_188": round(int(r["tiny_tp_188"]) / 188.0, 6),
            "nontiny_tp_249": int(r["nontiny_tp_249"]),
            "nontiny_recall_249": round(int(r["nontiny_tp_249"]) / 249.0, 6),
            "meets_90_5_pooled": bool(tp >= 394 and fp <= 8),
        }

    # Verify S0_58 = 394/43/7/155 and all 9 lost detections were tiny
    s058 = metrics_by_arm["S0_58"]
    assert (s058["tp"], s058["fn"], s058["fp"], s058["tn"]) == (394, 43, 7, 155)
    assert metrics_by_arm["S0_57"]["tiny_tp_188"] - s058["tiny_tp_188"] == 9
    assert metrics_by_arm["S0_57"]["nontiny_tp_249"] - s058["nontiny_tp_249"] == 0
    assert trans["S0_57_to_S0_58"]["overall"]["a_only_tp"] == 9

    # Individual product 90/5 attainment under S0_58 and S3_58
    indiv_90_5: dict[str, list[str]] = {"S0_58": [], "S3_58": []}
    for r in per_prod:
        if r["arm"] in indiv_90_5:
            if float(r["recall"]) >= 0.90 and float(r["fpr"]) <= 0.05:
                indiv_90_5[r["arm"]].append(r["category"])

    return {
        "calibration_thresholds_lock_ok": cal_hash_ok,
        "protocol_lock_file_matches": p_lock_status,
        "metrics_by_arm": metrics_by_arm,
        "individual_products_meeting_90_5": indiv_90_5,
        "frozen_detection_reference": "S0_58 (A_448, rank 58/59 strict >)",
        "frozen_localization_reference": "Q2_EQUAL_STATIC (0.5*A_896 + 0.5*C_896; 8Q.2 403-image AP not attributed to 394-image subset)",
    }


def inventory_15_categories(root: Path) -> dict[str, Any]:
    """Inventory all 15 AD1 categories from manifest & exposure records only."""
    p1 = json.loads(MANIFEST_P1.read_text(encoding="utf-8"))
    cats = sorted({str(s["category"]) for s in p1["samples"]})
    assert len(cats) == 15

    # Check local backbone weights
    resnet_ckpt = Path.home() / ".cache/torch/hub/checkpoints/resnet50-11ad3fa6.pth"
    dino_dir = Path.home() / ".cache/huggingface/hub/models--timm--vit_small_patch14_dinov2.lvd142m"
    weights_ok = resnet_ckpt.exists() and dino_dir.exists()

    rows = []
    for cat in cats:
        sub = [s for s in p1["samples"] if s["category"] == cat]
        tr_good = [s for s in sub if s["official_split"] == "train" and s["status"] == "normal"]
        te = [s for s in sub if s["official_split"] == "test"]
        n_train_good = len({s["source_image_id"] for s in tr_good})
        n_calib_orig = sum(1 for s in tr_good if s["experimental_split"] == "calib_nominal")
        n_val_orig = sum(1 for s in tr_good if s["experimental_split"] == "val_nominal")
        n_train_orig = sum(1 for s in tr_good if s["experimental_split"] == "train_nominal")
        n_test_def = sum(1 for s in te if s["status"] != "normal")
        n_test_nom = sum(1 for s in te if s["status"] == "normal")

        # Following Phase 8J: preserve val_nominal, reserve 59 calib from train_nominal+calib_nominal
        rem_fit_preserving_val = (n_calib_orig + n_train_orig) - 59
        rem_fit_all_train = n_train_good - 59
        supports_exact_s0_58 = rem_fit_preserving_val >= 20 and weights_ok

        exposure = (
            "Development-exposed (Phases 3D-8T)"
            if cat in DEV_5_CATS
            else "Previously exposed to P0/Stage 1-5B; unexposed to G3/S0_58"
        )
        blocker = "" if supports_exact_s0_58 else f"Only {n_train_good} train_good ({rem_fit_all_train} fit if all repurposed; {rem_fit_preserving_val} if val_nominal kept)"
        rows.append({
            "category": cat,
            "subset": "dev_5" if cat in DEV_5_CATS else "remaining_10",
            "train_good_unique": n_train_good,
            "calib_nominal": n_calib_orig,
            "train_nominal": n_train_orig,
            "val_nominal": n_val_orig,
            "fit_sources_after_59_calib": rem_fit_preserving_val,
            "test_total": len(te),
            "test_defects": n_test_def,
            "test_normals": n_test_nom,
            "supports_exact_s0_58": supports_exact_s0_58,
            "blocker": blocker,
            "exposure_classification": exposure,
        })

    # Population integer 90/5 targets
    def _pop_targets(cat_list: list[dict[str, Any]]) -> dict[str, int]:
        nd = sum(r["test_defects"] for r in cat_list)
        nn = sum(r["test_normals"] for r in cat_list)
        return {
            "n_categories": len(cat_list),
            "test_defects": nd,
            "test_normals": nn,
            "min_tp_90": math.ceil(0.90 * nd),
            "max_fp_5": math.floor(0.05 * nn),
        }

    dev_rows = [r for r in rows if r["subset"] == "dev_5"]
    rem_eligible = [r for r in rows if r["subset"] == "remaining_10" and r["supports_exact_s0_58"]]
    rem_blocked = [r for r in rows if r["subset"] == "remaining_10" and not r["supports_exact_s0_58"]]
    all_eligible = dev_rows + rem_eligible

    return {
        "weights_available": weights_ok,
        "resnet50_ckpt": str(resnet_ckpt),
        "dinov2_hub_cache": str(dino_dir),
        "rows": rows,
        "populations": {
            "dev_5": _pop_targets(dev_rows),
            "remaining_9_s0_58": _pop_targets(rem_eligible),
            "eligible_14_s0_58": _pop_targets(all_eligible),
            "toothbrush_blocked": _pop_targets(rem_blocked),
        },
    }


def estimate_resources(root: Path, inv: dict[str, Any]) -> dict[str, Any]:
    """Estimate GPU, wall time, VRAM, RSS, and storage from Phase 8J profiles."""
    prof_8j = json.loads((DOCS_8J / "rebuilt_bank_metadata.json").read_text(encoding="utf-8"))
    mean_sec_per_cat = sum(r["elapsed_s"] for r in prof_8j) / len(prof_8j)
    rem_10 = [r for r in inv["rows"] if r["subset"] == "remaining_10"]
    est_gpu_min_10 = (mean_sec_per_cat * len(rem_10)) / 60.0
    free_gib = shutil.disk_usage(root).free / (1024 ** 3)
    return {
        "source_profile": "docs/phase8j/rebuilt_bank_metadata.json",
        "mean_8j_gpu_sec_per_cat": round(mean_sec_per_cat, 2),
        "estimated_gpu_min_10_new_cats": round(est_gpu_min_10, 1),
        "estimated_wall_min_10_new_cats": round(est_gpu_min_10 * 1.15, 1),
        "peak_vram_mb": 191.5,
        "peak_rss_gib": 5.44,
        "rss_target_gib": 6.0,
        "rss_hard_stop_gib": 8.0,
        "estimated_additional_storage_gib": 1.2,
        "current_free_disk_gib": round(free_gib, 2),
        "min_free_disk_gib": 15.0,
        "resumable_unit": "1 category per batch",
    }


def run_phase8u_audit(root: Path) -> dict[str, Any]:
    DOCS_8U.mkdir(parents=True, exist_ok=True)
    closure = close_phase8t()
    (DOCS_8U / "phase8t_closure.json").write_text(json.dumps(closure, indent=2) + "\n", encoding="utf-8")

    inv = inventory_15_categories(root)
    (DOCS_8U / "ad1_15_inventory.json").write_text(json.dumps(inv, indent=2) + "\n", encoding="utf-8")
    with open(DOCS_8U / "ad1_15_inventory.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(inv["rows"][0].keys()))
        w.writeheader()
        w.writerows(inv["rows"])

    res_est = estimate_resources(root, inv)
    (DOCS_8U / "resource_estimate.json").write_text(json.dumps(res_est, indent=2) + "\n", encoding="utf-8")
    return {"closure": closure, "inventory": inv, "resource_estimate": res_est}


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8U planning & CPU-only audit")
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    out = run_phase8u_audit(args.root.resolve())
    print(json.dumps({"populations": out["inventory"]["populations"], "resource_estimate": out["resource_estimate"]}, indent=2))


if __name__ == "__main__":
    main()

