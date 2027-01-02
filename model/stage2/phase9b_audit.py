"""Phase 9B — Evidence-Backed Explanation Audit Across 1,683 Sealed S0_58 Cases.

Streams sealed Phase 9A.2 predictions one category at a time, generates
explanations from inference fields ONLY, seals outputs before joining
retrospective ground truth, and builds a reproducible TP/FP/FN/TN gallery.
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from model.explainability.s0_58_explainer import build_s0_58_explanation, validate_s0_58_explanation
from model.stage5.s0_58_adapter import DEV_5, ELIGIBLE_14, ROOT, S058Adapter

AD1_DIR = ROOT / "mvtec_anomaly_detection"
MANIFEST_P1 = ROOT / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json"
DOCS_9A2 = ROOT / "docs/phase9a2"
RUNS_9A2 = ROOT / "runs/phase9a2"
DOCS_9B = ROOT / "docs/phase9b"
RUNS_9B = ROOT / "runs/phase9b"


def _save_gallery_panel(out_path: Path, cat: str, group: str, img_path: Path, map_448: np.ndarray, pkg: dict[str, Any]) -> None:
    ev = pkg["evidence"]
    with Image.open(img_path) as im:
        rgb = np.asarray(im.convert("RGB").resize((448, 448), Image.BILINEAR))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    axes[0].imshow(rgb); axes[0].set_title(f"Input ({cat})"); axes[0].axis("off")
    axes[1].imshow(map_448, cmap="magma"); axes[1].set_title("S0_58 448x448 Map"); axes[1].axis("off")
    axes[2].imshow(rgb)
    py, px = ev["peak_and_display_region"]["peak_448_yx"]
    axes[2].plot(px, py, "c+", markersize=12, markeredgewidth=2)
    axes[2].set_title(f"Peak & Dec: {ev['decision']} (Retro: {group})")
    axes[2].axis("off")
    fig.suptitle(pkg["inspector_text"][:130] + "...", fontsize=8.5)
    plt.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def run_phase9b_audit(root: Path) -> dict[str, Any]:
    DOCS_9B.mkdir(parents=True, exist_ok=True)
    fig_dir = DOCS_9B / "figures"; fig_dir.mkdir(parents=True, exist_ok=True)
    exp_dir = RUNS_9B / "explanations"; exp_dir.mkdir(parents=True, exist_ok=True)

    free_gib = shutil.disk_usage(root).free / (1024 ** 3)
    if free_gib < 15.0:
        raise RuntimeError(f"Insufficient free disk: {free_gib:.2f} GiB < 15.0 GiB")

    adapter = S058Adapter(root=root, verify_weights=False, load_backbones=False)
    seal_9a2 = json.loads((DOCS_9A2 / "prediction_seal.json").read_text(encoding="utf-8"))
    omap_9a2 = json.loads((DOCS_9A2 / "opaque_id_map.json").read_text(encoding="utf-8"))
    p1 = json.loads(MANIFEST_P1.read_text(encoding="utf-8"))
    by_sid = {str(s["sample_id"]): s for s in p1["samples"]}

    # Step A: Generate and validate explanations from inference fields ONLY, then seal
    latencies_ms: list[float] = []
    exp_seal: dict[str, Any] = {"categories": {}, "total_cases": 0, "total_validation_failures": 0}
    total_output_bytes = 0

    for cat in ELIGIBLE_14:
        rep_p = RUNS_9A2 / "predictions" / f"{cat}_replay.npz"
        assert hashlib.sha256(rep_p.read_bytes()).hexdigest() == seal_9a2["categories"][cat]["sha256"]
        tau = adapter.thresholds[cat]
        bank_sha = hashlib.sha256(adapter.bank_path_for(cat).read_bytes()).hexdigest()
        oid_to_sid = {r["opaque_id"]: r["sample_id"] for r in omap_9a2[cat]}

        with np.load(rep_p, allow_pickle=False) as z:
            oids = [str(x) for x in z["opaque_id"]]
            scores = z["scores"].astype(np.float64)
            preds = z["preds"].astype(np.int32)
            maps_448 = z["maps_448"]

        cat_pkgs = []
        cat_failures = 0
        for i, oid in enumerate(oids):
            s = by_sid[oid_to_sid[oid]]
            orig_hw = (int(s["height"]), int(s["width"]))
            t0 = time.perf_counter()
            pkg = build_s0_58_explanation(
                product=cat,
                raw_score=float(scores[i]),
                threshold=tau,
                map_448=maps_448[i],
                orig_hw=orig_hw,
                artifact_sha256=bank_sha,
            )
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            errs = validate_s0_58_explanation(pkg)
            if errs:
                cat_failures += 1
            assert (1 if pkg["evidence"]["decision"] == "anomaly" else 0) == int(preds[i])
            cat_pkgs.append({"opaque_id": oid, "validation_errors": errs, **pkg})

        out_jsonl = exp_dir / f"{cat}_explanations.jsonl"
        with out_jsonl.open("w", encoding="utf-8") as f:
            for item in cat_pkgs:
                f.write(json.dumps(item) + "\n")
        total_output_bytes += out_jsonl.stat().st_size
        exp_seal["categories"][cat] = {
            "n_cases": len(cat_pkgs),
            "validation_failures": cat_failures,
            "sha256": hashlib.sha256(out_jsonl.read_bytes()).hexdigest(),
        }
        exp_seal["total_cases"] += len(cat_pkgs)
        exp_seal["total_validation_failures"] += cat_failures
        gc.collect()

    assert exp_seal["total_cases"] == 1683
    (DOCS_9B / "explanations_seal.json").write_text(json.dumps(exp_seal, indent=2) + "\n", encoding="utf-8")

    # Step B: Join retrospective ground truth for audit tables & gallery
    prod_rows = []
    group_counts = {g: {"n": 0, "valid": 0, "ties": 0, "concentrated": 0} for g in ("TP", "FP", "FN", "TN")}
    gallery_saved = {"TP": False, "FP": False, "FN": False, "TN": False}

    for cat in ELIGIBLE_14:
        oid_to_sid = {r["opaque_id"]: r["sample_id"] for r in omap_9a2[cat]}
        out_jsonl = exp_dir / f"{cat}_explanations.jsonl"
        assert hashlib.sha256(out_jsonl.read_bytes()).hexdigest() == exp_seal["categories"][cat]["sha256"]
        pkgs = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines()]

        rep_p = RUNS_9A2 / "predictions" / f"{cat}_replay.npz"
        z = np.load(rep_p, allow_pickle=False)
        maps_448 = z["maps_448"]

        cat_g = {g: 0 for g in ("TP", "FP", "FN", "TN")}
        cat_ties = 0
        cat_conc = 0
        for i, pkg in enumerate(pkgs):
            sid = oid_to_sid[pkg["opaque_id"]]
            s = by_sid[sid]
            y = 0 if s["status"] == "normal" else 1
            p = 1 if pkg["evidence"]["decision"] == "anomaly" else 0
            grp = "TP" if (y == 1 and p == 1) else ("FP" if (y == 0 and p == 1) else ("FN" if (y == 1 and p == 0) else "TN"))
            cat_g[grp] += 1
            group_counts[grp]["n"] += 1
            if not pkg["validation_errors"]:
                group_counts[grp]["valid"] += 1
            if pkg["evidence"]["topk_support"]["tie_ambiguity_disclosed"]:
                cat_ties += 1
                group_counts[grp]["ties"] += 1
            if pkg["evidence"]["topk_support"]["concentration_label"] == "concentrated":
                cat_conc += 1
                group_counts[grp]["concentrated"] += 1
            if not gallery_saved[grp]:
                _save_gallery_panel(fig_dir / f"gallery_{grp}.png", cat, grp, AD1_DIR / str(s["image_path"]), maps_448[i], pkg)
                gallery_saved[grp] = True
        z.close()

        prod_rows.append({
            "subset": "dev_5" if cat in DEV_5 else "additional_9",
            "category": cat,
            "n_cases": len(pkgs),
            "valid_count": len(pkgs) - exp_seal["categories"][cat]["validation_failures"],
            "tp": cat_g["TP"], "fp": cat_g["FP"], "fn": cat_g["FN"], "tn": cat_g["TN"],
            "tie_ambiguity_cases": cat_ties,
            "concentrated_cases": cat_conc,
        })

    with open(DOCS_9B / "audit_by_product.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(prod_rows[0].keys())); w.writeheader(); w.writerows(prod_rows)
    (DOCS_9B / "audit_by_confusion_group.json").write_text(json.dumps(group_counts, indent=2) + "\n", encoding="utf-8")

    res_log = {
        "total_cases": exp_seal["total_cases"],
        "total_validation_failures": exp_seal["total_validation_failures"],
        "explanation_cpu_p50_ms": round(float(np.percentile(latencies_ms, 50)), 3),
        "explanation_cpu_p95_ms": round(float(np.percentile(latencies_ms, 95)), 3),
        "total_output_mb": round(total_output_bytes / (1024 ** 2), 3),
        "peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2), 3),
        "free_disk_gib": round(shutil.disk_usage(root).free / (1024 ** 3), 2),
        "human_evaluation_status": "NOT CONDUCTED",
    }
    (DOCS_9B / "resource_log.json").write_text(json.dumps(res_log, indent=2) + "\n", encoding="utf-8")
    return {"res_log": res_log, "group_counts": group_counts}


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 9B S0_58 explanation audit")
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    print(json.dumps(run_phase9b_audit(args.root.resolve()), indent=2))


if __name__ == "__main__":
    main()

