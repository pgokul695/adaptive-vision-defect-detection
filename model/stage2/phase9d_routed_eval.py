"""Phase 9D — Offline paired evaluation of automatic product routing vs known-product S0_58."""

from __future__ import annotations

import csv
import hashlib
import json
import resource
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch

from model.category_classifier.classifier import CategoryClassifier
from model.stage5.s0_58_adapter import ELIGIBLE_14, ROOT, S058Adapter

AD1_DIR = ROOT / "mvtec_anomaly_detection"
DOCS_9D = ROOT / "docs/phase9d"
RUNS_9D = ROOT / "runs/phase9d"

EXPECTED_ROUTER_SHA256 = "a33d87203454ad7da782aaef590c19cca9d415d7fd90e4c998748f093c87a6b7"
MAX_MISROUTED_CAP = 10


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def route_with_s058(
    predicted_product: Optional[str],
    image_bytes: bytes,
    adapter: Optional[S058Adapter],
) -> Dict[str, Any]:
    """Execute S0_58 strictly for a supported predicted product, else abstain with zero fallback."""
    if not isinstance(predicted_product, str) or not predicted_product.strip():
        return {
            "status": "abstained",
            "reason": "missing_or_invalid_route",
            "predicted_product": predicted_product,
            "decision": None,
            "score": None,
            "threshold": None,
        }
    if predicted_product == "toothbrush":
        return {
            "status": "abstained",
            "reason": "toothbrush_excluded",
            "predicted_product": predicted_product,
            "decision": None,
            "score": None,
            "threshold": None,
        }
    if predicted_product not in ELIGIBLE_14:
        return {
            "status": "abstained",
            "reason": "unsupported_product",
            "predicted_product": predicted_product,
            "decision": None,
            "score": None,
            "threshold": None,
        }
    if adapter is None:
        return {
            "status": "abstained",
            "reason": "unavailable_bank_or_adapter",
            "predicted_product": predicted_product,
            "decision": None,
            "score": None,
            "threshold": None,
        }
    try:
        res = adapter.predict(predicted_product, image_bytes)
    except (FileNotFoundError, KeyError, RuntimeError, ValueError) as exc:
        return {
            "status": "abstained",
            "reason": f"unavailable_bank_or_adapter: {exc}",
            "predicted_product": predicted_product,
            "decision": None,
            "score": None,
            "threshold": None,
        }
    return {
        "status": "predicted",
        "reason": "ok",
        "predicted_product": predicted_product,
        "decision": res["decision"],
        "score": float(res["score"]),
        "threshold": float(res["threshold"]),
        "detector_id": res["detector_id"],
    }


def lock_phase9d_protocol(root: Path = ROOT) -> Dict[str, Any]:
    """Verify Phase 9A.2 seals, router artifact, and freeze Phase 9D protocol lock."""
    DOCS_9D.mkdir(parents=True, exist_ok=True)
    proto_path = DOCS_9D / "phase9d_protocol.yaml"
    router_path = root / "runs/phase2/artifacts/closed_set_router.joblib"
    router_sha = _sha256_file(router_path)
    if router_sha != EXPECTED_ROUTER_SHA256:
        raise ValueError(f"Router SHA-256 mismatch: {router_sha} != {EXPECTED_ROUTER_SHA256}")

    seal_9a2 = json.loads((root / "docs/phase9a2/prediction_seal.json").read_text(encoding="utf-8"))
    for cat, info in seal_9a2["categories"].items():
        rp = root / "runs/phase9a2/predictions" / f"{cat}_replay.npz"
        if _sha256_file(rp) != info["sha256"]:
            raise ValueError(f"Phase 9A.2 replay seal mismatch for {cat}")

    lock = {
        "phase": "9D",
        "protocol_path": "docs/phase9d/phase9d_protocol.yaml",
        "protocol_sha256": _sha256_file(proto_path),
        "code_sha256": _sha256_file(Path(__file__)),
        "router_sha256": router_sha,
        "phase9a2_prediction_seal_sha256": _sha256_file(root / "docs/phase9a2/prediction_seal.json"),
        "phase8t_thresholds_sha256": _sha256_file(root / "docs/phase8t/calibration_thresholds.json"),
        "phase8v_thresholds_sha256": _sha256_file(root / "docs/phase8v/calibration_thresholds.json"),
    }
    (DOCS_9D / "phase9d_protocol_lock.json").write_text(json.dumps(lock, indent=2), encoding="utf-8")
    return lock


def run_phase9d_evaluation(root: Path = ROOT) -> Dict[str, Any]:
    """Run frozen Stage 1 router on opaque IDs, seal routes, construct paired predictions, and score A/B/C."""
    DOCS_9D.mkdir(parents=True, exist_ok=True)
    RUNS_9D.mkdir(parents=True, exist_ok=True)
    lock = lock_phase9d_protocol(root=root)

    p1 = json.loads((root / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    by_sid = {str(s["sample_id"]): s for s in p1["samples"]}
    opaque_map = json.loads((root / "docs/phase9a2/opaque_id_map.json").read_text(encoding="utf-8"))

    # Build deterministic opaque list of the 1,683 eligible test_final sources (no labels/masks passed to router)
    opaque_items: List[Tuple[str, str, Path]] = []
    known_records: Dict[str, Dict[str, Any]] = {}
    for cat in ELIGIBLE_14:
        replay_path = root / "runs/phase9a2/predictions" / f"{cat}_replay.npz"
        with np.load(replay_path, allow_pickle=False) as z:
            r_oids = [str(x) for x in z["opaque_id"]]
            r_scores = z["scores"].astype(np.float64)
            r_margins = z["margins"].astype(np.float64)
            r_preds = z["preds"].astype(np.int32)
        oid_to_sid = {str(e["opaque_id"]): str(e["sample_id"]) for e in opaque_map[cat]}
        for i, oid in enumerate(r_oids):
            sid = oid_to_sid[oid]
            s = by_sid[sid]
            img_path = root / "mvtec_anomaly_detection" / str(s["image_path"])
            opaque_items.append((oid, cat, img_path))
            known_records[oid] = {
                "opaque_id": oid,
                "sample_id": sid,
                "true_category": cat,
                "status": str(s["status"]),
                "defect_type": str(s.get("defect_type", "")),
                "is_tiny": bool(s.get("condition", {}).get("is_tiny", False)) if isinstance(s.get("condition"), dict) else False,
                "known_score": float(r_scores[i]),
                "known_margin": float(r_margins[i]),
                "known_pred": int(r_preds[i]),
            }

    assert len(opaque_items) == 1683, f"Expected 1683 sources, got {len(opaque_items)}"

    # Load tiny mask metadata from Phase 8V/8T/9A.2 if not in p1 condition
    # Check Phase 8W or manifests for tiny status
    tiny_sids = _load_tiny_sample_ids(root)
    for oid, rec in known_records.items():
        if rec["sample_id"] in tiny_sids:
            rec["is_tiny"] = True

    # Step 1: Run frozen Stage 1 router alone on opaque IDs (labels/masks withheld)
    router_path = root / "runs/phase2/artifacts/closed_set_router.joblib"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s1_router = CategoryClassifier.load(router_path, device=device, load_backbone=True)

    t_r0 = time.perf_counter()
    router_outputs: Dict[str, Dict[str, Any]] = {}
    for oid, _cat_unused, img_path in opaque_items:
        with Image.open(img_path) as im:
            pil_rgb = im.convert("RGB")
        pred = s1_router.predict(pil_rgb)
        router_outputs[oid] = {
            "opaque_id": oid,
            "predicted_product": pred.best_candidate_category,
            "calibrated_confidence": float(pred.calibrated_confidence) if pred.calibrated_confidence is not None else None,
            "classification_score": float(pred.classification_score),
            "status": pred.status,
        }
    router_elapsed_s = round(time.perf_counter() - t_r0, 3)

    # Free Stage 1 router GPU memory before S058Adapter if needed
    del s1_router
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Seal router outputs before joining known-product manifest
    router_seal_path = RUNS_9D / "router_outputs_sealed.json"
    router_seal_path.write_text(json.dumps(router_outputs, indent=2), encoding="utf-8")
    router_seal_sha = _sha256_file(router_seal_path)

    # Verify against Phase 5B.1 live_vs_archive_parity.csv
    p5b_routes: Dict[str, str] = {}
    with (root / "runs/phase5b/live_vs_archive_parity.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            p5b_routes[row["sample_id"]] = row["live_pred_product"]
    p5b_matches = sum(
        1
        for oid, rec in known_records.items()
        if p5b_routes.get(rec["sample_id"]) == router_outputs[oid]["predicted_product"]
    )

    # Identify misrouted sources before detector inference and enforce cap <= 10
    misrouted = [
        oid
        for oid, rec in known_records.items()
        if router_outputs[oid]["predicted_product"] != rec["true_category"]
    ]
    if len(misrouted) > MAX_MISROUTED_CAP:
        raise RuntimeError(f"Misrouted count {len(misrouted)} exceeds cap {MAX_MISROUTED_CAP}; stopping before inference.")

    # Step 2: Construct paired predictions (reuse matched, run S058Adapter once for wrong supported, abstain unsupported)
    need_adapter = any(router_outputs[oid]["predicted_product"] in ELIGIBLE_14 for oid in misrouted)
    adapter = S058Adapter(root=root, max_resident_products=4) if need_adapter else None

    routed_records: Dict[str, Dict[str, Any]] = {}
    new_infer_latencies_ms: List[float] = []
    reused_count = 0
    new_infer_count = 0
    abstained_count = 0

    img_path_by_oid = {oid: img_path for oid, _, img_path in opaque_items}
    for oid, rec in known_records.items():
        r_out = router_outputs[oid]
        pred_prod = r_out["predicted_product"]
        if pred_prod == rec["true_category"]:
            reused_count += 1
            routed_records[oid] = {
                "opaque_id": oid,
                "predicted_product": pred_prod,
                "evidence_source": "reused_phase9a2",
                "routed_status": "predicted",
                "routed_score": rec["known_score"],
                "routed_margin": rec["known_margin"],
                "routed_pred": rec["known_pred"],
            }
        else:
            t0 = time.perf_counter()
            raw_bytes = img_path_by_oid[oid].read_bytes()
            out = route_with_s058(pred_prod, raw_bytes, adapter)
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if out["status"] == "predicted":
                new_infer_count += 1
                new_infer_latencies_ms.append(dt_ms)
                routed_records[oid] = {
                    "opaque_id": oid,
                    "predicted_product": pred_prod,
                    "evidence_source": "new_s058_inference",
                    "routed_status": "predicted",
                    "routed_score": out["score"],
                    "routed_margin": out["score"] - out["threshold"],
                    "routed_pred": 1 if out["decision"] == "anomaly" else 0,
                    "inference_ms": dt_ms,
                }
            else:
                abstained_count += 1
                routed_records[oid] = {
                    "opaque_id": oid,
                    "predicted_product": pred_prod,
                    "evidence_source": "abstained",
                    "routed_status": "abstained",
                    "abstain_reason": out["reason"],
                    "routed_score": None,
                    "routed_margin": None,
                    "routed_pred": None,
                }

    # Seal routed predictions before joining defect labels for outcome scoring
    routed_seal_path = RUNS_9D / "routed_predictions_sealed.json"
    routed_seal_path.write_text(json.dumps(routed_records, indent=2), encoding="utf-8")
    routed_seal_sha = _sha256_file(routed_seal_path)

    # Step 3: Compute Outcomes A, B, C
    summary = _compute_abc_outcomes(known_records, router_outputs, routed_records)
    summary["locks"] = lock
    summary["seals"] = {
        "router_outputs_sha256": router_seal_sha,
        "routed_predictions_sha256": routed_seal_sha,
        "phase5b1_route_matches": p5b_matches,
        "phase5b1_total": len(known_records),
    }
    summary["workload"] = {
        "total_sources": len(known_records),
        "reused_phase9a2": reused_count,
        "new_s058_inference": new_infer_count,
        "abstained": abstained_count,
        "router_elapsed_s": router_elapsed_s,
        "new_infer_latencies_ms": new_infer_latencies_ms,
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 2) if torch.cuda.is_available() else 0.0,
        "peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 ** 2), 3),
    }

    (DOCS_9D / "phase9d_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _load_tiny_sample_ids(root: Path) -> set[str]:
    """Load tiny-defect sample IDs from existing Phase 8V/8T/8M archives."""
    tiny: set[str] = set()
    for p in [
        root / "docs/phase8w/per_image_eligible14.csv",
        root / "docs/phase8v/per_image_remaining9.csv",
        root / "docs/phase8t/per_image_dev5.csv",
    ]:
        if p.exists():
            with p.open("r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    if str(row.get("is_tiny", "")).lower() in ("1", "true", "yes"):
                        tiny.add(str(row["sample_id"]))
    return tiny


def _compute_abc_outcomes(
    known_records: Dict[str, Dict[str, Any]],
    router_outputs: Dict[str, Dict[str, Any]],
    routed_records: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    # Known-product baseline counts
    k_tp = k_fn = k_fp = k_tn = 0
    r_tp = r_fn = r_fp = r_tn = r_abs_def = r_abs_norm = 0
    joint_def_correct = 0
    n_defective = 0
    n_normal = 0

    by_prod: Dict[str, Dict[str, int]] = defaultdict(lambda: Counter())
    confusion: Dict[str, Dict[str, int]] = defaultdict(lambda: Counter())
    transitions: List[Dict[str, Any]] = []

    for oid, rec in known_records.items():
        cat = rec["true_category"]
        pred_prod = router_outputs[oid]["predicted_product"]
        is_def = rec["status"] == "anomalous"
        k_pred = rec["known_pred"]
        r_rec = routed_records[oid]
        r_pred = r_rec["routed_pred"]

        confusion[cat][pred_prod] += 1
        by_prod[cat]["total"] += 1
        if pred_prod == cat:
            by_prod[cat]["route_correct"] += 1
        if is_def:
            n_defective += 1
            by_prod[cat]["defective"] += 1
            if k_pred == 1:
                k_tp += 1
                by_prod[cat]["k_tp"] += 1
            else:
                k_fn += 1
                by_prod[cat]["k_fn"] += 1
            if r_pred is None:
                r_abs_def += 1
            elif r_pred == 1:
                r_tp += 1
                by_prod[cat]["r_tp"] += 1
                if pred_prod == cat:
                    joint_def_correct += 1
            else:
                r_fn += 1
                by_prod[cat]["r_fn"] += 1
        else:
            n_normal += 1
            by_prod[cat]["normal"] += 1
            if k_pred == 1:
                k_fp += 1
                by_prod[cat]["k_fp"] += 1
            else:
                k_tn += 1
                by_prod[cat]["k_tn"] += 1
            if r_pred is None:
                r_abs_norm += 1
            elif r_pred == 1:
                r_fp += 1
                by_prod[cat]["r_fp"] += 1
            else:
                r_tn += 1
                by_prod[cat]["r_tn"] += 1

        if pred_prod != cat or r_pred != k_pred:
            transitions.append({
                "opaque_id": oid,
                "sample_id": rec["sample_id"],
                "true_category": cat,
                "status": rec["status"],
                "defect_type": rec["defect_type"],
                "predicted_product": pred_prod,
                "known_score": rec["known_score"],
                "known_pred": k_pred,
                "routed_score": r_rec["routed_score"],
                "routed_pred": r_pred,
                "evidence_source": r_rec["evidence_source"],
            })

    total_route_correct = sum(v["route_correct"] for v in by_prod.values())
    n_total = len(known_records)
    covered_def = r_tp + r_fn
    covered_norm = r_tn + r_fp

    return {
        "A_routing": {
            "total_sources": n_total,
            "correct_routes": total_route_correct,
            "accuracy": total_route_correct / n_total,
            "misrouted_count": n_total - total_route_correct,
            "confusion_non_diagonal": {
                k: {pk: pv for pk, pv in v.items() if pk != k}
                for k, v in confusion.items()
                if any(pk != k for pk in v)
            },
        },
        "B_alarm": {
            "known_product": {
                "TP": k_tp, "FN": k_fn, "FP": k_fp, "TN": k_tn,
                "pooled_recall": k_tp / n_defective,
                "pooled_fpr": k_fp / n_normal,
            },
            "routed_conditional_covered": {
                "TP": r_tp, "FN": r_fn, "FP": r_fp, "TN": r_tn,
                "abstained_defective": r_abs_def,
                "abstained_normal": r_abs_norm,
                "coverage": (covered_def + covered_norm) / n_total,
                "conditional_recall": r_tp / covered_def if covered_def else 0.0,
                "conditional_fpr": r_fp / covered_norm if covered_norm else 0.0,
                "all_source_recall_lower_bound": r_tp / n_defective,
                "all_source_recall_upper_bound": (r_tp + r_abs_def) / n_defective,
                "all_source_fpr_lower_bound": r_fp / n_normal,
                "all_source_fpr_upper_bound": (r_fp + r_abs_norm) / n_normal,
            },
        },
        "C_joint": {
            "defective_total": n_defective,
            "joint_correct_product_and_detection": joint_def_correct,
            "joint_rate": joint_def_correct / n_defective,
        },
        "transitions": transitions,
        "per_product": {k: dict(v) for k, v in by_prod.items()},
    }


if __name__ == "__main__":
    out = run_phase9d_evaluation()
    print(json.dumps({
        "A_routing": out["A_routing"],
        "B_alarm": out["B_alarm"],
        "C_joint": out["C_joint"],
        "transitions": out["transitions"],
        "workload": out["workload"],
    }, indent=2))

