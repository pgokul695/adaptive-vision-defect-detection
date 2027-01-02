"""Phase 9E — Offline paired evaluation of defect typing under P0 vs automatically routed S0_58."""

from __future__ import annotations

import csv
import hashlib
import json
import resource
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from model.stage5.s0_58_adapter import ELIGIBLE_14, ROOT

DOCS_9E = ROOT / "docs/phase9e"

OUTCOME_CATEGORIES = (
    "wrong_or_unsupported_route",
    "correct_route_missed_alarm",
    "correct_route_alarm_unavailable_type",
    "correct_route_alarm_wrong_type",
    "correct_route_alarm_correct_type",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def classify_defect_outcome(
    *,
    true_category: str,
    true_class: str,
    predicted_product: str | None,
    alarm: int | None,
    oof_pred_type: str | None,
) -> str:
    """Partition one defective source into one of five mutually exclusive outcomes."""
    if predicted_product != true_category or alarm is None:
        return "wrong_or_unsupported_route"
    if alarm != 1:
        return "correct_route_missed_alarm"
    if not oof_pred_type:
        return "correct_route_alarm_unavailable_type"
    if oof_pred_type == true_class:
        return "correct_route_alarm_correct_type"
    return "correct_route_alarm_wrong_type"


def lock_phase9e_protocol(root: Path = ROOT) -> Dict[str, Any]:
    DOCS_9E.mkdir(parents=True, exist_ok=True)
    lock = {
        "phase": "9E",
        "protocol_sha256": _sha256_file(DOCS_9E / "phase9e_protocol.yaml"),
        "code_sha256": _sha256_file(Path(__file__)),
        "oof_predictions_sha256": _sha256_file(root / "docs/phase4a/oof_predictions.csv"),
        "cv_manifest_sha256": _sha256_file(root / "docs/phase4a/phase4a_cv_manifest.json"),
        "phase5b_parity_sha256": _sha256_file(root / "runs/phase5b/live_vs_archive_parity.csv"),
        "phase9a2_seal_sha256": _sha256_file(root / "docs/phase9a2/prediction_seal.json"),
        "phase9d_routed_seal_sha256": _sha256_file(root / "runs/phase9d/routed_predictions_sealed.json"),
    }
    (DOCS_9E / "phase9e_protocol_lock.json").write_text(json.dumps(lock, indent=2), encoding="utf-8")
    return lock


def run_phase9e_evaluation(root: Path = ROOT) -> Dict[str, Any]:
    DOCS_9E.mkdir(parents=True, exist_ok=True)
    lock = lock_phase9e_protocol(root=root)

    # 1. Load archived OOF full-image predictions (1,228 defects)
    oof_by_sid: Dict[str, Dict[str, str]] = {}
    with (root / "docs/phase4a/oof_predictions.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            oof_by_sid[row["sample_id"]] = row
    assert len(oof_by_sid) == 1228

    # 2. Load Phase 5B P0 live routed decisions (1,683 eligible)
    p5b_by_sid: Dict[str, Dict[str, str]] = {}
    with (root / "runs/phase5b/live_vs_archive_parity.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["true_category"] in ELIGIBLE_14:
                p5b_by_sid[row["sample_id"]] = row
    assert len(p5b_by_sid) == 1683

    # 3. Load Phase 9A.2 known-product S0_58 decisions & Phase 9D routed S0_58 decisions
    opaque_map = json.loads((root / "docs/phase9a2/opaque_id_map.json").read_text(encoding="utf-8"))
    routed_9d = json.loads((root / "runs/phase9d/routed_predictions_sealed.json").read_text(encoding="utf-8"))
    router_9d = json.loads((root / "runs/phase9d/router_outputs_sealed.json").read_text(encoding="utf-8"))

    e2_by_sid: Dict[str, int] = {}
    e3_by_sid: Dict[str, Tuple[str | None, int | None]] = {}
    e3_normal_fps: List[Dict[str, str]] = []
    e3_tn = 0

    for cat in ELIGIBLE_14:
        oid_to_sid = {str(e["opaque_id"]): str(e["sample_id"]) for e in opaque_map[cat]}
        with np.load(root / "runs/phase9a2/predictions" / f"{cat}_replay.npz", allow_pickle=False) as z:
            r_oids = [str(x) for x in z["opaque_id"]]
            r_preds = z["preds"].astype(np.int32)
        for oid, k_pred in zip(r_oids, r_preds):
            sid = oid_to_sid[oid]
            e2_by_sid[sid] = int(k_pred)
            r_rec = routed_9d[oid]
            r_pred = r_rec["routed_pred"]
            e3_by_sid[sid] = (r_rec["predicted_product"], int(r_pred) if r_pred is not None else None)
            if p5b_by_sid[sid]["status"] != "anomalous":
                if r_pred == 1:
                    e3_normal_fps.append({
                        "sample_id": sid,
                        "true_category": cat,
                        "predicted_product": str(r_rec["predicted_product"]),
                        "routed_score": str(r_rec["routed_score"]),
                    })
                elif r_pred == 0:
                    e3_tn += 1

    assert len(e3_normal_fps) == 16 and e3_tn == 439

    # 4. Construct paired defect records (1,228)
    defect_rows: List[Dict[str, Any]] = []
    for sid, oof in oof_by_sid.items():
        cat = oof["category"]
        t_cls = oof["true_class"]
        oof_pred = oof["pred_full_image"]
        p5b = p5b_by_sid[sid]
        e1_prod = p5b["live_pred_product"]
        e1_det = int(p5b["live_det"])
        e2_det = e2_by_sid[sid]
        e3_prod, e3_det = e3_by_sid[sid]

        o_e0 = classify_defect_outcome(true_category=cat, true_class=t_cls, predicted_product=cat, alarm=1, oof_pred_type=oof_pred)
        o_e1 = classify_defect_outcome(true_category=cat, true_class=t_cls, predicted_product=e1_prod, alarm=e1_det, oof_pred_type=oof_pred)
        o_e2 = classify_defect_outcome(true_category=cat, true_class=t_cls, predicted_product=cat, alarm=e2_det, oof_pred_type=oof_pred)
        o_e3 = classify_defect_outcome(true_category=cat, true_class=t_cls, predicted_product=e3_prod, alarm=e3_det, oof_pred_type=oof_pred)

        defect_rows.append({
            "sample_id": sid,
            "category": cat,
            "true_class": t_cls,
            "oof_pred_type": oof_pred,
            "e1_pred_product": e1_prod,
            "e1_det": e1_det,
            "e2_det": e2_det,
            "e3_pred_product": e3_prod,
            "e3_det": e3_det,
            "outcome_E0": o_e0,
            "outcome_E1": o_e1,
            "outcome_E2": o_e2,
            "outcome_E3": o_e3,
        })

    # Write source-level outcome table
    with (DOCS_9E / "source_level_outcomes.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(defect_rows[0].keys()))
        w.writeheader()
        w.writerows(defect_rows)

    # 5. Compute arm summaries, E3 vs E1 transitions, per-product & per-family tables
    arms_summary = {arm: _summarize_arm(defect_rows, f"outcome_{arm}") for arm in ("E0", "E1", "E2", "E3")}

    # E3 vs E1 detection and typing transitions
    gained = [r for r in defect_rows if r["e1_det"] == 0 and r["e3_det"] == 1]
    lost = [r for r in defect_rows if r["e1_det"] == 1 and r["e3_det"] == 0]
    gained_typed_ok = sum(1 for r in gained if r["outcome_E3"] == "correct_route_alarm_correct_type")
    lost_typed_ok = sum(1 for r in lost if r["outcome_E1"] == "correct_route_alarm_correct_type")

    # 2,000 paired source bootstrap replicates stratified by (category, true_class)
    boot = _stratified_bootstrap(defect_rows, n_boot=2000, seed=42)

    # Per-product and per-family CSVs
    _write_grouped_table(defect_rows, "category", DOCS_9E / "per_product_table.csv")
    _write_grouped_table(defect_rows, "true_class", DOCS_9E / "per_family_table.csv", group_key2="category")

    summary = {
        "locks": lock,
        "arms": arms_summary,
        "e3_normal_false_alarms": len(e3_normal_fps),
        "e3_normal_true_negatives": e3_tn,
        "e3_vs_e1_transitions": {
            "newly_detected_by_E3": len(gained),
            "newly_detected_and_correctly_typed": gained_typed_ok,
            "lost_by_E3_vs_E1": len(lost),
            "lost_and_previously_correctly_typed": lost_typed_ok,
            "net_joint_typing_gain": arms_summary["E3"]["joint_correct"] - arms_summary["E1"]["joint_correct"],
            "conditional_typing_acc_E1": arms_summary["E1"]["conditional_typing_acc"],
            "conditional_typing_acc_E3": arms_summary["E3"]["conditional_typing_acc"],
        },
        "bootstrap_2000_stratified": boot,
        "peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 ** 2), 3),
    }
    (DOCS_9E / "phase9e_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _summarize_arm(rows: List[Dict[str, Any]], key: str) -> Dict[str, Any]:
    counts = Counter(r[key] for r in rows)
    n = len(rows)
    joint = counts["correct_route_alarm_correct_type"]
    reached_stage3 = joint + counts["correct_route_alarm_wrong_type"]
    by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    macro_joint = float(np.mean([
        sum(1 for x in v if x[key] == "correct_route_alarm_correct_type") / len(v)
        for v in by_cat.values()
    ]))
    macro_cond = float(np.mean([
        sum(1 for x in v if x[key] == "correct_route_alarm_correct_type") /
        max(1, sum(1 for x in v if x[key] in ("correct_route_alarm_correct_type", "correct_route_alarm_wrong_type")))
        for v in by_cat.values()
    ]))
    return {
        "total_defects": n,
        "partition": {k: counts[k] for k in OUTCOME_CATEGORIES},
        "joint_correct": joint,
        "joint_acc": joint / n,
        "reached_stage3_routed_and_detected": reached_stage3,
        "conditional_typing_acc": joint / reached_stage3 if reached_stage3 else 0.0,
        "product_macro_joint_acc": macro_joint,
        "product_macro_conditional_acc": macro_cond,
    }


def _stratified_bootstrap(rows: List[Dict[str, Any]], n_boot: int = 2000, seed: int = 42) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    strata: Dict[Tuple[str, str], List[int]] = defaultdict(list)
    for idx, r in enumerate(rows):
        strata[(r["category"], r["true_class"])].append(idx)
    strata_arrays = [np.asarray(idxs, dtype=np.int64) for idxs in strata.values()]

    ok_e0 = np.asarray([1 if r["outcome_E0"] == "correct_route_alarm_correct_type" else 0 for r in rows], dtype=np.float64)
    ok_e1 = np.asarray([1 if r["outcome_E1"] == "correct_route_alarm_correct_type" else 0 for r in rows], dtype=np.float64)
    ok_e2 = np.asarray([1 if r["outcome_E2"] == "correct_route_alarm_correct_type" else 0 for r in rows], dtype=np.float64)
    ok_e3 = np.asarray([1 if r["outcome_E3"] == "correct_route_alarm_correct_type" else 0 for r in rows], dtype=np.float64)

    d_e3_e1 = np.empty(n_boot, dtype=np.float64)
    d_e3_e0 = np.empty(n_boot, dtype=np.float64)
    d_e2_e1 = np.empty(n_boot, dtype=np.float64)
    n = float(len(rows))
    for b in range(n_boot):
        boot_idx = np.concatenate([arr[rng.integers(0, len(arr), size=len(arr))] for arr in strata_arrays])
        m0 = ok_e0[boot_idx].sum() / n
        m1 = ok_e1[boot_idx].sum() / n
        m2 = ok_e2[boot_idx].sum() / n
        m3 = ok_e3[boot_idx].sum() / n
        d_e3_e1[b] = m3 - m1
        d_e3_e0[b] = m3 - m0
        d_e2_e1[b] = m2 - m1

    def _ci(arr: np.ndarray) -> Dict[str, float]:
        return {
            "mean": float(arr.mean()),
            "ci95_low": float(np.percentile(arr, 2.5)),
            "ci95_high": float(np.percentile(arr, 97.5)),
        }

    return {
        "n_boot": n_boot,
        "seed": seed,
        "E3_minus_E1_joint_acc": _ci(d_e3_e1),
        "E3_minus_E0_joint_acc": _ci(d_e3_e0),
        "E2_minus_E1_joint_acc": _ci(d_e2_e1),
    }


def _write_grouped_table(rows: List[Dict[str, Any]], group_key: str, out_path: Path, group_key2: str | None = None) -> None:
    groups: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        k = (r[group_key2], r[group_key]) if group_key2 else r[group_key]
        groups[k].append(r)

    out_rows = []
    for k in sorted(groups):
        grp = groups[k]
        n = len(grp)
        row: Dict[str, Any] = {}
        if group_key2:
            row[group_key2], row[group_key] = k
        else:
            row[group_key] = k
        row["n_defects"] = n
        for arm in ("E0", "E1", "E2", "E3"):
            ok = sum(1 for r in grp if r[f"outcome_{arm}"] == "correct_route_alarm_correct_type")
            reached = sum(1 for r in grp if r[f"outcome_{arm}"] in ("correct_route_alarm_correct_type", "correct_route_alarm_wrong_type"))
            row[f"{arm}_joint_ok"] = ok
            row[f"{arm}_joint_acc"] = round(ok / n, 6)
            row[f"{arm}_reached_s3"] = reached
            row[f"{arm}_cond_acc"] = round(ok / reached, 6) if reached else 0.0
        out_rows.append(row)

    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)


if __name__ == "__main__":
    out = run_phase9e_evaluation()
    print(json.dumps({
        "arms": out["arms"],
        "e3_vs_e1_transitions": out["e3_vs_e1_transitions"],
        "bootstrap_2000_stratified": out["bootstrap_2000_stratified"],
        "e3_normal_false_alarms": out["e3_normal_false_alarms"],
        "e3_normal_true_negatives": out["e3_normal_true_negatives"],
        "peak_rss_gib": out["peak_rss_gib"],
    }, indent=2))

