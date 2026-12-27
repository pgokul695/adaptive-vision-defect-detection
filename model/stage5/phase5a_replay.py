"""Phase 5A Tasks 3-5: Archived replay of Stage 1 R-CLOSED routing -> P0 detector -> Phase 4A OOF typing."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix

from model.data.transforms import PairedTransform
from model.stage2.patch_nn import PatchNNDetector

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
AD1_ROOT = ROOT_DIR / "mvtec_ad_1"


def resolve_ad1_image_path(rel_path: str) -> Path:
    for base in [AD1_ROOT, ROOT_DIR / "mvtec_anomaly_detection", ROOT_DIR / "data/mvtec_ad1"]:
        cand = base / rel_path
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Cannot locate AD1 image {rel_path}")


def evaluate_routed_sample(
    sample_id: str,
    true_cat: str,
    pred_cat: str,
    status: str,
    true_defect: Optional[str],
    p0_archived_scores: Dict[str, float],
    percat_thresholds: Dict[str, float],
    oof_preds: Dict[str, str],
    wrong_route_scorer: Callable[[str, str], float],
) -> Dict[str, Any]:
    """Evaluate a single routed image without ever falling back to true_cat on wrong routes."""
    routed_correct = int(pred_cat == true_cat)
    if routed_correct:
        det_score = float(p0_archived_scores[sample_id])
        score_source = "archived_p0_test_final"
    else:
        det_score = float(wrong_route_scorer(sample_id, pred_cat))
        score_source = f"recomputed_against_{pred_cat}_bank"

    thr = float(percat_thresholds[pred_cat])
    det_pred = int(det_score >= thr)

    eligible_for_typing = int(true_cat != "toothbrush" and status == "anomalous")
    if eligible_for_typing:
        if routed_correct and sample_id in oof_preds:
            pred_type = str(oof_preds[sample_id])
            type_supported = 1
        else:
            pred_type = "UNSUPPORTED_WRONG_ROUTE"
            type_supported = 0

        if not routed_correct:
            outcome = "incorrect_product_route"
        elif det_pred == 0:
            outcome = "correct_route_missed_defect"
        elif type_supported == 1 and pred_type == true_defect:
            outcome = "correct_route_detected_and_correct_type"
        else:
            outcome = "correct_route_detected_wrong_or_unsupported_type"

        strict_joint_success = int(outcome == "correct_route_detected_and_correct_type")
    else:
        pred_type = ""
        type_supported = 0
        outcome = "normal_or_excluded"
        strict_joint_success = 0

    return {
        "sample_id": sample_id,
        "true_category": true_cat,
        "pred_category": pred_cat,
        "routed_correct": routed_correct,
        "status": status,
        "true_defect": true_defect or "",
        "eligible_for_typing": eligible_for_typing,
        "p0_score_used": det_score,
        "p0_threshold_used": thr,
        "score_source": score_source,
        "det_pred": det_pred,
        "pred_defect_type": pred_type,
        "type_supported": type_supported,
        "defect_outcome": outcome,
        "strict_joint_success": strict_joint_success,
    }


def _detection_metrics(rows: List[Dict[str, Any]], categories: List[str]) -> Dict[str, Any]:
    y_true = np.asarray([1 if r["status"] == "anomalous" else 0 for r in rows], dtype=np.int32)
    y_pred = np.asarray([r["det_pred"] for r in rows], dtype=np.int32)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    recalls, fprs = [], []
    for c in categories:
        cr = [r for r in rows if r["true_category"] == c]
        yt = np.asarray([1 if r["status"] == "anomalous" else 0 for r in cr], dtype=np.int32)
        yp = np.asarray([r["det_pred"] for r in cr], dtype=np.int32)
        ctn, cfp, cfn, ctp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
        recalls.append(float(ctp / (ctp + cfn)))
        fprs.append(float(cfp / (cfp + ctn)))
    return {
        "n_total": int(len(rows)),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "pooled_recall": float(tp / (tp + fn)),
        "pooled_fpr": float(fp / (fp + tn)),
        "macro_recall": float(np.mean(recalls)),
        "macro_fpr": float(np.mean(fprs)),
    }


def main() -> None:
    proto_p = ROOT_DIR / "docs/phase5a/phase5a_protocol.yaml"
    lock_p = ROOT_DIR / "docs/phase5a/phase5a_protocol_lock.json"
    lock = json.loads(lock_p.read_text(encoding="utf-8"))
    assert hashlib.sha256(proto_p.read_bytes()).hexdigest() == lock["protocol_sha256"]

    docs_dir = ROOT_DIR / "docs/phase5a"
    runs_dir = ROOT_DIR / "runs/phase5a"
    docs_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    p1 = json.loads((ROOT_DIR / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    p1_test = {s["sample_id"]: s for s in p1["samples"] if s["experimental_split"] == "test_final"}

    router = joblib.load(ROOT_DIR / "runs/phase2/artifacts/closed_set_router.joblib")
    s1_meta = json.loads(
        (ROOT_DIR / "runs/phase2/cache/mobilenetv3_small_final_gap_test_final_e43625ac0048.meta.json").read_text(encoding="utf-8")
    )
    s1_npz = np.load(ROOT_DIR / "runs/phase2/cache/mobilenetv3_small_final_gap_test_final_e43625ac0048.npz", allow_pickle=False)
    s1_ids = list(s1_meta["sample_ids"])
    embs = s1_npz["embeddings"]

    # Pure prediction from cached embeddings (apply router's l2_norm; no label/path exposure)
    if router.get("l2_norm", True):
        embs = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-12)
    pred_idx = router["classifier"].predict(embs)
    class_names = router["class_names"]
    s1_pred_by_id = {sid: str(class_names[int(idx)]) for sid, idx in zip(s1_ids, pred_idx)}

    p0_npz = np.load(ROOT_DIR / "runs/phase3f1/p0_patch_nn_test_final.npz", allow_pickle=False)
    p0_archived = {str(sid): float(sc) for sid, sc in zip(p0_npz["sample_id"].tolist(), p0_npz["anomaly_score"].tolist())}
    cal_lock = json.loads((ROOT_DIR / "docs/phase4a/p0_per_category_calibration_lock.json").read_text(encoding="utf-8"))
    percat_thr = {cat: float(info["threshold_95pct"]) for cat, info in cal_lock["per_category"].items()}

    oof_df = pd.read_csv(ROOT_DIR / "docs/phase4a/oof_predictions.csv")
    oof_preds = dict(zip(oof_df["sample_id"].tolist(), oof_df["pred_full_image"].tolist()))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tf = PairedTransform(profile="test", image_size=224)
    detector = None
    bank_cache: Dict[str, torch.Tensor] = {}

    def _wrong_route_score(sid: str, pred_cat: str) -> float:
        nonlocal detector
        if detector is None:
            detector = PatchNNDetector(pretrained=True).to(device)
            detector.eval()
        if pred_cat not in bank_cache:
            bk = torch.load(ROOT_DIR / f"runs/phase3f1/banks/{pred_cat}_bank.pt", map_location=device, weights_only=False)
            bank_cache[pred_cat] = bk["bank_tensor"].to(device)
        img_p = resolve_ad1_image_path(p1_test[sid]["image_path"])
        img_t, _, _ = tf(Image.open(img_p).convert("RGB"), None)
        out = detector.predict_with_bank(img_t.unsqueeze(0).to(device), bank_cache[pred_cat])
        return float(out["anomaly_score"].item())

    replay_rows: List[Dict[str, Any]] = []
    for sid in sorted(p1_test.keys()):
        s = p1_test[sid]
        replay_rows.append(
            evaluate_routed_sample(
                sample_id=sid,
                true_cat=s["category"],
                pred_cat=s1_pred_by_id[sid],
                status=s["status"],
                true_defect=s.get("defect_type"),
                p0_archived_scores=p0_archived,
                percat_thresholds=percat_thr,
                oof_preds=oof_preds,
                wrong_route_scorer=_wrong_route_score,
            )
        )

    df_rep = pd.DataFrame(replay_rows)
    df_rep.to_csv(runs_dir / "per_image_replay.csv", index=False)

    # Routing confusion matrix (15x15)
    cats15 = sorted(set(r["true_category"] for r in replay_rows))
    cats14 = [c for c in cats15 if c != "toothbrush"]
    cm15 = confusion_matrix(
        [r["true_category"] for r in replay_rows],
        [r["pred_category"] for r in replay_rows],
        labels=cats15,
    )
    pd.DataFrame(cm15, index=cats15, columns=cats15).to_csv(docs_dir / "routing_confusion_matrix_15.csv")

    # Routing accuracy split by normal vs anomalous
    norm_rows = [r for r in replay_rows if r["status"] == "normal"]
    def_rows = [r for r in replay_rows if r["status"] == "anomalous"]
    elig_def_rows = [r for r in replay_rows if r["eligible_for_typing"] == 1]
    elig_norm_rows = [r for r in norm_rows if r["true_category"] != "toothbrush"]

    # Outcome breakdown on 1,228 eligible defects
    outcome_counts = {
        k: int(sum(1 for r in elig_def_rows if r["defect_outcome"] == k))
        for k in [
            "incorrect_product_route",
            "correct_route_missed_defect",
            "correct_route_detected_wrong_or_unsupported_type",
            "correct_route_detected_and_correct_type",
        ]
    }
    assert sum(outcome_counts.values()) == 1228

    # Paired table vs known-routing baseline
    known_rows = []
    for r in elig_def_rows:
        sid = r["sample_id"]
        known_det = int(p0_archived[sid] >= percat_thr[r["true_category"]])
        known_ok = int(known_det == 1 and oof_preds[sid] == r["true_defect"])
        known_rows.append((sid, known_det, known_ok, r["strict_joint_success"], r))

    both_ok = sum(1 for _, _, ko, ao, _ in known_rows if ko == 1 and ao == 1)
    only_known_ok = sum(1 for _, _, ko, ao, _ in known_rows if ko == 1 and ao == 0)
    only_auto_ok = sum(1 for _, _, ko, ao, _ in known_rows if ko == 0 and ao == 1)
    both_fail = sum(1 for _, _, ko, ao, _ in known_rows if ko == 0 and ao == 0)
    changed_outcomes = [
        {
            "sample_id": sid,
            "true_category": r["true_category"],
            "pred_category": r["pred_category"],
            "true_defect": r["true_defect"],
            "known_det": kd,
            "known_strict_success": ko,
            "auto_det": r["det_pred"],
            "auto_strict_success": ao,
            "auto_outcome": r["defect_outcome"],
            "p0_score_true_bank": p0_archived[sid],
            "p0_score_pred_bank": r["p0_score_used"],
        }
        for sid, kd, ko, ao, r in known_rows
        if ko != ao or r["routed_correct"] == 0
    ]
    pd.DataFrame(
        [{"both_correct": both_ok, "only_known_correct": only_known_ok, "only_auto_correct": only_auto_ok, "both_wrong": both_fail}]
    ).to_csv(docs_dir / "paired_outcomes_1228.csv", index=False)

    # Open-set descriptive table from archived docs/phase2/open_set_results.json
    os_res = json.loads((ROOT_DIR / "docs/phase2/open_set_results.json").read_text(encoding="utf-8"))
    open_set_descriptive = {
        "note": "9-known / 3-unknown R-OPEN benchmark (archived Phase 2; never mixed into 15-category primary arm).",
        "threshold": os_res["selected_model"]["threshold"],
        "known_normal": {
            "total": os_res["known_normal_vs_unknown"]["num_known"],
            "accepted": os_res["known_normal_vs_unknown"]["known_vs_unknown_cm"][0][0],
            "rejected_as_unknown": os_res["known_normal_vs_unknown"]["known_vs_unknown_cm"][0][1],
            "frr": os_res["known_normal_vs_unknown"]["known_false_rejection_rate"],
        },
        "known_anomalous": {
            "total": os_res["known_anomalous_vs_unknown"]["num_known"],
            "accepted": os_res["known_anomalous_vs_unknown"]["known_vs_unknown_cm"][0][0],
            "rejected_as_unknown": os_res["known_anomalous_vs_unknown"]["known_vs_unknown_cm"][0][1],
            "frr": os_res["known_anomalous_vs_unknown"]["known_false_rejection_rate"],
        },
        "eval_unknown": {
            "total": os_res["combined"]["num_unknown"],
            "accepted_as_unknown": os_res["combined"]["known_vs_unknown_cm"][1][1],
            "falsely_accepted_as_known": os_res["combined"]["known_vs_unknown_cm"][1][0],
            "unknown_recall": os_res["combined"]["unknown_recall"],
        },
    }

    summary = {
        "routing_accuracy": {
            "all_1725": {"correct": int(sum(r["routed_correct"] for r in replay_rows)), "total": 1725, "acc": float(np.mean([r["routed_correct"] for r in replay_rows]))},
            "normal_467": {"correct": int(sum(r["routed_correct"] for r in norm_rows)), "total": 467, "acc": float(np.mean([r["routed_correct"] for r in norm_rows]))},
            "defective_1258": {"correct": int(sum(r["routed_correct"] for r in def_rows)), "total": 1258, "acc": float(np.mean([r["routed_correct"] for r in def_rows]))},
            "eligible_defective_1228": {"correct": int(sum(r["routed_correct"] for r in elig_def_rows)), "total": 1228, "acc": float(np.mean([r["routed_correct"] for r in elig_def_rows]))},
        },
        "defective_1228_outcomes": outcome_counts,
        "paired_595_survival": {
            "both_correct": both_ok,
            "only_known_correct": only_known_ok,
            "only_auto_correct": only_auto_ok,
            "both_wrong": both_fail,
            "changed_or_misrouted_records": changed_outcomes,
        },
        "normal_breakdown": {
            "all_15_normals": {
                "total": len(norm_rows),
                "wrong_product_route": int(sum(1 - r["routed_correct"] for r in norm_rows)),
                "false_anomaly_alarms": int(sum(r["det_pred"] for r in norm_rows)),
            },
            "eligible_14_normals": {
                "total": len(elig_norm_rows),
                "wrong_product_route": int(sum(1 - r["routed_correct"] for r in elig_norm_rows)),
                "false_anomaly_alarms": int(sum(r["det_pred"] for r in elig_norm_rows)),
            },
        },
        "detection_all_15": _detection_metrics(replay_rows, cats15),
        "detection_eligible_14": _detection_metrics([r for r in replay_rows if r["true_category"] != "toothbrush"], cats14),
        "open_set_descriptive_9known": open_set_descriptive,
    }
    (docs_dir / "phase5a_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
