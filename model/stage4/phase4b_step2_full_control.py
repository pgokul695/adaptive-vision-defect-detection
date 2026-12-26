"""Phase 4B Section 2: Evaluate the missing full-image pipeline control (no new classifier fitting)."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent.parent


def main() -> None:
    docs_dir = ROOT_DIR / "docs/phase4b"
    docs_dir.mkdir(parents=True, exist_ok=True)

    oof = list(csv.DictReader((ROOT_DIR / "docs/phase4a/oof_predictions.csv").open()))
    fa_rows = list(csv.DictReader((ROOT_DIR / "docs/phase4a/phase4a_false_alarm_assignments.csv").open()))
    fa_by_det = {r["detector"]: int(r["normal_fps"]) for r in fa_rows}

    gates = [
        ("P0_global_orig", "det_P0_global", "pred_crop_P0"),
        ("P0_percat_diag", "det_P0_percat", "pred_crop_P0"),
        ("A3_s42_global", "det_A3s42", "pred_crop_A3s42"),
        ("A3_s123_global", "det_A3s123", "pred_crop_A3s123"),
        ("A3_s456_global", "det_A3s456", "pred_crop_A3s456"),
    ]

    ctrl_rows: List[Dict[str, Any]] = []
    for gname, det_col, crop_col in gates:
        n_tot = len(oof)
        missed = sum(1 for r in oof if int(r[det_col]) == 0)
        det_rows = [r for r in oof if int(r[det_col]) == 1]

        full_correct = sum(1 for r in det_rows if r["pred_full_image"] == r["true_class"])
        full_wrong = len(det_rows) - full_correct
        crop_correct = sum(1 for r in det_rows if r[crop_col] == r["true_class"])

        both_ok = sum(1 for r in det_rows if r["pred_full_image"] == r["true_class"] and r[crop_col] == r["true_class"])
        both_bad = sum(1 for r in det_rows if r["pred_full_image"] != r["true_class"] and r[crop_col] != r["true_class"])
        full_wins = sum(1 for r in det_rows if r["pred_full_image"] == r["true_class"] and r[crop_col] != r["true_class"])
        crop_wins = sum(1 for r in det_rows if r["pred_full_image"] != r["true_class"] and r[crop_col] == r["true_class"])

        ctrl_rows.append({
            "detector": gname,
            "eligible_defects": n_tot,
            "missed_detection": missed,
            "detected_total": len(det_rows),
            "full_det_correct": full_correct,
            "full_det_wrong": full_wrong,
            "full_e2e_acc": round(full_correct / n_tot, 4),
            "full_cond_acc": round(full_correct / max(1, len(det_rows)), 4),
            "gt_predcrop_e2e_acc": round(crop_correct / n_tot, 4),
            "gt_predcrop_cond_acc": round(crop_correct / max(1, len(det_rows)), 4),
            "paired_both_ok": both_ok,
            "paired_both_bad": both_bad,
            "paired_full_wins": full_wins,
            "paired_gt_predcrop_wins": crop_wins,
            "eligible_normal_fps": fa_by_det[gname],
        })

    with (docs_dir / "full_image_pipeline_control.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ctrl_rows[0].keys()))
        w.writeheader()
        w.writerows(ctrl_rows)
    print(json.dumps(ctrl_rows, indent=2))


if __name__ == "__main__":
    main()

