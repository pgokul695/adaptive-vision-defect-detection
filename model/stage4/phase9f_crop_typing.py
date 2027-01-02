"""Phase 9F — S0_58-guided crop vs matched-dimension control crop vs full-image defect typing."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import resource
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import timm
import torch

from model.data.transforms import PairedTransform
from model.stage2.phase9e_typing_eval import classify_defect_outcome
from model.stage5.s0_58_adapter import ELIGIBLE_14, ROOT

DOCS_9F = ROOT / "docs/phase9f"
RUNS_9F = ROOT / "runs/phase9f"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_s058_guided_crop(map_448: np.ndarray, orig_hw: Tuple[int, int]) -> Tuple[int, int, int, int]:
    """Deterministic S0_58-guided crop [x0, y0, x1, y1] in original image coordinates."""
    orig_h, orig_w = int(orig_hw[0]), int(orig_hw[1])
    map_orig = cv2.resize(map_448.astype(np.float32), (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    flat_idx = int(np.argmax(map_orig))  # row-major first-maximum tie break
    py, px = divmod(flat_idx, orig_w)
    m_max = float(map_orig[py, px])
    mask = (map_orig >= 0.85 * m_max).astype(np.uint8)
    n_labels, labels = cv2.connectedComponents(mask, connectivity=8)
    peak_lbl = int(labels[py, px])
    if peak_lbl > 0 and n_labels > 1:
        ys, xs = np.where(labels == peak_lbl)
        bx0, bx1 = int(xs.min()), int(xs.max()) + 1
        by0, by1 = int(ys.min()), int(ys.max()) + 1
    else:
        bx0, by0, bx1, by1 = px, py, px + 1, py + 1

    bw, bh = bx1 - bx0, by1 - by0
    pad_x = int(round(0.2 * bw))
    pad_y = int(round(0.2 * bh))
    x0 = max(0, bx0 - pad_x)
    y0 = max(0, by0 - pad_y)
    x1 = min(orig_w, bx1 + pad_x)
    y1 = min(orig_h, by1 + pad_y)

    min_side = max(112, int(round(0.25 * min(orig_w, orig_h))))
    target_w = min(orig_w, max(min_side, x1 - x0))
    target_h = min(orig_h, max(min_side, y1 - y0))

    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    nx0 = int(round(cx - 0.5 * target_w))
    ny0 = int(round(cy - 0.5 * target_h))
    nx0 = max(0, min(orig_w - target_w, nx0))
    ny0 = max(0, min(orig_h - target_h, ny0))
    return nx0, ny0, nx0 + target_w, ny0 + target_h


def compute_matched_control_crop(
    opaque_id: str, f2_box: Tuple[int, int, int, int], orig_hw: Tuple[int, int]
) -> Tuple[int, int, int, int]:
    """Seeded same-dimension control crop independent of anomaly map and ground truth."""
    orig_h, orig_w = int(orig_hw[0]), int(orig_hw[1])
    cw = f2_box[2] - f2_box[0]
    ch = f2_box[3] - f2_box[1]
    seed_bytes = hashlib.sha256(f"{opaque_id}_f1_seed42".encode("utf-8")).digest()
    seed_int = int.from_bytes(seed_bytes[:8], "little")
    rng = np.random.default_rng(seed_int)
    cx0 = int(rng.integers(0, max(1, orig_w - cw + 1)))
    cy0 = int(rng.integers(0, max(1, orig_h - ch + 1)))
    return cx0, cy0, cx0 + cw, cy0 + ch


def box_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return float(inter / max(1, area_a + area_b - inter))


def lock_phase9f_protocol(root: Path = ROOT) -> Dict[str, Any]:
    DOCS_9F.mkdir(parents=True, exist_ok=True)
    lock = {
        "phase": "9F",
        "protocol_sha256": _sha256_file(DOCS_9F / "phase9f_protocol.yaml"),
        "code_sha256": _sha256_file(Path(__file__)),
        "cv_manifest_sha256": _sha256_file(root / "docs/phase4a/phase4a_cv_manifest.json"),
        "oof_4a_sha256": _sha256_file(root / "docs/phase4a/oof_predictions.csv"),
        "phase9d_routed_seal_sha256": _sha256_file(root / "runs/phase9d/routed_predictions_sealed.json"),
    }
    (DOCS_9F / "phase9f_protocol_lock.json").write_text(json.dumps(lock, indent=2), encoding="utf-8")
    return lock


@torch.no_grad()
def extract_features(
    root: Path = ROOT,
    categories: Tuple[str, ...] = ELIGIBLE_14,
    profile_only: bool = False,
) -> Dict[str, Any]:
    DOCS_9F.mkdir(parents=True, exist_ok=True)
    RUNS_9F.mkdir(parents=True, exist_ok=True)
    lock = lock_phase9f_protocol(root=root)

    cv = json.loads((root / "docs/phase4a/phase4a_cv_manifest.json").read_text(encoding="utf-8"))
    cv_by_sid = {str(s["sample_id"]): s for s in cv["samples"]}
    opaque_map = json.loads((root / "docs/phase9a2/opaque_id_map.json").read_text(encoding="utf-8"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = timm.create_model("resnet50", pretrained=True, num_classes=0).to(device)
    backbone.eval()
    tf = PairedTransform(profile="test", image_size=224)

    t0 = time.perf_counter()
    opaque_ids: List[str] = []
    cats_list: List[str] = []
    x_full_list: List[np.ndarray] = []
    x_f1_list: List[np.ndarray] = []
    x_f2_list: List[np.ndarray] = []
    crop_stats: List[Dict[str, Any]] = []

    for cat in categories:
        sid_to_oid = {str(e["sample_id"]): str(e["opaque_id"]) for e in opaque_map[cat]}
        with np.load(root / "runs/phase9a2/predictions" / f"{cat}_replay.npz", allow_pickle=False) as z:
            r_oids = [str(x) for x in z["opaque_id"]]
            r_maps = z["maps_448"]
        oid_to_idx = {oid: i for i, oid in enumerate(r_oids)}

        cat_samples = [s for s in cv["samples"] if s["category"] == cat]
        for s in cat_samples:
            sid = str(s["sample_id"])
            oid = sid_to_oid[sid]
            map_448 = r_maps[oid_to_idx[oid]]
            img_path = root / "mvtec_anomaly_detection" / str(s["image_path"])
            with Image.open(img_path) as im:
                pil_rgb = im.convert("RGB")
            orig_w, orig_h = pil_rgb.size
            f2_box = compute_s058_guided_crop(map_448, (orig_h, orig_w))
            f1_box = compute_matched_control_crop(oid, f2_box, (orig_h, orig_w))

            crop_f1 = pil_rgb.crop(f1_box)
            crop_f2 = pil_rgb.crop(f2_box)

            t_full, _, _ = tf(pil_rgb, None)
            t_f1, _, _ = tf(crop_f1, None)
            t_f2, _, _ = tf(crop_f2, None)
            batch = torch.stack([t_full, t_f1, t_f2]).to(device)
            feats = backbone(batch).detach().cpu().numpy().astype(np.float32)

            opaque_ids.append(oid)
            cats_list.append(cat)
            x_full_list.append(feats[0])
            x_f1_list.append(feats[1])
            x_f2_list.append(feats[2])

            cw, ch = f2_box[2] - f2_box[0], f2_box[3] - f2_box[1]
            crop_stats.append({
                "opaque_id": oid,
                "category": cat,
                "orig_hw": [orig_h, orig_w],
                "f2_box": list(f2_box),
                "f1_box": list(f1_box),
                "crop_area_frac": (cw * ch) / float(orig_h * orig_w),
                "spans_whole_image": bool(cw == orig_w and ch == orig_h),
                "f1_f2_iou": box_iou(f1_box, f2_box),
            })

    elapsed_s = round(time.perf_counter() - t0, 3)
    vram_mb = round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 2) if torch.cuda.is_available() else 0.0
    rss_gib = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 ** 2), 3)

    if profile_only:
        prof = {
            "categories": list(categories),
            "n_images": len(opaque_ids),
            "elapsed_s": elapsed_s,
            "projected_1228_s": round(elapsed_s * (1228.0 / max(1, len(opaque_ids))), 2),
            "peak_vram_mb": vram_mb,
            "peak_rss_gib": rss_gib,
        }
        (DOCS_9F / "profiling_one_product.json").write_text(json.dumps(prof, indent=2), encoding="utf-8")
        return prof

    feat_path = RUNS_9F / "opaque_features_sealed.npz"
    np.savez_compressed(
        feat_path,
        opaque_id=np.asarray(opaque_ids),
        category=np.asarray(cats_list),
        X_full=np.stack(x_full_list),
        X_f1=np.stack(x_f1_list),
        X_f2=np.stack(x_f2_list),
    )
    feat_sha = _sha256_file(feat_path)
    (DOCS_9F / "crop_geometry_stats.json").write_text(json.dumps(crop_stats, indent=2), encoding="utf-8")

    prov = {
        "locks": lock,
        "features_npz_sha256": feat_sha,
        "n_images": len(opaque_ids),
        "elapsed_s": elapsed_s,
        "peak_vram_mb": vram_mb,
        "peak_rss_gib": rss_gib,
        "mean_crop_area_frac": float(np.mean([c["crop_area_frac"] for c in crop_stats])),
        "whole_image_crops": int(sum(1 for c in crop_stats if c["spans_whole_image"])),
        "mean_f1_f2_iou": float(np.mean([c["f1_f2_iou"] for c in crop_stats])),
    }
    (DOCS_9F / "feature_provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    return prov


def run_oof_and_score(root: Path = ROOT) -> Dict[str, Any]:
    DOCS_9F.mkdir(parents=True, exist_ok=True)
    RUNS_9F.mkdir(parents=True, exist_ok=True)

    cv = json.loads((root / "docs/phase4a/phase4a_cv_manifest.json").read_text(encoding="utf-8"))
    opaque_map = json.loads((root / "docs/phase9a2/opaque_id_map.json").read_text(encoding="utf-8"))
    oid_to_sid: Dict[str, str] = {}
    for cat in ELIGIBLE_14:
        for e in opaque_map[cat]:
            oid_to_sid[str(e["opaque_id"])] = str(e["sample_id"])

    cv_by_sid = {str(s["sample_id"]): s for s in cv["samples"]}
    oof_4a = {r["sample_id"]: r for r in csv.DictReader((root / "docs/phase4a/oof_predictions.csv").open("r", encoding="utf-8"))}
    rows_9e = {r["sample_id"]: r for r in csv.DictReader((root / "docs/phase9e/source_level_outcomes.csv").open("r", encoding="utf-8"))}
    tiny_sids = _load_tiny_sids(root)

    with np.load(RUNS_9F / "opaque_features_sealed.npz", allow_pickle=False) as z:
        z_oids = [str(x) for x in z["opaque_id"]]
        z_cats = [str(x) for x in z["category"]]
        X_full = z["X_full"].astype(np.float32)
        X_f1 = np.concatenate([X_full, z["X_f1"].astype(np.float32)], axis=1)
        X_f2 = np.concatenate([X_full, z["X_f2"].astype(np.float32)], axis=1)

    folds = np.asarray([int(cv_by_sid[oid_to_sid[oid]]["fold"]) for oid in z_oids], dtype=np.int32)
    labels = np.asarray([str(cv_by_sid[oid_to_sid[oid]]["defect_type"]) for oid in z_oids])

    preds = {"F0": [""] * len(z_oids), "F1": [""] * len(z_oids), "F2": [""] * len(z_oids)}
    arm_feats = {"F0": X_full, "F1": X_f1, "F2": X_f2}
    fold_audits: List[Dict[str, Any]] = []

    for cat in ELIGIBLE_14:
        cat_idx = np.flatnonzero(np.asarray(z_cats) == cat)
        for fold in range(5):
            tr_idx = cat_idx[folds[cat_idx] != fold]
            va_idx = cat_idx[folds[cat_idx] == fold]
            assert len(set(tr_idx) & set(va_idx)) == 0
            y_tr = labels[tr_idx]
            for arm_name, X in arm_feats.items():
                scaler = StandardScaler().fit(X[tr_idx])
                clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42)
                clf.fit(scaler.transform(X[tr_idx]), y_tr)
                p_va = clf.predict(scaler.transform(X[va_idx]))
                for pos, pred_cls in zip(va_idx, p_va):
                    preds[arm_name][int(pos)] = str(pred_cls)
            fold_audits.append({
                "category": cat,
                "fold": fold,
                "n_train": int(len(tr_idx)),
                "n_val": int(len(va_idx)),
                "n_classes_train": int(len(set(y_tr))),
            })

    (DOCS_9F / "fold_audits.json").write_text(json.dumps(fold_audits, indent=2), encoding="utf-8")

    # Seal OOF predictions before joining outcomes
    oof_records = []
    for i, oid in enumerate(z_oids):
        sid = oid_to_sid[oid]
        r9e = rows_9e[sid]
        oof_records.append({
            "opaque_id": oid,
            "sample_id": sid,
            "category": z_cats[i],
            "fold": int(folds[i]),
            "true_class": labels[i],
            "is_tiny": sid in tiny_sids,
            "oof_4a_pred": oof_4a[sid]["pred_full_image"],
            "F0_pred": preds["F0"][i],
            "F1_pred": preds["F1"][i],
            "F2_pred": preds["F2"][i],
            "e1_det": int(r9e["e1_det"]),
            "e3_pred_product": r9e["e3_pred_product"],
            "e3_det": int(r9e["e3_det"]),
        })

    # Verify F0 reproduces Phase 4A oof_predictions.csv
    f0_matches_4a = sum(1 for r in oof_records if r["F0_pred"] == r["oof_4a_pred"])
    oof_seal_path = RUNS_9F / "oof_predictions_9f_sealed.csv"
    with oof_seal_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(oof_records[0].keys()))
        w.writeheader()
        w.writerows(oof_records)

    summary = _score_phase9f(oof_records, f0_matches_4a)
    summary["oof_predictions_sha256"] = _sha256_file(oof_seal_path)
    (DOCS_9F / "phase9f_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _load_tiny_sids(root: Path) -> set[str]:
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


def _score_phase9f(records: List[Dict[str, Any]], f0_matches_4a: int) -> Dict[str, Any]:
    n = len(records)
    arm_metrics: Dict[str, Any] = {}
    joint_vecs: Dict[str, np.ndarray] = {}

    for arm in ("F0", "F1", "F2"):
        outcomes = [
            classify_defect_outcome(
                true_category=r["category"],
                true_class=r["true_class"],
                predicted_product=r["e3_pred_product"],
                alarm=r["e3_det"],
                oof_pred_type=r[f"{arm}_pred"],
            )
            for r in records
        ]
        joint_vec = np.asarray([1 if o == "correct_route_alarm_correct_type" else 0 for o in outcomes], dtype=np.float64)
        joint_vecs[arm] = joint_vec
        diag_ok = sum(1 for r in records if r[f"{arm}_pred"] == r["true_class"])
        reached = sum(1 for o in outcomes if o in ("correct_route_alarm_correct_type", "correct_route_alarm_wrong_type"))
        joint_ok = int(joint_vec.sum())

        by_cat = defaultdict(list)
        for r, j in zip(records, joint_vec):
            by_cat[r["category"]].append(j)
        macro_joint = float(np.mean([np.mean(v) for v in by_cat.values()]))

        lso_idx = [i for i, r in enumerate(records) if r["category"] != "screw"]
        tiny_idx = [i for i, r in enumerate(records) if r["is_tiny"]]
        nontiny_idx = [i for i, r in enumerate(records) if not r["is_tiny"]]

        arm_metrics[arm] = {
            "joint_correct": joint_ok,
            "joint_recall": joint_ok / n,
            "conditional_typing_1172": joint_ok / reached,
            "diagnostic_perfect_all_1228": diag_ok,
            "diagnostic_acc": diag_ok / n,
            "product_macro_joint_recall": macro_joint,
            "leave_screw_out_joint_correct": int(joint_vec[lso_idx].sum()),
            "leave_screw_out_joint_recall": float(joint_vec[lso_idx].mean()),
            "tiny_joint_correct": int(joint_vec[tiny_idx].sum()),
            "tiny_total": len(tiny_idx),
            "nontiny_joint_correct": int(joint_vec[nontiny_idx].sum()),
            "nontiny_total": len(nontiny_idx),
        }

    # Subpopulation gains/losses (newly caught 298, shared 874, P0-only 11)
    def _pair_diff(a: str, b: str, idxs: List[int]) -> Dict[str, int]:
        va, vb = joint_vecs[a][idxs], joint_vecs[b][idxs]
        return {
            "gained": int(np.sum((va == 1) & (vb == 0))),
            "lost": int(np.sum((va == 0) & (vb == 1))),
            "net": int(np.sum(va) - np.sum(vb)),
        }

    newly_idx = [i for i, r in enumerate(records) if r["e1_det"] == 0 and r["e3_det"] == 1]
    shared_idx = [i for i, r in enumerate(records) if r["e1_det"] == 1 and r["e3_det"] == 1 and r["e3_pred_product"] == r["category"]]
    p0_only_idx = [i for i, r in enumerate(records) if r["e1_det"] == 1 and r["e3_det"] == 0]

    # 2,000 paired source bootstrap replicates stratified by (category, true_class)
    rng = np.random.default_rng(42)
    strata = defaultdict(list)
    for i, r in enumerate(records):
        strata[(r["category"], r["true_class"])].append(i)
    strata_arrs = [np.asarray(v, dtype=np.int64) for v in strata.values()]

    d_f2_f0 = np.empty(2000, dtype=np.float64)
    d_f2_f1 = np.empty(2000, dtype=np.float64)
    for b in range(2000):
        bi = np.concatenate([a[rng.integers(0, len(a), size=len(a))] for a in strata_arrs])
        d_f2_f0[b] = (joint_vecs["F2"][bi] - joint_vecs["F0"][bi]).mean()
        d_f2_f1[b] = (joint_vecs["F2"][bi] - joint_vecs["F1"][bi]).mean()

    f2_m_f0_cases = arm_metrics["F2"]["joint_correct"] - arm_metrics["F0"]["joint_correct"]
    f2_m_f1_cases = arm_metrics["F2"]["joint_correct"] - arm_metrics["F1"]["joint_correct"]
    lso_gain = arm_metrics["F2"]["leave_screw_out_joint_correct"] - arm_metrics["F0"]["leave_screw_out_joint_correct"]

    adv = {
        "f2_minus_f0_ge_3pp_and_37": bool(f2_m_f0_cases >= 37 and (f2_m_f0_cases / n) >= 0.03),
        "f2_minus_f0_ci95_low_gt_zero": bool(float(np.percentile(d_f2_f0, 2.5)) > 0.0),
        "f2_beats_f1": bool(f2_m_f1_cases > 0),
        "leave_screw_out_gain_gt_zero": bool(lso_gain > 0),
    }
    adv["ALL_PASSED"] = all(adv.values())

    return {
        "f0_matches_phase4a_oof": f0_matches_4a,
        "arms": arm_metrics,
        "subpopulations": {
            "newly_caught_298_F2_vs_F0": _pair_diff("F2", "F0", newly_idx),
            "shared_874_F2_vs_F0": _pair_diff("F2", "F0", shared_idx),
            "p0_only_11_count": len(p0_only_idx),
            "all_1228_F2_vs_F0": _pair_diff("F2", "F0", list(range(n))),
            "all_1228_F2_vs_F1": _pair_diff("F2", "F1", list(range(n))),
        },
        "bootstrap_2000_stratified": {
            "F2_minus_F0": {
                "mean": float(d_f2_f0.mean()),
                "ci95_low": float(np.percentile(d_f2_f0, 2.5)),
                "ci95_high": float(np.percentile(d_f2_f0, 97.5)),
            },
            "F2_minus_F1": {
                "mean": float(d_f2_f1.mean()),
                "ci95_low": float(np.percentile(d_f2_f1, 2.5)),
                "ci95_high": float(np.percentile(d_f2_f1, 97.5)),
            },
        },
        "advancement": adv,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile-only", action="store_true")
    ap.add_argument("--run-all", action="store_true")
    args = ap.parse_args()
    if args.profile_only:
        print(json.dumps(extract_features(categories=("bottle",), profile_only=True), indent=2))
    elif args.run_all:
        prov = extract_features()
        summ = run_oof_and_score()
        print(json.dumps({"provenance": prov, "summary": summ}, indent=2))


if __name__ == "__main__":
    main()

