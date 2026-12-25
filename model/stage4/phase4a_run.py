"""Phase 4A Sections 4–6: Frozen ResNet-50 embedding extraction, 5-fold CV, and end-to-end evaluation."""
from __future__ import annotations

import csv
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

from model.data.transforms import PairedTransform

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
SEEDS = [42, 123, 456]


def bbox_from_mask(mask_2d: np.ndarray, margin: int = 16, size: int = 224) -> Tuple[int, int, int, int]:
    """Return clipped [y1, y2, x1, x2] bbox of nonzero mask pixels, or full image if empty."""
    ys, xs = np.where(mask_2d > 0)
    if len(ys) == 0:
        return (0, size, 0, size)
    y1 = max(0, int(ys.min()) - margin)
    y2 = min(size, int(ys.max()) + 1 + margin)
    x1 = max(0, int(xs.min()) - margin)
    x2 = min(size, int(xs.max()) + 1 + margin)
    if y2 <= y1 or x2 <= x1:
        return (0, size, 0, size)
    return (y1, y2, x1, x2)


def pred_bbox_from_map(amap_2d: np.ndarray, margin: int = 16, size: int = 224) -> Tuple[int, int, int, int]:
    """Deterministic predicted-crop rule using ONLY the anomaly map (never GT mask or label)."""
    mmax = float(amap_2d.max())
    if mmax <= 0.0:
        return (0, size, 0, size)
    bin_m = (amap_2d >= 0.5 * mmax).astype(np.uint8)
    return bbox_from_mask(bin_m, margin=margin, size=size)


def crop_and_resize_tensor(img_t: torch.Tensor, bbox: Tuple[int, int, int, int], size: int = 224) -> torch.Tensor:
    y1, y2, x1, x2 = bbox
    sub = img_t[:, y1:y2, x1:x2].unsqueeze(0)
    return F.interpolate(sub, size=(size, size), mode="bilinear", align_corners=False).squeeze(0)


@torch.no_grad()
def extract_embeddings(
    backbone: torch.nn.Module,
    img_tensors: List[torch.Tensor],
    device: torch.device,
    batch_size: int = 32,
) -> np.ndarray:
    feats = []
    for i in range(0, len(img_tensors), batch_size):
        bx = torch.stack(img_tensors[i : i + batch_size], dim=0).to(device)
        out = backbone(bx)  # [B, 2048]
        feats.append(out.cpu().numpy().astype(np.float32))
    return np.concatenate(feats, axis=0)


def main() -> None:
    docs_dir = ROOT_DIR / "docs/phase4a"
    runs_dir = ROOT_DIR / "runs/phase4a"
    fig_dir = docs_dir / "figures"
    runs_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    cv_m = json.loads((docs_dir / "phase4a_cv_manifest.json").read_text(encoding="utf-8"))
    ds_root = ROOT_DIR / "mvtec_anomaly_detection"
    gt = np.load(ROOT_DIR / "runs/phase3d/test_final_gt.npz", allow_pickle=False)
    gt_sids = gt["sample_id"].tolist()
    sid_to_gt_idx = {sid: i for i, sid in enumerate(gt_sids)}
    gt_masks = gt["gt_masks"]
    gt_cats = gt["category"].astype(str)
    gt_lbls = gt["label"].astype(np.int32)

    elig_cats = sorted(cv_m["fold_summary"].keys())
    elig_set = set(elig_cats)
    anom_samples = cv_m["samples"]  # 1,228 sorted by sample_id
    anom_gt_indices = [sid_to_gt_idx[s["sample_id"]] for s in anom_samples]

    # Normal samples in the 14 eligible categories (455)
    norm_indices = [i for i in range(len(gt_sids)) if gt_lbls[i] == 0 and gt_cats[i] in elig_set]

    # Load detector maps & decisions
    det_sources = {
        "P0": np.load(ROOT_DIR / "runs/phase3f1/p0_patch_nn_test_final.npz", allow_pickle=False),
        "A3_s42": np.load(ROOT_DIR / "runs/phase3d/predictions/A3_FIXED_FUSION_seed42.npz", allow_pickle=False),
        "A3_s123": np.load(ROOT_DIR / "runs/phase3d/predictions/A3_FIXED_FUSION_seed123.npz", allow_pickle=False),
        "A3_s456": np.load(ROOT_DIR / "runs/phase3d/predictions/A3_FIXED_FUSION_seed456.npz", allow_pickle=False),
    }
    p0_per_cat_cal = json.loads((docs_dir / "p0_per_category_calibration_lock.json").read_text(encoding="utf-8"))["per_category"]

    # 1. Load frozen ResNet-50 (timm/resnet50.a1_in1k, global_pool='avg', 2048-d) & profile
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = timm.create_model("resnet50", pretrained=True, num_classes=0).to(device)
    backbone.eval()

    tf = PairedTransform(profile="test", image_size=224)
    p1_manifest = json.loads((ROOT_DIR / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    p1_by_sid = {s["sample_id"]: s for s in p1_manifest["samples"]}

    # Load normalized full-image tensors once for all 1,228 anom + 455 norm
    anom_full_t = [tf(Image.open(ds_root / s["image_path"]).convert("RGB"), None)[0] for s in anom_samples]
    norm_full_t = [tf(Image.open(ds_root / p1_by_sid[gt_sids[i]]["image_path"]).convert("RGB"), None)[0] for i in norm_indices]

    t0 = time.perf_counter()
    _ = extract_embeddings(backbone, anom_full_t[:100], device, batch_size=32)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    prof_sec = time.perf_counter() - t0
    total_crops = len(anom_full_t) * 6 + len(norm_full_t) * 5
    proj_min = (prof_sec / 100.0) * total_crops / 60.0
    print(f"Embedding profile: {prof_sec:.2f}s for 100 crops -> projected {proj_min:.2f} min for {total_crops} crops (cap 30 min)")
    assert proj_min < 25.0

    # 2. Extract & cache embeddings
    cache_path = runs_dir / "embeddings_cache.npz"
    if cache_path.exists():
        cache = np.load(cache_path, allow_pickle=False)
        if str(cache["cv_manifest_hash"][0]) == cv_m["manifest_hash"]:
            print("Loaded verified embeddings_cache.npz")
        else:
            cache = None
    else:
        cache = None

    if cache is None:
        emb_dict: Dict[str, Any] = {"cv_manifest_hash": np.asarray([cv_m["manifest_hash"]])}
        emb_dict["anom_full"] = extract_embeddings(backbone, anom_full_t, device)
        emb_dict["norm_full"] = extract_embeddings(backbone, norm_full_t, device)

        gt_crops = [crop_and_resize_tensor(anom_full_t[k], bbox_from_mask(gt_masks[anom_gt_indices[k]])) for k in range(len(anom_samples))]
        emb_dict["anom_gt_crop"] = extract_embeddings(backbone, gt_crops, device)

        for dname, dnpz in det_sources.items():
            dmaps = dnpz["anomaly_map"]
            a_crops = [crop_and_resize_tensor(anom_full_t[k], pred_bbox_from_map(dmaps[anom_gt_indices[k]])) for k in range(len(anom_samples))]
            n_crops = [crop_and_resize_tensor(norm_full_t[k], pred_bbox_from_map(dmaps[norm_indices[k]])) for k in range(len(norm_indices))]
            emb_dict[f"anom_pred_{dname}"] = extract_embeddings(backbone, a_crops, device)
            emb_dict[f"norm_pred_{dname}"] = extract_embeddings(backbone, n_crops, device)

        np.savez_compressed(cache_path, **emb_dict)
        cache = np.load(cache_path, allow_pickle=False)
        print("Saved embeddings_cache.npz")

    # 3. Train per-category 5-fold CV linear classifiers (full_image & gt_crop) and evaluate A, B, C, D
    oof_rows: List[Dict[str, Any]] = []
    per_cat_rows: List[Dict[str, Any]] = []
    err_rows: List[Dict[str, Any]] = []
    fa_assign_rows: List[Dict[str, Any]] = []

    # Map sample index in anom_samples by category
    cat_anom_pos: Dict[str, List[int]] = defaultdict(list)
    for idx, s in enumerate(anom_samples):
        cat_anom_pos[s["category"]].append(idx)
    cat_norm_pos: Dict[str, List[int]] = defaultdict(list)
    for idx, gidx in enumerate(norm_indices):
        cat_norm_pos[gt_cats[gidx]].append(idx)

    # Store predictions for each setting
    preds_full = np.empty(len(anom_samples), dtype=object)
    preds_maj = np.empty(len(anom_samples), dtype=object)
    preds_gt = np.empty(len(anom_samples), dtype=object)
    preds_crop_det: Dict[str, np.ndarray] = {d: np.empty(len(anom_samples), dtype=object) for d in det_sources}
    norm_pred_det: Dict[str, np.ndarray] = {d: np.empty(len(norm_indices), dtype=object) for d in det_sources}

    for cat in elig_cats:
        c_idxs = cat_anom_pos[cat]
        n_idxs = cat_norm_pos[cat]
        classes = sorted({anom_samples[i]["defect_type"] for i in c_idxs})
        y_all = np.asarray([classes.index(anom_samples[i]["defect_type"]) for i in c_idxs])
        folds_all = np.asarray([anom_samples[i]["fold"] for i in c_idxs])

        X_full = cache["anom_full"][c_idxs]
        X_gt = cache["anom_gt_crop"][c_idxs]

        # Normal embeddings for FA defect assignment (using fold 0's GT-crop classifier or ensemble? Wait: use fold 0..4 majority/fold-0 is deterministic, let's fit on all c_idxs? No, fit per-fold or full? For normal FPs, they have no fold; use fold 0 classifier or majority vote of 5 fold classifiers—5-fold vote uses only anomalous data, zero normal leakage!)
        norm_votes: Dict[str, List[np.ndarray]] = {d: [] for d in det_sources}

        for f in range(5):
            tr_m = folds_all != f
            va_m = folds_all == f
            va_global_idxs = [c_idxs[j] for j in np.where(va_m)[0]]

            # Majority baseline
            maj_cls = classes[int(Counter(y_all[tr_m].tolist()).most_common(1)[0][0])]
            for g_i in va_global_idxs:
                preds_maj[g_i] = maj_cls

            # A. Full-image classifier
            sc_f = StandardScaler().fit(X_full[tr_m])
            clf_f = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42)
            clf_f.fit(sc_f.transform(X_full[tr_m]), y_all[tr_m])
            pf = clf_f.predict(sc_f.transform(X_full[va_m]))
            for k, g_i in enumerate(va_global_idxs):
                preds_full[g_i] = classes[int(pf[k])]

            # B. GT-crop classifier (applied to GT crops AND C: predicted crops without image gating)
            sc_g = StandardScaler().fit(X_gt[tr_m])
            clf_g = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42)
            clf_g.fit(sc_g.transform(X_gt[tr_m]), y_all[tr_m])
            pg = clf_g.predict(sc_g.transform(X_gt[va_m]))
            for k, g_i in enumerate(va_global_idxs):
                preds_gt[g_i] = classes[int(pg[k])]

            for dname in det_sources:
                X_pred = cache[f"anom_pred_{dname}"][c_idxs]
                pp = clf_g.predict(sc_g.transform(X_pred[va_m]))
                for k, g_i in enumerate(va_global_idxs):
                    preds_crop_det[dname][g_i] = classes[int(pp[k])]
                Xn_pred = cache[f"norm_pred_{dname}"][n_idxs]
                norm_votes[dname].append(clf_g.predict(sc_g.transform(Xn_pred)))

        # Mode across 5 folds for normal FPs
        for dname in det_sources:
            v_arr = np.stack(norm_votes[dname], axis=0)  # (5, n_norm)
            for j, n_i in enumerate(n_idxs):
                mode_cls = int(Counter(v_arr[:, j].tolist()).most_common(1)[0][0])
                norm_pred_det[dname][n_i] = classes[mode_cls]

        # Per-category metrics
        y_true_str = [anom_samples[i]["defect_type"] for i in c_idxs]
        per_cat_rows.append({
            "category": cat, "n_images": len(c_idxs), "n_classes": len(classes),
            "maj_macro_f1": round(float(f1_score(y_true_str, preds_maj[c_idxs], average="macro", zero_division=0)), 4),
            "full_macro_f1": round(float(f1_score(y_true_str, preds_full[c_idxs], average="macro", zero_division=0)), 4),
            "full_bal_acc": round(float(balanced_accuracy_score(y_true_str, preds_full[c_idxs])), 4),
            "gt_crop_macro_f1": round(float(f1_score(y_true_str, preds_gt[c_idxs], average="macro", zero_division=0)), 4),
            "gt_crop_bal_acc": round(float(balanced_accuracy_score(y_true_str, preds_gt[c_idxs])), 4),
            "pred_P0_macro_f1": round(float(f1_score(y_true_str, preds_crop_det["P0"][c_idxs], average="macro", zero_division=0)), 4),
            "pred_A3s42_macro_f1": round(float(f1_score(y_true_str, preds_crop_det["A3_s42"][c_idxs], average="macro", zero_division=0)), 4),
            "pred_A3s123_macro_f1": round(float(f1_score(y_true_str, preds_crop_det["A3_s123"][c_idxs], average="macro", zero_division=0)), 4),
            "pred_A3s456_macro_f1": round(float(f1_score(y_true_str, preds_crop_det["A3_s456"][c_idxs], average="macro", zero_division=0)), 4),
        })

    # 4. Save OOF predictions & compute End-to-End (D) metrics
    for idx, s in enumerate(anom_samples):
        gidx = anom_gt_indices[idx]
        oof_rows.append({
            "sample_id": s["sample_id"], "category": s["category"], "fold": s["fold"],
            "true_class": s["defect_type"], "pred_majority": preds_maj[idx],
            "pred_full_image": preds_full[idx], "pred_gt_crop": preds_gt[idx],
            "pred_crop_P0": preds_crop_det["P0"][idx],
            "det_P0_global": int(det_sources["P0"]["calibrated_decision"][gidx]),
            "det_P0_percat": int(det_sources["P0"]["anomaly_score"][gidx] >= p0_per_cat_cal[s["category"]]["threshold_95pct"]),
            "pred_crop_A3s42": preds_crop_det["A3_s42"][idx],
            "det_A3s42": int(det_sources["A3_s42"]["calibrated_decision"][gidx]),
            "pred_crop_A3s123": preds_crop_det["A3_s123"][idx],
            "det_A3s123": int(det_sources["A3_s123"]["calibrated_decision"][gidx]),
            "pred_crop_A3s456": preds_crop_det["A3_s456"][idx],
            "det_A3s456": int(det_sources["A3_s456"]["calibrated_decision"][gidx]),
        })

    # End-to-end breakdown across 1,228 eligible defective images & 455 eligible normal images
    y_true_all = np.asarray([s["defect_type"] for s in anom_samples])
    e2e_configs = [
        ("P0_global_orig", "P0", np.asarray([r["det_P0_global"] for r in oof_rows])),
        ("P0_percat_diag", "P0", np.asarray([r["det_P0_percat"] for r in oof_rows])),
        ("A3_s42_global", "A3_s42", np.asarray([r["det_A3s42"] for r in oof_rows])),
        ("A3_s123_global", "A3_s123", np.asarray([r["det_A3s123"] for r in oof_rows])),
        ("A3_s456_global", "A3_s456", np.asarray([r["det_A3s456"] for r in oof_rows])),
    ]
    for cname, dkey, det_vec in e2e_configs:
        cp = preds_crop_det[dkey]
        missed = int((det_vec == 0).sum())
        det_correct = int(((det_vec == 1) & (cp == y_true_all)).sum())
        det_wrong = int(((det_vec == 1) & (cp != y_true_all)).sum())
        assert missed + det_correct + det_wrong == len(anom_samples)
        err_rows.append({
            "detector": cname,
            "eligible_defects": len(anom_samples),
            "missed_detection": missed,
            "detected_misclassified": det_wrong,
            "detected_and_correct": det_correct,
            "end_to_end_accuracy": round(det_correct / len(anom_samples), 4),
            "cond_acc_given_detected": round(det_correct / max(1, det_correct + det_wrong), 4),
        })

        # Normal false alarms & assigned defect types
        if cname == "P0_percat_diag":
            n_det = np.asarray([int(det_sources["P0"]["anomaly_score"][gidx] >= p0_per_cat_cal[gt_cats[gidx]]["threshold_95pct"]) for gidx in norm_indices])
        else:
            n_det = np.asarray([int(det_sources[dkey]["calibrated_decision"][gidx]) for gidx in norm_indices])
        fp_idxs = np.where(n_det == 1)[0]
        assigned = Counter([f"{gt_cats[norm_indices[i]]}:{norm_pred_det[dkey][i]}" for i in fp_idxs])
        fa_assign_rows.append({
            "detector": cname,
            "eligible_normals": len(norm_indices),
            "normal_fps": int(len(fp_idxs)),
            "top_assigned_classes": json.dumps(dict(assigned.most_common(6))),
        })

    # 5. Matched crop examples (GT succeeds & P0 pred fails, and vice versa)
    gt_ok_p0_bad = [i for i in range(len(anom_samples)) if preds_gt[i] == y_true_all[i] and preds_crop_det["P0"][i] != y_true_all[i]]
    p0_ok_gt_bad = [i for i in range(len(anom_samples)) if preds_gt[i] != y_true_all[i] and preds_crop_det["P0"][i] == y_true_all[i]]
    vis_idxs = ([("GT ok / P0 fail", gt_ok_p0_bad[0])] if gt_ok_p0_bad else []) + ([("P0 ok / GT fail", p0_ok_gt_bad[0])] if p0_ok_gt_bad else [])
    if vis_idxs:
        tf_vis = PairedTransform(profile="test", image_size=224, normalize=False)
        fig, axes = plt.subplots(len(vis_idxs), 3, figsize=(9, 3 * len(vis_idxs)))
        if len(vis_idxs) == 1:
            axes = np.expand_dims(axes, axis=0)
        for r_i, (tag, idx) in enumerate(vis_idxs):
            s = anom_samples[idx]
            gidx = anom_gt_indices[idx]
            img_np = np.transpose(tf_vis(Image.open(ds_root / s["image_path"]).convert("RGB"), None)[0].numpy(), (1, 2, 0))
            axes[r_i, 0].imshow(img_np); axes[r_i, 0].set_title(f"{tag}\n{s['category']}/{s['defect_type']}", fontsize=8)
            axes[r_i, 1].imshow(gt_masks[gidx], cmap="gray"); axes[r_i, 1].set_title(f"GT Crop -> {preds_gt[idx]}", fontsize=8)
            p0m = det_sources["P0"]["anomaly_map"][gidx]
            axes[r_i, 2].imshow(p0m / max(1e-6, float(p0m.max())), cmap="hot"); axes[r_i, 2].set_title(f"P0 Crop -> {preds_crop_det['P0'][idx]}", fontsize=8)
            for c_i in range(3):
                axes[r_i, c_i].set_xticks([]); axes[r_i, c_i].set_yticks([])
        fig.tight_layout()
        fig.savefig(fig_dir / "phase4a_crop_examples.png", dpi=160)
        plt.close(fig)

    def _wcsv(p: Path, rows: List[Dict[str, Any]]) -> None:
        with p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    _wcsv(docs_dir / "oof_predictions.csv", oof_rows)
    _wcsv(docs_dir / "phase4a_per_category_results.csv", per_cat_rows)
    _wcsv(docs_dir / "phase4a_error_breakdown.csv", err_rows)
    _wcsv(docs_dir / "phase4a_false_alarm_assignments.csv", fa_assign_rows)

    headline = {
        "n_eligible_categories": len(elig_cats),
        "n_eligible_images": len(anom_samples),
        "macro_across_14_cats": {
            "majority_macro_f1": round(float(np.mean([r["maj_macro_f1"] for r in per_cat_rows])), 4),
            "A_full_image_macro_f1": round(float(np.mean([r["full_macro_f1"] for r in per_cat_rows])), 4),
            "A_full_image_bal_acc": round(float(np.mean([r["full_bal_acc"] for r in per_cat_rows])), 4),
            "B_gt_crop_macro_f1": round(float(np.mean([r["gt_crop_macro_f1"] for r in per_cat_rows])), 4),
            "B_gt_crop_bal_acc": round(float(np.mean([r["gt_crop_bal_acc"] for r in per_cat_rows])), 4),
            "C_pred_P0_macro_f1": round(float(np.mean([r["pred_P0_macro_f1"] for r in per_cat_rows])), 4),
            "C_pred_A3s42_macro_f1": round(float(np.mean([r["pred_A3s42_macro_f1"] for r in per_cat_rows])), 4),
            "C_pred_A3s123_macro_f1": round(float(np.mean([r["pred_A3s123_macro_f1"] for r in per_cat_rows])), 4),
            "C_pred_A3s456_macro_f1": round(float(np.mean([r["pred_A3s456_macro_f1"] for r in per_cat_rows])), 4),
        },
        "D_end_to_end": err_rows,
    }
    (docs_dir / "phase4a_headline_summary.json").write_text(json.dumps(headline, indent=2), encoding="utf-8")
    print("Phase 4A Headline:", json.dumps(headline, indent=2))


if __name__ == "__main__":
    main()

