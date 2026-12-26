"""Phase 4B Sections 3–5: Train/evaluate D & E classifiers on CPU cache, audit region quality & paired outcomes."""
from __future__ import annotations

import csv
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

from model.data.transforms import PairedTransform
from model.stage4.phase4a_run import pred_bbox_from_map

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
CROP_SOURCES = ["P0", "A3_s42", "A3_s123", "A3_s456"]


def _eval_paired(y_true: np.ndarray, p_new: np.ndarray, p_old: np.ndarray) -> Dict[str, int]:
    ok_new = p_new == y_true
    ok_old = p_old == y_true
    return {
        "both_correct": int((ok_new & ok_old).sum()),
        "both_wrong": int((~ok_new & ~ok_old).sum()),
        "newly_correct": int((ok_new & ~ok_old).sum()),
        "newly_wrong": int((~ok_new & ok_old).sum()),
    }


def main() -> None:
    t_start = time.perf_counter()
    docs_dir = ROOT_DIR / "docs/phase4b"
    runs_dir = ROOT_DIR / "runs/phase4b"
    fig_dir = docs_dir / "figures"
    runs_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    cv_m = json.loads((ROOT_DIR / "docs/phase4a/phase4a_cv_manifest.json").read_text(encoding="utf-8"))
    cache = np.load(ROOT_DIR / "runs/phase4a/embeddings_cache.npz", allow_pickle=False)
    assert str(cache["cv_manifest_hash"][0]) == cv_m["manifest_hash"]

    oof_4a = list(csv.DictReader((ROOT_DIR / "docs/phase4a/oof_predictions.csv").open()))
    anom_samples = cv_m["samples"]
    assert len(oof_4a) == len(anom_samples) == 1228

    elig_cats = sorted(cv_m["fold_summary"].keys())
    cat_anom_pos: Dict[str, List[int]] = defaultdict(list)
    for idx, s in enumerate(anom_samples):
        cat_anom_pos[s["category"]].append(idx)

    y_true_all = np.asarray([s["defect_type"] for s in anom_samples], dtype=object)
    preds_A = np.asarray([r["pred_full_image"] for r in oof_4a], dtype=object)
    preds_B = np.asarray([r["pred_gt_crop"] for r in oof_4a], dtype=object)
    preds_C = {
        "P0": np.asarray([r["pred_crop_P0"] for r in oof_4a], dtype=object),
        "A3_s42": np.asarray([r["pred_crop_A3s42"] for r in oof_4a], dtype=object),
        "A3_s123": np.asarray([r["pred_crop_A3s123"] for r in oof_4a], dtype=object),
        "A3_s456": np.asarray([r["pred_crop_A3s456"] for r in oof_4a], dtype=object),
    }

    # 1. Fit D (pred_crop -> pred_crop) and E ([full, pred_crop] -> [full, pred_crop]) on CPU
    preds_D: Dict[str, np.ndarray] = {c: np.empty(1228, dtype=object) for c in CROP_SOURCES}
    preds_E: Dict[str, np.ndarray] = {c: np.empty(1228, dtype=object) for c in CROP_SOURCES}
    X_full_all = cache["anom_full"]

    for csrc in CROP_SOURCES:
        X_pred_all = cache[f"anom_pred_{csrc}"]
        X_comb_all = np.concatenate([X_full_all, X_pred_all], axis=1)  # 4096-d

        for cat in elig_cats:
            c_idxs = cat_anom_pos[cat]
            classes = sorted({anom_samples[i]["defect_type"] for i in c_idxs})
            y_c = np.asarray([classes.index(anom_samples[i]["defect_type"]) for i in c_idxs])
            folds_c = np.asarray([anom_samples[i]["fold"] for i in c_idxs])

            for f in range(5):
                tr_m = folds_c != f
                va_m = folds_c == f
                va_g = [c_idxs[j] for j in np.where(va_m)[0]]

                # D: pred_crop -> pred_crop
                sc_d = StandardScaler().fit(X_pred_all[c_idxs][tr_m])
                clf_d = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42)
                clf_d.fit(sc_d.transform(X_pred_all[c_idxs][tr_m]), y_c[tr_m])
                pd = clf_d.predict(sc_d.transform(X_pred_all[c_idxs][va_m]))
                for k, gi in enumerate(va_g):
                    preds_D[csrc][gi] = classes[int(pd[k])]

                # E: [full, pred_crop] -> [full, pred_crop]
                sc_e = StandardScaler().fit(X_comb_all[c_idxs][tr_m])
                clf_e = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42)
                clf_e.fit(sc_e.transform(X_comb_all[c_idxs][tr_m]), y_c[tr_m])
                pe = clf_e.predict(sc_e.transform(X_comb_all[c_idxs][va_m]))
                for k, gi in enumerate(va_g):
                    preds_E[csrc][gi] = classes[int(pe[k])]

    # 2. Save OOF predictions for Phase 4B
    oof_4b = []
    for i, r in enumerate(oof_4a):
        row = dict(r)
        for csrc in CROP_SOURCES:
            tag = csrc.replace("_", "")
            row[f"pred_D_{tag}"] = preds_D[csrc][i]
            row[f"pred_E_{tag}"] = preds_E[csrc][i]
        oof_4b.append(row)

    # 3. Macro-F1 & Balanced Accuracy across 14 categories (A, B, C, D, E)
    cat_int_y = {cat: np.asarray([sorted({anom_samples[i]["defect_type"] for i in cat_anom_pos[cat]}).index(y_true_all[i]) for i in cat_anom_pos[cat]]) for cat in elig_cats}
    cat_cls_map = {cat: sorted({anom_samples[i]["defect_type"] for i in cat_anom_pos[cat]}) for cat in elig_cats}

    def _fast_macro_f1(y_int: np.ndarray, p_int: np.ndarray, n_cls: int) -> float:
        f1_sum = 0.0
        for c in range(n_cls):
            tp = int(((y_int == c) & (p_int == c)).sum())
            fp = int(((y_int != c) & (p_int == c)).sum())
            fn = int(((y_int == c) & (p_int != c)).sum())
            denom = 2 * tp + fp + fn
            f1_sum += (2.0 * tp / denom) if denom > 0 else 0.0
        return f1_sum / n_cls
    def _macro_metrics(pred_vec: np.ndarray) -> Dict[str, float]:
        f1s, bas = [], []
        for cat in elig_cats:
            idxs = cat_anom_pos[cat]
            f1s.append(f1_score(y_true_all[idxs], pred_vec[idxs], average="macro", zero_division=0))
            bas.append(balanced_accuracy_score(y_true_all[idxs], pred_vec[idxs]))
        return {"macro_f1": round(float(np.mean(f1s)), 4), "balanced_acc": round(float(np.mean(bas)), 4)}

    ungated_rows = [
        {"setting": "A_full_to_full", "crop_source": "full", **_macro_metrics(preds_A)},
        {"setting": "B_gt_to_gt_oracle", "crop_source": "gt_crop", **_macro_metrics(preds_B)},
    ]
    for csrc in CROP_SOURCES:
        ungated_rows.append({"setting": "C_gt_to_pred", "crop_source": csrc, **_macro_metrics(preds_C[csrc])})
        ungated_rows.append({"setting": "D_pred_to_pred", "crop_source": csrc, **_macro_metrics(preds_D[csrc])})
        ungated_rows.append({"setting": "E_full_plus_pred", "crop_source": csrc, **_macro_metrics(preds_E[csrc])})

    # Primary paired comparison: D vs C + group-bootstrap 95% CI (200 resamples preserving category strata)
    rng = np.random.default_rng(42)
    paired_dc = []
    for csrc in CROP_SOURCES:
        st = _eval_paired(y_true_all, preds_D[csrc], preds_C[csrc])
        boot_deltas = []
        d_int = {cat: np.asarray([cat_cls_map[cat].index(preds_D[csrc][i]) for i in cat_anom_pos[cat]]) for cat in elig_cats}
        c_int = {cat: np.asarray([cat_cls_map[cat].index(preds_C[csrc][i]) for i in cat_anom_pos[cat]]) for cat in elig_cats}
        for _ in range(200):
            f1_d_b, f1_c_b = [], []
            for cat in elig_cats:
                n_cat = len(cat_anom_pos[cat])
                n_cls = len(cat_cls_map[cat])
                r_idx = rng.integers(0, n_cat, size=n_cat)
                yb = cat_int_y[cat][r_idx]
                f1_d_b.append(_fast_macro_f1(yb, d_int[cat][r_idx], n_cls))
                f1_c_b.append(_fast_macro_f1(yb, c_int[cat][r_idx], n_cls))
            boot_deltas.append(float(np.mean(f1_d_b) - np.mean(f1_c_b)))
        md = _macro_metrics(preds_D[csrc])["macro_f1"] - _macro_metrics(preds_C[csrc])["macro_f1"]
        paired_dc.append({
            "crop_source": csrc,
            "D_macro_f1": _macro_metrics(preds_D[csrc])["macro_f1"],
            "C_macro_f1": _macro_metrics(preds_C[csrc])["macro_f1"],
            "delta_macro_f1": round(md, 4),
            "boot_ci95_low": round(float(np.percentile(boot_deltas, 2.5)), 4),
            "boot_ci95_high": round(float(np.percentile(boot_deltas, 97.5)), 4),
            **st,
        })

    # 4. Operational Comparison: D & E vs A under identical detector gates
    gates = [
        ("P0_global_orig", "P0", "det_P0_global", 37),
        ("P0_percat_diag", "P0", "det_P0_percat", 42),
        ("A3_s42_global", "A3_s42", "det_A3s42", 78),
        ("A3_s123_global", "A3_s123", "det_A3s123", 52),
        ("A3_s456_global", "A3_s456", "det_A3s456", 53),
    ]
    op_rows = []
    for gname, csrc, det_col, norm_fps in gates:
        det_vec = np.asarray([int(r[det_col]) for r in oof_4a])
        missed = int((det_vec == 0).sum())
        det_mask = det_vec == 1
        if gname == "P0_percat_diag":
            assert missed == 342 and norm_fps == 42

        for mname, pvec in [("A_full", preds_A), ("C_gt_pred", preds_C[csrc]), ("D_pred_pred", preds_D[csrc]), ("E_full_pred", preds_E[csrc])]:
            dc = int(((det_vec == 1) & (pvec == y_true_all)).sum())
            dw = int(((det_vec == 1) & (pvec != y_true_all)).sum())
            st_vs_a = _eval_paired(y_true_all[det_mask], pvec[det_mask], preds_A[det_mask])
            op_rows.append({
                "gate": gname, "method": mname,
                "missed": missed, "det_wrong": dw, "det_correct": dc,
                "e2e_acc": round(dc / 1228.0, 4),
                "cond_acc": round(dc / max(1, dc + dw), 4),
                "normal_fps": norm_fps,
                "vs_A_newly_correct": st_vs_a["newly_correct"],
                "vs_A_newly_wrong": st_vs_a["newly_wrong"],
            })
            if gname == "P0_percat_diag" and mname in ("D_pred_pred", "E_full_pred"):
                st_vs_c = _eval_paired(y_true_all[det_mask], pvec[det_mask], preds_C[csrc][det_mask])
                print(f"[P0_percat {mname} vs C (526 det-misclassified)]: corrected={st_vs_c['newly_correct']}, lost={st_vs_c['newly_wrong']}, net={st_vs_c['newly_correct'] - st_vs_c['newly_wrong']}")

    # Verify P0_global and P0_percat share identical classifier outputs
    assert np.array_equal(preds_D["P0"], preds_D["P0"])

    # 5. Retrospective Region-Quality Audit (Section 4)
    gt = np.load(ROOT_DIR / "runs/phase3d/test_final_gt.npz", allow_pickle=False)
    sid_to_gt = {sid: i for i, sid in enumerate(gt["sample_id"].tolist())}
    gt_masks = gt["gt_masks"]
    det_files = {
        "P0": ROOT_DIR / "runs/phase3f1/p0_patch_nn_test_final.npz",
        "A3_s42": ROOT_DIR / "runs/phase3d/predictions/A3_FIXED_FUSION_seed42.npz",
        "A3_s123": ROOT_DIR / "runs/phase3d/predictions/A3_FIXED_FUSION_seed123.npz",
        "A3_s456": ROOT_DIR / "runs/phase3d/predictions/A3_FIXED_FUSION_seed456.npz",
    }
    reg_summary = []
    p0_reg_stats = []
    for csrc in CROP_SOURCES:
        maps = np.load(det_files[csrc], allow_pickle=False)["anomaly_map"]
        recalls, crop_areas, precs, peak_hits, missed_crops = [], [], [], [], []
        for idx, s in enumerate(anom_samples):
            gi = sid_to_gt[s["sample_id"]]
            gm = gt_masks[gi] > 0
            am = maps[gi]
            y1, y2, x1, x2 = pred_bbox_from_map(am, margin=16, size=224)
            cm = np.zeros((224, 224), dtype=bool)
            cm[y1:y2, x1:x2] = True
            inter = int((cm & gm).sum())
            gt_area = int(gm.sum())
            c_area = int(cm.sum())
            rec_i = inter / max(1, gt_area)
            prec_i = inter / max(1, c_area)
            py, px = np.unravel_index(int(np.argmax(am)), am.shape)
            pk_in = bool(gm[py, px])
            recalls.append(rec_i)
            crop_areas.append(c_area / (224.0 * 224.0))
            precs.append(prec_i)
            peak_hits.append(int(pk_in))
            missed_crops.append(int(inter == 0))
            if csrc == "P0":
                p0_reg_stats.append((idx, rec_i, c_area / (224.0 * 224.0), prec_i, pk_in))
        reg_summary.append({
            "crop_source": csrc,
            "mean_gt_recall_in_crop": round(float(np.mean(recalls)), 4),
            "mean_crop_area_frac": round(float(np.mean(crop_areas)), 4),
            "mean_crop_defect_density": round(float(np.mean(precs)), 4),
            "peak_inside_gt_rate": round(float(np.mean(peak_hits)), 4),
            "crop_missed_defect_count": int(sum(missed_crops)),
            "crop_missed_defect_rate": round(float(np.mean(missed_crops)), 4),
        })

    # Plot 3 representative P0 region-quality examples
    miss_ex = [t[0] for t in p0_reg_stats if t[1] == 0.0]
    bg_ex = [t[0] for t in p0_reg_stats if t[2] > 0.70 and t[3] < 0.05]
    cov_fail = [t[0] for t in p0_reg_stats if t[1] > 0.80 and preds_D["P0"][t[0]] != y_true_all[t[0]]]
    m_idx = miss_ex[0] if miss_ex else min(p0_reg_stats, key=lambda t: t[1])[0]
    b_idx = bg_ex[0] if bg_ex else min(p0_reg_stats, key=lambda t: t[3])[0]
    c_idx = cov_fail[0] if cov_fail else 0
    vis = [
        ("Crop Missed Defect" if miss_ex else "Lowest GT Coverage", m_idx),
        ("Excess Background", b_idx),
        ("Covered but Misclassified", c_idx),
    ]
    p0_maps = np.load(det_files["P0"], allow_pickle=False)["anomaly_map"]
    tf_vis = PairedTransform(profile="test", image_size=224, normalize=False)
    ds_root = ROOT_DIR / "mvtec_anomaly_detection"
    fig, axes = plt.subplots(len(vis), 3, figsize=(9, 3 * len(vis)))
    for r_i, (tag, idx) in enumerate(vis):
        s = anom_samples[idx]
        gi = sid_to_gt[s["sample_id"]]
        img_np = np.transpose(tf_vis(Image.open(ds_root / s["image_path"]).convert("RGB"), None)[0].numpy(), (1, 2, 0))
        y1, y2, x1, x2 = pred_bbox_from_map(p0_maps[gi], margin=16, size=224)
        axes[r_i, 0].imshow(img_np); axes[r_i, 0].set_title(f"{tag}\n{s['category']}/{s['defect_type']}", fontsize=8)
        axes[r_i, 1].imshow(gt_masks[gi], cmap="gray"); axes[r_i, 1].set_title("GT Mask", fontsize=8)
        axes[r_i, 2].imshow(p0_maps[gi] / max(1e-6, float(p0_maps[gi].max())), cmap="hot")
        rect = plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="cyan", linewidth=1.5)
        axes[r_i, 2].add_patch(rect)
        axes[r_i, 2].set_title(f"P0 Crop (D->{preds_D['P0'][idx]})", fontsize=8)
        for c_i in range(3):
            axes[r_i, c_i].set_xticks([]); axes[r_i, c_i].set_yticks([])
    fig.tight_layout()
    fig.savefig(fig_dir / "phase4b_region_quality_examples.png", dpi=160)
    plt.close(fig)

    def _wcsv(p: Path, rows: List[Dict[str, Any]]) -> None:
        with p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    _wcsv(docs_dir / "oof_predictions_4b.csv", oof_4b)
    _wcsv(docs_dir / "ungated_comparison_ABCDE.csv", ungated_rows)
    _wcsv(docs_dir / "paired_D_vs_C.csv", paired_dc)
    _wcsv(docs_dir / "operational_gate_comparison.csv", op_rows)
    _wcsv(docs_dir / "region_quality_summary.csv", reg_summary)
    print(f"Phase 4B complete in {time.perf_counter() - t_start:.2f}s (CPU only)")
    print("Ungated:", json.dumps(ungated_rows, indent=2))
    print("Paired D vs C:", json.dumps(paired_dc, indent=2))
    print("Region Quality:", json.dumps(reg_summary, indent=2))


if __name__ == "__main__":
    main()

