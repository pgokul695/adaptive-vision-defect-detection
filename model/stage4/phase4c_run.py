"""Phase 4C Runner: Profile, extract F & G embeddings, fit 5-fold classifiers, evaluate & audit coverage."""
from __future__ import annotations

import csv
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

from model.data.transforms import PairedTransform
from model.stage4.phase4a_run import crop_and_resize_tensor, extract_embeddings
from model.stage4.phase4c_window import anomaly_guided_window_112, center_window_112

ROOT_DIR = Path(__file__).resolve().parent.parent.parent


def _fast_macro_f1(y_int: np.ndarray, p_int: np.ndarray, n_cls: int) -> float:
    f1_sum = 0.0
    for c in range(n_cls):
        tp = int(((y_int == c) & (p_int == c)).sum())
        fp = int(((y_int != c) & (p_int == c)).sum())
        fn = int(((y_int == c) & (p_int != c)).sum())
        denom = 2 * tp + fp + fn
        f1_sum += (2.0 * tp / denom) if denom > 0 else 0.0
    return f1_sum / n_cls


def _paired_counts(y_true: np.ndarray, p1: np.ndarray, p2: np.ndarray, mask: np.ndarray) -> Dict[str, int]:
    ok1 = p1[mask] == y_true[mask]
    ok2 = p2[mask] == y_true[mask]
    return {
        "both_correct": int((ok1 & ok2).sum()),
        "only_first_correct": int((ok1 & ~ok2).sum()),
        "only_second_correct": int((~ok1 & ok2).sum()),
        "both_wrong": int((~ok1 & ~ok2).sum()),
    }


def main() -> None:
    t0_all = time.perf_counter()
    docs_dir = ROOT_DIR / "docs/phase4c"
    runs_dir = ROOT_DIR / "runs/phase4c"
    fig_dir = docs_dir / "figures"
    runs_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    proto_lock = json.loads((docs_dir / "phase4c_protocol_lock.json").read_text(encoding="utf-8"))
    cv_m = json.loads((ROOT_DIR / "docs/phase4a/phase4a_cv_manifest.json").read_text(encoding="utf-8"))
    oof_4b = list(csv.DictReader((ROOT_DIR / "docs/phase4b/oof_predictions_4b.csv").open()))
    anom_samples = cv_m["samples"]
    assert len(anom_samples) == len(oof_4b) == 1228

    p1_manifest = json.loads((ROOT_DIR / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    p1_by_sid = {s["sample_id"]: s for s in p1_manifest["samples"]}
    ds_root = ROOT_DIR / "mvtec_anomaly_detection"

    gt = np.load(ROOT_DIR / "runs/phase3d/test_final_gt.npz", allow_pickle=False)
    gt_sids = gt["sample_id"].tolist()
    sid_to_gt = {sid: i for i, sid in enumerate(gt_sids)}
    gt_masks = gt["gt_masks"]
    gt_cats = gt["category"].astype(str)
    gt_lbls = gt["label"].astype(np.int32)

    p0_npz = np.load(ROOT_DIR / "runs/phase3f1/p0_patch_nn_test_final.npz", allow_pickle=False)
    assert p0_npz["sample_id"].tolist() == gt_sids
    p0_maps = p0_npz["anomaly_map"]

    elig_cats = sorted(cv_m["fold_summary"].keys())
    elig_set = set(elig_cats)
    anom_gt_idxs = [sid_to_gt[s["sample_id"]] for s in anom_samples]
    norm_gt_idxs = [i for i in range(len(gt_sids)) if gt_lbls[i] == 0 and gt_cats[i] in elig_set]
    assert len(norm_gt_idxs) == 455

    # 1. Compute F (fixed center) and G (P0 summed-area 112x112) windows deterministically
    f_box = center_window_112(224, 112)
    g_anom_boxes = [anomaly_guided_window_112(p0_maps[gi], 112) for gi in anom_gt_idxs]
    g_norm_boxes = [anomaly_guided_window_112(p0_maps[gi], 112) for gi in norm_gt_idxs]

    # 2. Profile & extract F & G embeddings on GTX 1650
    cache_path = runs_dir / "embeddings_fg_cache.npz"
    if cache_path.exists():
        cache = np.load(cache_path, allow_pickle=False)
        if str(cache["protocol_sha256"][0]) == proto_lock["sha256"]:
            print("Loaded verified embeddings_fg_cache.npz")
        else:
            cache = None
    else:
        cache = None

    if cache is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        backbone = timm.create_model("resnet50", pretrained=True, num_classes=0).to(device)
        backbone.eval()
        tf = PairedTransform(profile="test", image_size=224)

        anom_full_t = [tf(Image.open(ds_root / s["image_path"]).convert("RGB"), None)[0] for s in anom_samples]
        norm_full_t = [tf(Image.open(ds_root / p1_by_sid[gt_sids[i]]["image_path"]).convert("RGB"), None)[0] for i in norm_gt_idxs]

        tp0 = time.perf_counter()
        _ = extract_embeddings(backbone, anom_full_t[:100], device, batch_size=32)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        prof_s = time.perf_counter() - tp0
        tot_crops = (len(anom_full_t) + len(norm_full_t)) * 2
        proj_min = (prof_s / 100.0) * tot_crops / 60.0
        print(f"GPU Profile: {prof_s:.2f}s / 100 crops -> projected {proj_min:.2f} min for {tot_crops} crops (cap 15 min)")
        assert proj_min < 12.0

        t_ext0 = time.perf_counter()
        anom_F_crops = [crop_and_resize_tensor(anom_full_t[k], f_box) for k in range(len(anom_samples))]
        anom_G_crops = [crop_and_resize_tensor(anom_full_t[k], g_anom_boxes[k]) for k in range(len(anom_samples))]
        norm_F_crops = [crop_and_resize_tensor(norm_full_t[k], f_box) for k in range(len(norm_gt_idxs))]
        norm_G_crops = [crop_and_resize_tensor(norm_full_t[k], g_norm_boxes[k]) for k in range(len(norm_gt_idxs))]

        emb_F_anom = extract_embeddings(backbone, anom_F_crops, device)
        emb_G_anom = extract_embeddings(backbone, anom_G_crops, device)
        emb_F_norm = extract_embeddings(backbone, norm_F_crops, device)
        emb_G_norm = extract_embeddings(backbone, norm_G_crops, device)
        gpu_ext_sec = time.perf_counter() - t_ext0
        print(f"Extracted 3,366 F/G embeddings in {gpu_ext_sec:.2f}s")

        np.savez_compressed(
            cache_path,
            protocol_sha256=np.asarray([proto_lock["sha256"]]),
            cv_manifest_hash=np.asarray([cv_m["manifest_hash"]]),
            g_anom_boxes=np.asarray(g_anom_boxes, dtype=np.int32),
            g_norm_boxes=np.asarray(g_norm_boxes, dtype=np.int32),
            anom_F=emb_F_anom, anom_G=emb_G_anom,
            norm_F=emb_F_norm, norm_G=emb_G_norm,
        )
        cache = np.load(cache_path, allow_pickle=False)

    # 3. Fit F and G 5-fold classifiers per category (CPU)
    cat_anom_pos: Dict[str, List[int]] = defaultdict(list)
    for i, s in enumerate(anom_samples):
        cat_anom_pos[s["category"]].append(i)
    cat_norm_pos: Dict[str, List[int]] = defaultdict(list)
    for i, gi in enumerate(norm_gt_idxs):
        cat_norm_pos[gt_cats[gi]].append(i)

    y_true_all = np.asarray([s["defect_type"] for s in anom_samples], dtype=object)
    preds_A = np.asarray([r["pred_full_image"] for r in oof_4b], dtype=object)
    preds_F = np.empty(1228, dtype=object)
    preds_G = np.empty(1228, dtype=object)
    norm_F_cls = np.empty(455, dtype=object)
    norm_G_cls = np.empty(455, dtype=object)

    for cat in elig_cats:
        c_idxs = cat_anom_pos[cat]
        n_idxs = cat_norm_pos[cat]
        classes = sorted({anom_samples[i]["defect_type"] for i in c_idxs})
        y_c = np.asarray([classes.index(anom_samples[i]["defect_type"]) for i in c_idxs])
        folds_c = np.asarray([anom_samples[i]["fold"] for i in c_idxs])

        XF = cache["anom_F"][c_idxs]
        XG = cache["anom_G"][c_idxs]
        votes_F, votes_G = [], []

        for f in range(5):
            tr_m = folds_c != f
            va_m = folds_c == f
            va_g = [c_idxs[j] for j in np.where(va_m)[0]]

            sc_f = StandardScaler().fit(XF[tr_m])
            clf_f = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42)
            clf_f.fit(sc_f.transform(XF[tr_m]), y_c[tr_m])
            pf = clf_f.predict(sc_f.transform(XF[va_m]))
            for k, gi in enumerate(va_g):
                preds_F[gi] = classes[int(pf[k])]
            votes_F.append(clf_f.predict(sc_f.transform(cache["norm_F"][n_idxs])))

            sc_g = StandardScaler().fit(XG[tr_m])
            clf_g = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42)
            clf_g.fit(sc_g.transform(XG[tr_m]), y_c[tr_m])
            pg = clf_g.predict(sc_g.transform(XG[va_m]))
            for k, gi in enumerate(va_g):
                preds_G[gi] = classes[int(pg[k])]
            votes_G.append(clf_g.predict(sc_g.transform(cache["norm_G"][n_idxs])))

        vf_arr = np.stack(votes_F, axis=0)
        vg_arr = np.stack(votes_G, axis=0)
        for j, ni in enumerate(n_idxs):
            norm_F_cls[ni] = classes[int(Counter(vf_arr[:, j].tolist()).most_common(1)[0][0])]
            norm_G_cls[ni] = classes[int(Counter(vg_arr[:, j].tolist()).most_common(1)[0][0])]

    # 4. Evaluate A, F, G (ungated + P0_percat_diag primary + P0_global_orig sensitivity)
    def _ungated(pvec: np.ndarray) -> Dict[str, float]:
        f1s, bas = [], []
        for cat in elig_cats:
            idxs = cat_anom_pos[cat]
            f1s.append(f1_score(y_true_all[idxs], pvec[idxs], average="macro", zero_division=0))
            bas.append(balanced_accuracy_score(y_true_all[idxs], pvec[idxs]))
        return {"macro_f1": round(float(np.mean(f1s)), 4), "balanced_acc": round(float(np.mean(bas)), 4)}

    gate_percat = np.asarray([int(r["det_P0_percat"]) for r in oof_4b])
    gate_global = np.asarray([int(r["det_P0_global"]) for r in oof_4b])
    assert int((gate_percat == 0).sum()) == 342 and int((gate_percat == 1).sum()) == 886

    summary_rows = []
    for gname, gvec, nfps in [("P0_percat_diag", gate_percat, 42), ("P0_global_orig", gate_global, 37)]:
        missed = int((gvec == 0).sum())
        for mname, pvec in [("A_full", preds_A), ("F_center_112", preds_F), ("G_anom_112", preds_G)]:
            dc = int(((gvec == 1) & (pvec == y_true_all)).sum())
            dw = int(((gvec == 1) & (pvec != y_true_all)).sum())
            ug = _ungated(pvec)
            summary_rows.append({
                "gate": gname, "method": mname,
                "missed": missed, "det_wrong": dw, "det_correct": dc,
                "e2e_acc": round(dc / 1228.0, 4),
                "cond_acc": round(dc / max(1, dc + dw), 4),
                "ungated_macro_f1": ug["macro_f1"],
                "ungated_bal_acc": ug["balanced_acc"],
                "normal_fps": nfps,
            })

    # Paired comparisons + integer group-bootstrap 95% CI on P0_percat_diag & ungated
    rng = np.random.default_rng(42)
    cat_cls_map = {cat: sorted({anom_samples[i]["defect_type"] for i in cat_anom_pos[cat]}) for cat in elig_cats}
    cat_int_y = {cat: np.asarray([cat_cls_map[cat].index(y_true_all[i]) for i in cat_anom_pos[cat]]) for cat in elig_cats}

    paired_out = {}
    for pname, p1, p2 in [("G_vs_A", preds_G, preds_A), ("G_vs_F", preds_G, preds_F)]:
        st_886 = _paired_counts(y_true_all, p1, p2, gate_percat == 1)
        st_all = _paired_counts(y_true_all, p1, p2, np.ones(1228, dtype=bool))
        p1_int = {cat: np.asarray([cat_cls_map[cat].index(p1[i]) for i in cat_anom_pos[cat]]) for cat in elig_cats}
        p2_int = {cat: np.asarray([cat_cls_map[cat].index(p2[i]) for i in cat_anom_pos[cat]]) for cat in elig_cats}
        boot_f1, boot_e2e = [], []
        for _ in range(200):
            f1_d, e2e_d = [], []
            for cat in elig_cats:
                n_cat = len(cat_anom_pos[cat])
                n_cls = len(cat_cls_map[cat])
                ri = rng.integers(0, n_cat, size=n_cat)
                yb = cat_int_y[cat][ri]
                f1_d.append(_fast_macro_f1(yb, p1_int[cat][ri], n_cls) - _fast_macro_f1(yb, p2_int[cat][ri], n_cls))
                gc = gate_percat[cat_anom_pos[cat]][ri]
                e2e_d.append(int(((gc == 1) & (p1_int[cat][ri] == yb)).sum()) - int(((gc == 1) & (p2_int[cat][ri] == yb)).sum()))
            boot_f1.append(float(np.mean(f1_d)))
            boot_e2e.append(int(np.sum(e2e_d)))
        paired_out[pname] = {
            "gated_886": st_886, "ungated_1228": st_all,
            "ungated_macro_f1_delta": round(_ungated(p1)["macro_f1"] - _ungated(p2)["macro_f1"], 4),
            "boot_macro_f1_ci95": [round(float(np.percentile(boot_f1, 2.5)), 4), round(float(np.percentile(boot_f1, 97.5)), 4)],
            "boot_e2e_count_ci95": [round(float(np.percentile(boot_e2e, 2.5)), 1), round(float(np.percentile(boot_e2e, 97.5)), 1)],
        }

    # Per-category table
    per_cat_rows = []
    for cat in elig_cats:
        idxs = cat_anom_pos[cat]
        gc = gate_percat[idxs]
        per_cat_rows.append({
            "category": cat, "n_images": len(idxs), "n_detected": int((gc == 1).sum()),
            "A_e2e_ok": int(((gc == 1) & (preds_A[idxs] == y_true_all[idxs])).sum()),
            "F_e2e_ok": int(((gc == 1) & (preds_F[idxs] == y_true_all[idxs])).sum()),
            "G_e2e_ok": int(((gc == 1) & (preds_G[idxs] == y_true_all[idxs])).sum()),
            "A_macro_f1": round(float(f1_score(y_true_all[idxs], preds_A[idxs], average="macro", zero_division=0)), 4),
            "F_macro_f1": round(float(f1_score(y_true_all[idxs], preds_F[idxs], average="macro", zero_division=0)), 4),
            "G_macro_f1": round(float(f1_score(y_true_all[idxs], preds_G[idxs], average="macro", zero_division=0)), 4),
        })

    # 5. Retrospective mask coverage audit (F vs G)
    cov_rows = []
    for mname, boxes in [("F_center_112", [f_box] * 1228), ("G_anom_112", g_anom_boxes)]:
        recs, dens, misses, large_def = [], [], [], []
        for idx in range(1228):
            gm = gt_masks[anom_gt_idxs[idx]] > 0
            y1, y2, x1, x2 = boxes[idx]
            cm = np.zeros((224, 224), dtype=bool); cm[y1:y2, x1:x2] = True
            inter = int((cm & gm).sum())
            ga = int(gm.sum())
            recs.append(inter / max(1, ga))
            dens.append(inter / (112.0 * 112.0))
            misses.append(int(inter == 0))
            large_def.append(int(ga > 112 * 112))
        cov_rows.append({
            "crop": mname, "mean_gt_recall": round(float(np.mean(recs)), 4),
            "mean_defect_density": round(float(np.mean(dens)), 4),
            "complete_misses": int(sum(misses)),
            "defects_larger_than_112x112": int(sum(large_def)),
        })

    # Matched visual examples: G ok / A fail, A ok / G fail, F >= G
    g_ok_a_bad = [i for i in range(1228) if gate_percat[i] == 1 and preds_G[i] == y_true_all[i] and preds_A[i] != y_true_all[i]]
    a_ok_g_bad = [i for i in range(1228) if gate_percat[i] == 1 and preds_A[i] == y_true_all[i] and preds_G[i] != y_true_all[i]]
    f_ok_g_bad = [i for i in range(1228) if gate_percat[i] == 1 and preds_F[i] == y_true_all[i] and preds_G[i] != y_true_all[i]]
    vis = [
        ("G ok / A fail", g_ok_a_bad[0] if g_ok_a_bad else 0),
        ("A ok / G fail", a_ok_g_bad[0] if a_ok_g_bad else 1),
        ("F ok / G fail", f_ok_g_bad[0] if f_ok_g_bad else 2),
    ]
    tf_vis = PairedTransform(profile="test", image_size=224, normalize=False)
    fig, axes = plt.subplots(len(vis), 3, figsize=(9, 3 * len(vis)))
    for r_i, (tag, idx) in enumerate(vis):
        s = anom_samples[idx]; gi = anom_gt_idxs[idx]
        img_np = np.transpose(tf_vis(Image.open(ds_root / s["image_path"]).convert("RGB"), None)[0].numpy(), (1, 2, 0))
        y1, y2, x1, x2 = g_anom_boxes[idx]
        axes[r_i, 0].imshow(img_np); axes[r_i, 0].set_title(f"{tag}\n{s['category']}/{s['defect_type']}", fontsize=8)
        axes[r_i, 1].imshow(gt_masks[gi], cmap="gray"); axes[r_i, 1].set_title(f"A->{preds_A[idx]} | F->{preds_F[idx]}", fontsize=8)
        axes[r_i, 2].imshow(p0_maps[gi] / max(1e-6, float(p0_maps[gi].max())), cmap="hot")
        axes[r_i, 2].add_patch(plt.Rectangle((x1, y1), 112, 112, fill=False, edgecolor="cyan", linewidth=1.5))
        axes[r_i, 2].add_patch(plt.Rectangle((56, 56), 112, 112, fill=False, edgecolor="lime", linewidth=1.2, linestyle="--"))
        axes[r_i, 2].set_title(f"G (cyan)->{preds_G[idx]}", fontsize=8)
        for c_i in range(3):
            axes[r_i, c_i].set_xticks([]); axes[r_i, c_i].set_yticks([])
    fig.tight_layout()
    fig.savefig(fig_dir / "phase4c_examples.png", dpi=160)
    plt.close(fig)

    # Save OOF & tables
    oof_4c = []
    for i, r in enumerate(oof_4b):
        oof_4c.append({
            "sample_id": r["sample_id"], "category": r["category"], "fold": r["fold"],
            "true_class": r["true_class"], "det_P0_percat": r["det_P0_percat"], "det_P0_global": r["det_P0_global"],
            "pred_A_full": preds_A[i], "pred_F_center112": preds_F[i], "pred_G_anom112": preds_G[i],
            "g_y1": g_anom_boxes[i][0], "g_x1": g_anom_boxes[i][2],
        })

    def _wcsv(p: Path, rows: List[Dict[str, Any]]) -> None:
        with p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    _wcsv(docs_dir / "oof_predictions_4c.csv", oof_4c)
    _wcsv(docs_dir / "phase4c_summary.csv", summary_rows)
    _wcsv(docs_dir / "phase4c_per_category.csv", per_cat_rows)
    _wcsv(docs_dir / "phase4c_coverage.csv", cov_rows)
    (docs_dir / "phase4c_paired_comparisons.json").write_text(json.dumps(paired_out, indent=2), encoding="utf-8")
    print(f"Phase 4C complete in {time.perf_counter() - t0_all:.2f}s")
    print("Summary:", json.dumps(summary_rows, indent=2))
    print("Paired:", json.dumps(paired_out, indent=2))
    print("Coverage:", json.dumps(cov_rows, indent=2))


if __name__ == "__main__":
    main()
