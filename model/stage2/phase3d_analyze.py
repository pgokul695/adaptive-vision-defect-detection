"""Phase 3D Tasks 3D.4–3D.8 & 3D.10: Official metrics, paired comparisons, uncertainty, transfer & resource profiling."""
from __future__ import annotations

import csv
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
import yaml

from model.data.split_manager import SplitManager
from model.data.transforms import PairedTransform
from model.metrics import image_level_auroc, pixel_level_aupro, pixel_level_auroc
from model.stage2 import build_stage2_variant
from model.stage2.evaluator import OBJECT_CATEGORIES, TEXTURE_CATEGORIES, compute_stage2_metrics

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
ARCHES = ["A0_CNN_ONLY", "A3_FIXED_FUSION", "A4_ADAPTIVE_FUSION", "A6_FILM"]
SEEDS = [42, 123, 456]
PILOT_5 = frozenset({"bottle", "cable", "capsule", "carpet", "grid"})


def _paired_stats(a_vals: List[float], b_vals: List[float]) -> Dict[str, Any]:
    diffs = [float(a - b) for a, b in zip(a_vals, b_vals)]
    return {
        "diffs": {str(s): round(d, 6) for s, d in zip(SEEDS, diffs)},
        "mean_diff": round(float(np.mean(diffs)), 6),
        "paired_std": round(float(np.std(diffs, ddof=1)), 6),
        "median_diff": round(float(np.median(diffs)), 6),
        "min_diff": round(float(np.min(diffs)), 6),
        "max_diff": round(float(np.max(diffs)), 6),
        "wins": int(sum(1 for d in diffs if d > 0)),
        "losses": int(sum(1 for d in diffs if d < 0)),
        "ties": int(sum(1 for d in diffs if d == 0)),
    }


def _profile_resources(manifest: Dict[str, Any], spec: Dict[str, Any]) -> List[Dict[str, Any]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cat_id_map = {s["category"]: int(s["category_id"]) for s in manifest["samples"]}
    first_cid = next(iter(cat_id_map.values()))

    # Measure preprocessing overhead on 50 dummy 900x900 RGB images
    tf = PairedTransform(profile="test", image_size=224)
    dummy_pil = Image.fromarray(np.random.randint(0, 255, (900, 900, 3), dtype=np.uint8))
    t_pre = []
    for _ in range(30):
        t0 = time.perf_counter()
        _ = tf(dummy_pil, None)
        t_pre.append((time.perf_counter() - t0) * 1000.0)
    pre_ms = round(float(np.mean(t_pre)), 3)

    # Postprocessing overhead (threshold + top-k score already in model, mask binarization)
    dummy_map = np.random.rand(224, 224).astype(np.float32)
    t_post = []
    for _ in range(100):
        t0 = time.perf_counter()
        _ = (dummy_map >= 0.5).astype(np.uint8)
        t_post.append((time.perf_counter() - t0) * 1000.0)
    post_ms = round(float(np.mean(t_post)), 4)

    rows = []
    for arch in ARCHES:
        ckpt_path = ROOT_DIR / spec["output_root"] / f"{arch}_seed42" / "checkpoints" / "last.pt"
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model = build_stage2_variant(arch, category_id_map=cat_id_map, emb_dim=32, pretrained_backbones=True).to(device)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        model.eval()

        total_p = sum(p.numel() for p in model.parameters())
        train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
        ckpt_mb = round(ckpt_path.stat().st_size / (1024 * 1024), 2)

        x = torch.randn(1, 3, 224, 224, device=device)
        c = torch.tensor([first_cid], dtype=torch.long, device=device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        with torch.no_grad():
            for _ in range(15):
                _ = model(x, category_ids=c)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            lat = []
            for _ in range(80):
                t0 = time.perf_counter()
                _ = model(x, category_ids=c)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                lat.append((time.perf_counter() - t0) * 1000.0)
        peak_mb = round(float(torch.cuda.max_memory_allocated(device) / (1024 * 1024)), 2) if device.type == "cuda" else 0.0
        rows.append({
            "arch": arch,
            "total_params": int(total_p),
            "trainable_params": int(train_p),
            "ckpt_size_mb": ckpt_mb,
            "b1_mean_ms": round(float(np.mean(lat)), 3),
            "b1_std_ms": round(float(np.std(lat)), 3),
            "b1_p50_ms": round(float(np.percentile(lat, 50)), 3),
            "b1_p95_ms": round(float(np.percentile(lat, 95)), 3),
            "peak_vram_mb": peak_mb,
            "preprocess_ms": pre_ms,
            "postprocess_ms": post_ms,
        })
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return rows


def main() -> None:
    out_dir = ROOT_DIR / "docs/phase3d"
    spec = yaml.safe_load((ROOT_DIR / "docs/phase3c2/phase3c2_matrix.yaml").read_text(encoding="utf-8"))
    manifest = SplitManager.load_manifest(ROOT_DIR / spec["manifest_path"])
    calib_all = json.loads((out_dir / "calibration_artifacts.json").read_text(encoding="utf-8"))
    gt = np.load(ROOT_DIR / "runs/phase3d/test_final_gt.npz", allow_pickle=False)

    cats_arr = gt["category"].astype(str)
    defects_arr = gt["defect_type"].astype(str)
    labels_arr = gt["label"].astype(np.int32)
    gt_masks_arr = gt["gt_masks"].astype(np.uint8)
    categories = sorted(set(cats_arr.tolist()))
    nonpilot_10 = frozenset(c for c in categories if c not in PILOT_5)

    per_run_rows: List[Dict[str, Any]] = []
    per_cat_rows: List[Dict[str, Any]] = []
    per_def_rows: List[Dict[str, Any]] = []

    # Cache loaded arrays for bootstrap/paired lookups
    cat_metric_lookup: Dict[tuple, float] = {}
    run_metric_lookup: Dict[tuple, float] = {}
    loaded_preds: Dict[str, Dict[str, np.ndarray]] = {}

    for arch in ARCHES:
        for seed in SEEDS:
            run_key = f"{arch}_seed{seed}"
            npz = np.load(ROOT_DIR / "runs/phase3d/predictions" / f"{run_key}.npz", allow_pickle=False)
            scores = npz["anomaly_score"].astype(np.float32)
            maps = npz["anomaly_map"].astype(np.float32)
            decisions = npz["calibrated_decision"].astype(np.int32)
            mask_05 = npz["pred_mask_0_5"].astype(np.uint8)
            mask_cal = npz["pred_mask_calib"].astype(np.uint8)
            loaded_preds[run_key] = {"scores": scores, "decisions": decisions, "maps": maps}

            cal = calib_all["runs"][run_key]
            img_thr = float(cal["global_image_threshold"])
            pix_thr = float(cal["global_pixel_threshold"])

            # Pooled metrics
            tn, fp, fn, tp = confusion_matrix(labels_arr, decisions, labels=[0, 1]).ravel()
            pooled = compute_stage2_metrics(scores, labels_arr, maps, gt_masks_arr, img_threshold=img_thr, pix_threshold=0.5)
            inter_c = (mask_cal & gt_masks_arr).sum()
            dice_cal = float((2.0 * inter_c) / (mask_cal.sum() + gt_masks_arr.sum() + 1e-8))
            pix_fpr_05 = float(mask_05[gt_masks_arr == 0].mean())
            pix_fpr_cal = float(mask_cal[gt_masks_arr == 0].mean())

            # Per-category
            cat_metrics_this_run: Dict[str, Dict[str, Any]] = {}
            for cat in categories:
                cmask = cats_arr == cat
                cs = scores[cmask]
                cl = labels_arr[cmask]
                cm = maps[cmask]
                cg = gt_masks_arr[cmask]
                cd = decisions[cmask]
                c_tn, c_fp, c_fn, c_tp = confusion_matrix(cl, cd, labels=[0, 1]).ravel()
                m_c = compute_stage2_metrics(cs, cl, cm, cg, img_threshold=img_thr, pix_threshold=0.5)
                c_defects = sorted(set(defects_arr[cmask & (labels_arr == 1)].tolist()))
                row_c = {
                    "arch": arch,
                    "seed": seed,
                    "category": cat,
                    "group": "object" if cat in OBJECT_CATEGORIES else "texture",
                    "in_pilot5": cat in PILOT_5,
                    "num_normal": int((cl == 0).sum()),
                    "num_anomalous": int((cl == 1).sum()),
                    "num_defect_subclasses": len(c_defects),
                    "clean_normal_rejected": int(c_fp),
                    "missed_anomalies": int(c_fn),
                    "tn": int(c_tn), "fp": int(c_fp), "fn": int(c_fn), "tp": int(c_tp),
                    "balanced_accuracy": round(float(balanced_accuracy_score(cl, cd)), 4),
                    "specificity": round(float(c_tn / max(1, c_tn + c_fp)), 4),
                    **m_c,
                }
                per_cat_rows.append(row_c)
                cat_metrics_this_run[cat] = row_c
                for mk in ["pixel_aupr", "pixel_aupro_0_3", "image_auroc", "image_aupr", "dice", "fpr"]:
                    cat_metric_lookup[(arch, seed, cat, mk)] = float(row_c[mk])

                # Per-defect subclass
                for dt in c_defects:
                    dmask = cmask & (defects_arr == dt)
                    ds_scores = scores[dmask]
                    ds_dec = decisions[dmask]
                    ds_maps = maps[dmask]
                    ds_gt = gt_masks_arr[dmask]
                    dm_bin = (ds_maps >= 0.5).astype(np.uint8)
                    d_inter = (dm_bin & ds_gt).sum()
                    d_dice = float((2.0 * d_inter) / (dm_bin.sum() + ds_gt.sum() + 1e-8))
                    d_pix_ap = float(average_precision_score(ds_gt.reshape(-1), ds_maps.reshape(-1))) if ds_gt.sum() > 0 else float("nan")
                    d_aupro = float(pixel_level_aupro(ds_maps, ds_gt, max_fpr=0.3)) if ds_gt.sum() > 0 else float("nan")
                    per_def_rows.append({
                        "arch": arch,
                        "seed": seed,
                        "category": cat,
                        "defect_type": dt,
                        "num_samples": int(dmask.sum()),
                        "image_recall_calib": round(float(ds_dec.mean()), 4),
                        "image_auroc": "undefined_single_class",
                        "pixel_aupr": round(d_pix_ap, 4),
                        "pixel_aupro_0_3": round(d_aupro, 4),
                        "dice": round(d_dice, 4),
                    })

            def _agg(cat_set):
                keys = ["image_auroc", "image_aupr", "pixel_auroc", "pixel_aupr", "pixel_aupro_0_3", "dice", "iou", "fpr", "fnr", "balanced_accuracy", "image_f1"]
                return {k: round(float(np.mean([cat_metrics_this_run[c][k] for c in cat_set])), 4) for k in keys}

            m_all = _agg(categories)
            m_obj = _agg(OBJECT_CATEGORIES)
            m_tex = _agg(TEXTURE_CATEGORIES)
            m_p5 = _agg(PILOT_5)
            m_np10 = _agg(nonpilot_10)

            run_row = {
                "arch": arch,
                "seed": seed,
                "calib_img_thr": img_thr,
                "calib_pix_thr": pix_thr,
                "macro_pixel_aupr": m_all["pixel_aupr"],
                "macro_pixel_aupro_0_3": m_all["pixel_aupro_0_3"],
                "macro_pixel_auroc": m_all["pixel_auroc"],
                "macro_image_auroc": m_all["image_auroc"],
                "macro_image_aupr": m_all["image_aupr"],
                "macro_dice": m_all["dice"],
                "macro_iou": m_all["iou"],
                "macro_fpr": m_all["fpr"],
                "macro_fnr": m_all["fnr"],
                "macro_balanced_acc": m_all["balanced_accuracy"],
                "macro_image_f1": m_all["image_f1"],
                "obj_pixel_aupr": m_obj["pixel_aupr"],
                "obj_aupro_0_3": m_obj["pixel_aupro_0_3"],
                "obj_image_auroc": m_obj["image_auroc"],
                "tex_pixel_aupr": m_tex["pixel_aupr"],
                "tex_aupro_0_3": m_tex["pixel_aupro_0_3"],
                "tex_image_auroc": m_tex["image_auroc"],
                "pilot5_pixel_aupr": m_p5["pixel_aupr"],
                "nonpilot10_pixel_aupr": m_np10["pixel_aupr"],
                "pooled_pixel_aupr": pooled["pixel_aupr"],
                "pooled_image_auroc": pooled["image_auroc"],
                "pooled_dice_0_5": pooled["dice"],
                "pooled_dice_calib": round(dice_cal, 4),
                "pooled_pix_fpr_0_5": round(pix_fpr_05, 5),
                "pooled_pix_fpr_calib": round(pix_fpr_cal, 5),
                "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
                "pooled_specificity": round(float(tn / max(1, tn + fp)), 4),
                "pooled_balanced_acc": round(float(balanced_accuracy_score(labels_arr, decisions)), 4),
            }
            per_run_rows.append(run_row)
            for k, v in run_row.items():
                if isinstance(v, (int, float)):
                    run_metric_lookup[(arch, seed, k)] = float(v)
            print(f"[EVAL] {run_key}: macro_pixAP={m_all['pixel_aupr']:.4f} AUPRO={m_all['pixel_aupro_0_3']:.4f} imgAUROC={m_all['image_auroc']:.4f} FPR={m_all['fpr']:.4f}")

    # Save CSVs
    def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    _write_csv(out_dir / "final_per_run_results.csv", per_run_rows)
    _write_csv(out_dir / "final_per_category_results.csv", per_cat_rows)
    _write_csv(out_dir / "final_per_defect_results.csv", per_def_rows)

    # Architecture summary
    sum_rows = []
    sum_metrics = [
        "macro_pixel_aupr", "macro_pixel_aupro_0_3", "macro_pixel_auroc",
        "macro_image_auroc", "macro_image_aupr", "macro_dice", "macro_iou",
        "macro_fpr", "macro_fnr", "macro_balanced_acc",
        "obj_pixel_aupr", "tex_pixel_aupr", "pilot5_pixel_aupr", "nonpilot10_pixel_aupr",
    ]
    for arch in ARCHES:
        r = {"arch": arch}
        for mk in sum_metrics:
            vals = [run_metric_lookup[(arch, s, mk)] for s in SEEDS]
            r[f"{mk}_mean"] = round(float(np.mean(vals)), 4)
            r[f"{mk}_std"] = round(float(np.std(vals, ddof=1)), 4)
        sum_rows.append(r)
    _write_csv(out_dir / "final_architecture_summary.csv", sum_rows)

    # Paired comparisons
    pairs = [
        ("A4_vs_A3", "A4_ADAPTIVE_FUSION", "A3_FIXED_FUSION"),
        ("A6_vs_A4", "A6_FILM", "A4_ADAPTIVE_FUSION"),
        ("A4_vs_A0", "A4_ADAPTIVE_FUSION", "A0_CNN_ONLY"),
        ("A3_vs_A0", "A3_FIXED_FUSION", "A0_CNN_ONLY"),
    ]
    comp_metrics = [
        "macro_pixel_aupr", "macro_pixel_aupro_0_3", "macro_image_auroc",
        "macro_image_aupr", "macro_dice", "macro_fpr",
        "obj_pixel_aupr", "tex_pixel_aupr", "pilot5_pixel_aupr", "nonpilot10_pixel_aupr",
    ]
    paired_csv_rows = []
    uncertainty: Dict[str, Any] = {"paired_comparisons": {}, "bootstrap_image_level_seed42": {}}
    for pname, a_arch, b_arch in pairs:
        uncertainty["paired_comparisons"][pname] = {}
        for mk in comp_metrics:
            av = [run_metric_lookup[(a_arch, s, mk)] for s in SEEDS]
            bv = [run_metric_lookup[(b_arch, s, mk)] for s in SEEDS]
            st = _paired_stats(av, bv)

            # Category-level mean diff
            cat_diffs = [
                np.mean([cat_metric_lookup[(a_arch, s, c, mk.replace("macro_", "").replace("obj_", "").replace("tex_", "").replace("pilot5_", "").replace("nonpilot10_", ""))] -
                         cat_metric_lookup[(b_arch, s, c, mk.replace("macro_", "").replace("obj_", "").replace("tex_", "").replace("pilot5_", "").replace("nonpilot10_", ""))]
                         for s in SEEDS])
                if mk.replace("macro_", "") in ("pixel_aupr", "pixel_aupro_0_3", "image_auroc", "image_aupr", "dice", "fpr")
                else 0.0
                for c in categories
            ]
            cats_improved = int(sum(1 for d in cat_diffs if d > 1e-9))
            cats_worsened = int(sum(1 for d in cat_diffs if d < -1e-9))

            # LOSO & LOCO on macro_pixel_aupr
            loso = [round(float(np.mean([av[i] - bv[i] for i in range(3) if i != j])), 6) for j in range(3)]
            loco = []
            if mk == "macro_pixel_aupr":
                for c_drop in categories:
                    rem = [c for c in categories if c != c_drop]
                    d_rem = np.mean([
                        np.mean([cat_metric_lookup[(a_arch, s, c, "pixel_aupr")] - cat_metric_lookup[(b_arch, s, c, "pixel_aupr")] for c in rem])
                        for s in SEEDS
                    ])
                    loco.append(float(d_rem))

            paired_csv_rows.append({
                "comparison": pname,
                "metric": mk,
                "diff_s42": st["diffs"]["42"],
                "diff_s123": st["diffs"]["123"],
                "diff_s456": st["diffs"]["456"],
                "mean_diff": st["mean_diff"],
                "paired_std": st["paired_std"],
                "median_diff": st["median_diff"],
                "min_diff": st["min_diff"],
                "max_diff": st["max_diff"],
                "wins": st["wins"],
                "losses": st["losses"],
                "ties": st["ties"],
                "cats_improved": cats_improved,
                "cats_worsened": cats_worsened,
                "loso_min": min(loso),
                "loso_max": max(loso),
                "loco_min": round(min(loco), 6) if loco else "",
                "loco_max": round(max(loco), 6) if loco else "",
            })
            uncertainty["paired_comparisons"][pname][mk] = {
                **st,
                "cats_improved": cats_improved,
                "cats_worsened": cats_worsened,
                "loso_range": [min(loso), max(loso)],
                "loco_range": [round(min(loco), 6), round(max(loco), 6)] if loco else None,
            }
    _write_csv(out_dir / "paired_architecture_comparisons.csv", paired_csv_rows)

    # Stratified image-level bootstrap (200 resamples, preserving category strata) on seed 42 for image_auroc & image_ap
    rng = np.random.default_rng(42)
    cat_indices = {c: np.where(cats_arr == c)[0] for c in categories}
    boot_diffs: Dict[str, List[float]] = {f"{p[0]}_{m}": [] for p in pairs for m in ["macro_image_auroc", "macro_image_ap"]}
    for _ in range(200):
        idx_boot = np.concatenate([rng.choice(cat_indices[c], size=len(cat_indices[c]), replace=True) for c in categories])
        b_cats = cats_arr[idx_boot]
        b_lbls = labels_arr[idx_boot]
        for pname, a_arch, b_arch in pairs:
            sa = loaded_preds[f"{a_arch}_seed42"]["scores"][idx_boot]
            sb = loaded_preds[f"{b_arch}_seed42"]["scores"][idx_boot]
            au_a, au_b, ap_a, ap_b = [], [], [], []
            for c in categories:
                cm = b_cats == c
                if len(np.unique(b_lbls[cm])) < 2:
                    continue
                au_a.append(roc_auc_score(b_lbls[cm], sa[cm]))
                au_b.append(roc_auc_score(b_lbls[cm], sb[cm]))
                ap_a.append(average_precision_score(b_lbls[cm], sa[cm]))
                ap_b.append(average_precision_score(b_lbls[cm], sb[cm]))
            boot_diffs[f"{pname}_macro_image_auroc"].append(float(np.mean(au_a) - np.mean(au_b)))
            boot_diffs[f"{pname}_macro_image_ap"].append(float(np.mean(ap_a) - np.mean(ap_b)))

    for k, vals in boot_diffs.items():
        uncertainty["bootstrap_image_level_seed42"][k] = {
            "mean": round(float(np.mean(vals)), 5),
            "ci95_low": round(float(np.percentile(vals, 2.5)), 5),
            "ci95_high": round(float(np.percentile(vals, 97.5)), 5),
        }
    (out_dir / "statistical_uncertainty.json").write_text(json.dumps(uncertainty, indent=2), encoding="utf-8")

    # Synthetic-to-real transfer markdown
    dev_rows = list(csv.DictReader((ROOT_DIR / "docs/phase3c2/phase3c2_per_run_results.csv").open()))
    dev_suites = torch.load(ROOT_DIR / "runs/phase3c2/full_15cat_val_suites.pt", map_location="cpu", weights_only=False)
    v1_prev = float(torch.cat([m.reshape(-1) for m in dev_suites["V1"]["masks"]]).float().mean())
    v2_prev = float(torch.cat([m.reshape(-1) for m in dev_suites["V2"]["masks"]]).float().mean())
    real_prev = float(gt_masks_arr.mean())

    lines = [
        "# Synthetic-to-Real Anomaly Transfer Analysis (Phase 3D)",
        "",
        "## 1. Positive-Pixel Prevalence Comparison",
        f"- **V1 Synthetic Dev Suite**: `{v1_prev:.4%}` anomalous pixels",
        f"- **V2 Synthetic Dev Suite**: `{v2_prev:.4%}` anomalous pixels",
        f"- **Official Real `test_final` (1,725 images)**: `{real_prev:.4%}` anomalous pixels",
        "",
        "## 2. Macro Pixel Average Precision (`pixel_aupr`) Transfer",
        "| Architecture | V1 Synthetic | V2 Synthetic | Official Real `test_final` | Gap (Real − V1) |",
        "|---|---:|---:|---:|---:|",
    ]
    for arch in ARCHES:
        v1_m = np.mean([float(r["pixel_aupr"]) for r in dev_rows if r["ckpt"] == "endpoint_5460" and r["arch"] == arch and r["suite"] == "V1"])
        v2_m = np.mean([float(r["pixel_aupr"]) for r in dev_rows if r["ckpt"] == "endpoint_5460" and r["arch"] == arch and r["suite"] == "V2"])
        real_m = np.mean([run_metric_lookup[(arch, s, "macro_pixel_aupr")] for s in SEEDS])
        lines.append(f"| `{arch}` | `{v1_m:.4f}` | `{v2_m:.4f}` | `{real_m:.4f}` | `{real_m - v1_m:+.4f}` |")
    (out_dir / "synthetic_real_transfer.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Resource profiling
    res_rows = _profile_resources(manifest, spec)
    _write_csv(out_dir / "resource_performance.csv", res_rows)
    print("Phase 3D analysis complete.")


if __name__ == "__main__":
    main()
