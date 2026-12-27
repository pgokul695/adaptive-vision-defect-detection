"""Phase 6A: Retrospective AD1 bottleneck analysis, gate behavior on val_nominal, and resolution feasibility."""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from model.data.transforms import PairedTransform
from model.stage2.architectures import build_stage2_variant
from model.stage2.patch_nn import PatchNNDetector

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
AD1_DIR = ROOT_DIR / "mvtec_anomaly_detection"


def _roc_recall_at_fpr(y_true: np.ndarray, y_score: np.ndarray, targets=(0.01, 0.05, 0.10)) -> Dict[str, Any]:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    n_norm = int((y_true == 0).sum())
    res = 1.0 / n_norm if n_norm > 0 else float("nan")
    out: Dict[str, Any] = {"n_normal": n_norm, "fpr_resolution": round(res, 6)}
    for t in targets:
        # Exact attainable step <= target
        idx_le = np.where(fpr <= t + 1e-12)[0]
        att_tpr = float(tpr[idx_le[-1]]) if len(idx_le) > 0 else 0.0
        att_fpr = float(fpr[idx_le[-1]]) if len(idx_le) > 0 else 0.0
        interp_tpr = float(np.interp(t, fpr, tpr))
        is_exact = bool(np.any(np.isclose(fpr, t, atol=1e-9)))
        key = f"{int(round(t * 100))}pct"
        out[f"roc_recall_interp_{key}"] = round(interp_tpr, 6)
        out[f"roc_recall_attainable_le_{key}"] = round(att_tpr, 6)
        out[f"roc_fpr_attainable_le_{key}"] = round(att_fpr, 6)
        out[f"is_exact_{key}"] = is_exact
    return out


def main() -> None:
    out_dir = ROOT_DIR / "docs/phase6a"
    out_dir.mkdir(parents=True, exist_ok=True)

    p1 = json.loads((ROOT_DIR / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    p1_test = {s["sample_id"]: s for s in p1["samples"] if s["experimental_split"] == "test_final"}
    p1_val = [s for s in p1["samples"] if s["experimental_split"] == "val_nominal"]
    p1_train = [s for s in p1["samples"] if s["experimental_split"] == "train_nominal"]
    cat_id_map = {s["category"]: int(s["category_id"]) for s in p1["samples"]}
    categories = sorted(cat_id_map.keys())

    # 1. Load archived Phase 3D (A0, A3, A4, A6) and Phase 3F.1 (P0) predictions
    arches_3d = ["A0_CNN_ONLY", "A3_FIXED_FUSION", "A4_ADAPTIVE_FUSION", "A6_FILM"]
    seeds = [42, 123, 456]

    p0_npz = np.load(ROOT_DIR / "runs/phase3f1/p0_patch_nn_test_final.npz", allow_pickle=False)
    p0_sids = [str(x) for x in p0_npz["sample_id"].tolist()]
    p0_idx = {sid: i for i, sid in enumerate(p0_sids)}
    cal_lock = json.loads((ROOT_DIR / "docs/phase4a/p0_per_category_calibration_lock.json").read_text(encoding="utf-8"))
    p0_percat_thr = {c: float(cal_lock["per_category"][c]["threshold_95pct"]) for c in categories}

    # Build ordered test list matching p0_sids
    y_true_all = np.asarray([1 if p1_test[sid]["status"] == "anomalous" else 0 for sid in p0_sids], dtype=np.int32)
    cats_all = [p1_test[sid]["category"] for sid in p0_sids]

    per_prod_rows: List[Dict[str, Any]] = []
    # Store seed 42 decisions for paired branch comparison
    dec_42: Dict[str, np.ndarray] = {}

    for arch in arches_3d:
        seed_npzs = [np.load(ROOT_DIR / f"runs/phase3d/predictions/{arch}_seed{s}.npz", allow_pickle=False) for s in seeds]
        for s_i, npz in enumerate(seed_npzs):
            assert [str(x) for x in npz["sample_id"].tolist()] == p0_sids
            if seeds[s_i] == 42:
                dec_42[arch] = npz["calibrated_decision"].astype(np.int32)

        for c in categories:
            cmask = np.asarray([x == c for x in cats_all])
            yt = y_true_all[cmask]
            aurocs, aps, frecs, fprs, r1s, r5s, r10s, r5_atts = [], [], [], [], [], [], [], []
            roc_meta = None
            for npz in seed_npzs:
                sc = npz["anomaly_score"][cmask].astype(np.float64)
                dc = npz["calibrated_decision"][cmask].astype(np.int32)
                aurocs.append(float(roc_auc_score(yt, sc)))
                aps.append(float(average_precision_score(yt, sc)))
                frecs.append(float(dc[yt == 1].mean()))
                fprs.append(float(dc[yt == 0].mean()))
                rm = _roc_recall_at_fpr(yt, sc)
                roc_meta = rm
                r1s.append(rm["roc_recall_interp_1pct"])
                r5s.append(rm["roc_recall_interp_5pct"])
                r10s.append(rm["roc_recall_interp_10pct"])
                r5_atts.append(rm["roc_recall_attainable_le_5pct"])
            per_prod_rows.append({
                "model": f"{arch}_3seed_mean",
                "category": c,
                "n_normal": roc_meta["n_normal"],
                "n_anom": int((yt == 1).sum()),
                "fpr_resolution": roc_meta["fpr_resolution"],
                "image_auroc": round(float(np.mean(aurocs)), 6),
                "image_ap": round(float(np.mean(aps)), 6),
                "frozen_recall": round(float(np.mean(frecs)), 6),
                "frozen_fpr": round(float(np.mean(fprs)), 6),
                "roc_recall_1pct_interp": round(float(np.mean(r1s)), 6),
                "roc_recall_5pct_interp": round(float(np.mean(r5s)), 6),
                "roc_recall_5pct_attainable": round(float(np.mean(r5_atts)), 6),
                "roc_recall_10pct_interp": round(float(np.mean(r10s)), 6),
                "calib_gap_at_5pct": round(float(np.mean(r5_atts) - np.mean(frecs)), 6),
                "is_exact_5pct": roc_meta["is_exact_5pct"],
            })

    # P0 (both global frozen and Phase 4A per-cat diagnostic)
    p0_sc = p0_npz["anomaly_score"].astype(np.float64)
    p0_gl_dc = p0_npz["calibrated_decision"].astype(np.int32)
    p0_pc_dc = np.asarray([int(p0_sc[i] >= p0_percat_thr[cats_all[i]]) for i in range(len(p0_sids))], dtype=np.int32)
    for c in categories:
        cmask = np.asarray([x == c for x in cats_all])
        yt = y_true_all[cmask]
        sc = p0_sc[cmask]
        rm = _roc_recall_at_fpr(yt, sc)
        for label, dc_arr in [("P0_global_frozen", p0_gl_dc[cmask]), ("P0_percat_diag", p0_pc_dc[cmask])]:
            frec = float(dc_arr[yt == 1].mean())
            ffpr = float(dc_arr[yt == 0].mean())
            per_prod_rows.append({
                "model": label,
                "category": c,
                "n_normal": rm["n_normal"],
                "n_anom": int((yt == 1).sum()),
                "fpr_resolution": rm["fpr_resolution"],
                "image_auroc": round(float(roc_auc_score(yt, sc)), 6),
                "image_ap": round(float(average_precision_score(yt, sc)), 6),
                "frozen_recall": round(frec, 6),
                "frozen_fpr": round(ffpr, 6),
                "roc_recall_1pct_interp": rm["roc_recall_interp_1pct"],
                "roc_recall_5pct_interp": rm["roc_recall_interp_5pct"],
                "roc_recall_5pct_attainable": rm["roc_recall_attainable_le_5pct"],
                "roc_recall_10pct_interp": rm["roc_recall_interp_10pct"],
                "calib_gap_at_5pct": round(float(rm["roc_recall_attainable_le_5pct"] - frec), 6),
                "is_exact_5pct": rm["is_exact_5pct"],
            })

    df_prod = pd.DataFrame(per_prod_rows)
    df_prod.to_csv(out_dir / "per_product_bottlenecks.csv", index=False)

    # 2. Defect misses by mask size & defect type (P0_percat_diag and A3_seed42)
    size_bins = defaultdict(lambda: {"total": 0, "p0_miss": 0, "a3_miss": 0})
    type_misses = defaultdict(lambda: {"total": 0, "p0_miss": 0, "a3_miss": 0})
    a3_42_dc = dec_42["A3_FIXED_FUSION"]
    for i, sid in enumerate(p0_sids):
        if y_true_all[i] != 1:
            continue
        s = p1_test[sid]
        mpath = AD1_DIR / s["mask_path"]
        m_arr = np.asarray(Image.open(mpath).convert("L")) > 127
        area_frac = float(m_arr.mean())
        if area_frac < 0.005:
            bname = "tiny_lt_0.5pct"
        elif area_frac < 0.02:
            bname = "small_0.5_to_2pct"
        elif area_frac < 0.10:
            bname = "medium_2_to_10pct"
        else:
            bname = "large_ge_10pct"
        size_bins[bname]["total"] += 1
        size_bins[bname]["p0_miss"] += int(p0_pc_dc[i] == 0)
        size_bins[bname]["a3_miss"] += int(a3_42_dc[i] == 0)

        tkey = f"{s['category']}:{s['defect_type']}"
        type_misses[tkey]["total"] += 1
        type_misses[tkey]["p0_miss"] += int(p0_pc_dc[i] == 0)
        type_misses[tkey]["a3_miss"] += int(a3_42_dc[i] == 0)

    # 3. Ceilings on 1,228 eligible defects
    oof_df = pd.read_csv(ROOT_DIR / "docs/phase4a/oof_predictions.csv")
    perfect_gate_typing_ok = int((oof_df["pred_full_image"] == oof_df["true_class"]).sum())
    p0_perfect_typing_det = int(sum(1 for sid in oof_df["sample_id"] if p0_pc_dc[p0_idx[sid]] == 1))
    a3_42_perfect_typing_det = int(sum(1 for sid in oof_df["sample_id"] if a3_42_dc[p0_idx[sid]] == 1))

    # 4. Paired branch comparisons on AD1 test_final (A0 vs A3, A0 vs A4, seed 42)
    def _paired(dc_a: np.ndarray, dc_b: np.ndarray) -> Dict[str, Any]:
        # On anomalous images (1,258)
        m = y_true_all == 1
        a = dc_a[m] == 1
        b = dc_b[m] == 1
        return {
            "total_anom": int(m.sum()),
            "both_correct": int((a & b).sum()),
            "a_only_correct": int((a & ~b).sum()),
            "b_only_correct": int((~a & b).sum()),
            "both_wrong": int((~a & ~b).sum()),
        }

    paired_branches = {
        "A0_vs_A3_seed42_anom": _paired(dec_42["A0_CNN_ONLY"], dec_42["A3_FIXED_FUSION"]),
        "A0_vs_A4_seed42_anom": _paired(dec_42["A0_CNN_ONLY"], dec_42["A4_ADAPTIVE_FUSION"]),
        "A3_vs_A4_seed42_anom": _paired(dec_42["A3_FIXED_FUSION"], dec_42["A4_ADAPTIVE_FUSION"]),
        "A1_SWIN_ONLY_15cat_note": "Unavailable on 15-category real-defect benchmark (only 5-category synthetic pilot was run).",
    }

    # 5. Inspect A4 and A6 adaptive gates on disjoint P1 val_nominal (362 images)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tf = PairedTransform(profile="test", image_size=224)
    val_imgs = torch.stack([tf(Image.open(AD1_DIR / s["image_path"]).convert("RGB"), None)[0] for s in p1_val], dim=0)
    val_cids = torch.tensor([int(s["category_id"]) for s in p1_val], dtype=torch.long)

    gate_stats = {}
    for arch in ["A4_ADAPTIVE_FUSION", "A6_FILM"]:
        ckpt_p = ROOT_DIR / f"runs/phase3c2/matrix/{arch}_seed42/checkpoints/last.pt"
        ckpt = torch.load(ckpt_p, map_location=device, weights_only=False)
        model = build_stage2_variant(arch, category_id_map=cat_id_map, emb_dim=32, pretrained_backbones=True).to(device)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        model.eval()
        gates_by_scale = [[] for _ in range(4)]
        with torch.no_grad():
            for st in range(0, len(val_imgs), 4):
                bx = val_imgs[st : st + 4].to(device)
                bc = val_cids[st : st + 4].to(device)
                fused = model.fuse_features(model.extract_features(bx), category_ids=bc)
                for sc_i in range(4):
                    gates_by_scale[sc_i].append(fused["gate_weights"][sc_i].cpu().numpy())
        del model, ckpt
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        per_scale = {}
        for sc_i in range(4):
            g = np.concatenate(gates_by_scale[sc_i], axis=0)  # (362, 256)
            per_scale[f"scale_{sc_i}"] = {
                "mean": round(float(g.mean()), 4),
                "std_across_all": round(float(g.std()), 4),
                "mean_channel_std_across_images": round(float(g.std(axis=0).mean()), 4),
                "min": round(float(g.min()), 4),
                "max": round(float(g.max()), 4),
                "frac_lt_0.05": round(float((g < 0.05).mean()), 4),
                "frac_gt_0.95": round(float((g > 0.95).mean()), 4),
            }
        gate_stats[arch] = per_scale

    # 6. Bounded resolution feasibility check on 15 train_nominal images + synthetic tiny defects (224 vs 448)
    one_per_cat = {}
    for s in p1_train:
        if s["category"] not in one_per_cat:
            one_per_cat[s["category"]] = s
    sample_15 = [one_per_cat[c] for c in categories]

    p0_det = PatchNNDetector(pretrained=True).to(device)
    p0_det.eval()
    res_profile = {}
    for sz in [224, 448]:
        tf_sz = PairedTransform(profile="test", image_size=sz)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        with torch.no_grad():
            for s in sample_15:
                x, _, _ = tf_sz(Image.open(AD1_DIR / s["image_path"]).convert("RGB"), None)
                patches, (hp, wp) = p0_det.extract_patch_features(x.unsqueeze(0).to(device))
        dt = time.perf_counter() - t0
        vram = torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0
        res_profile[f"size_{sz}"] = {
            "grid": f"{hp}x{wp}",
            "patches_per_image": int(hp * wp),
            "sec_15_images": round(dt, 3),
            "ms_per_image": round(1000.0 * dt / 15.0, 2),
            "peak_vram_mb": round(vram, 2),
        }

    # Tiny synthetic defect survival under 1024x1024 -> 224x224 vs 448x448
    tiny_survival = {}
    for d_px in [2, 4, 8, 16]:
        m = np.zeros((1024, 1024), dtype=np.uint8)
        m[500 : 500 + d_px, 500 : 500 + d_px] = 1
        pil_m = Image.fromarray(m * 255, mode="L")
        s224 = int((np.asarray(pil_m.resize((224, 224), Image.Resampling.NEAREST)) > 127).sum())
        s448 = int((np.asarray(pil_m.resize((448, 448), Image.Resampling.NEAREST)) > 127).sum())
        tiny_survival[f"{d_px}x{d_px}_at_1024"] = {"surviving_px_224": s224, "surviving_px_448": s448}

    summary = {
        "macro_targets_comparison": (
            df_prod.groupby("model")[["image_auroc", "image_ap", "frozen_recall", "frozen_fpr", "roc_recall_5pct_attainable", "calib_gap_at_5pct"]]
            .mean()
            .round(4)
            .to_dict(orient="index")
        ),
        "defect_misses_by_size": dict(size_bins),
        "top10_missed_defect_types_p0": sorted(
            [{"defect": k, **v} for k, v in type_misses.items()],
            key=lambda x: x["p0_miss"],
            reverse=True,
        )[:10],
        "ceilings_1228_eligible": {
            "target_90pct_joint": 1106,
            "perfect_gate_typing_ceiling_oof": perfect_gate_typing_ok,
            "perfect_typing_p0_percat_det_ceiling": p0_perfect_typing_det,
            "perfect_typing_a3_s42_det_ceiling": a3_42_perfect_typing_det,
        },
        "paired_branch_comparisons": paired_branches,
        "gate_stats_val_nominal_362": gate_stats,
        "resolution_feasibility_15imgs": res_profile,
        "tiny_defect_survival_1024": tiny_survival,
    }
    (out_dir / "phase6a_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

