"""Phase 8Q.2 — Frozen Real-Defect Localization Evaluation of Q6 (T=2.0) on AD1.

Evaluates 10 eligible arms (Q0..Q4, Q6_T2_SPATIAL, and T=2 matched controls)
on archived Phase 8M A_448 and Phase 8O C_OVERLAP_896 AD1 test_final maps.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import resource
import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score
import torch

from model.stage2.aupro_bounded import compute_bounded_aupro
from model.stage2.phase8b2_bounded_metrics import compute_exact_bounded_pixel_ap_auroc
from model.stage2.phase8m_run import size_tier, topk_mean_score
from model.stage2.phase8p_audit import detection_weighted_utility
from model.stage2.phase8q1_audit import forward_with_temperature
from model.stage2.phase8q_run import (
    CATS,
    ResolutionSpatialGate,
    build_8ch_gate_input,
    spatial_permute_deterministic,
)
from tests.test_phase8n_tiled import seam_mask_896

ROOT = Path(__file__).resolve().parents[2]
AD1_DIR = ROOT / "mvtec_anomaly_detection"
RUNS_8M = ROOT / "runs/phase8m"
RUNS_8O = ROOT / "runs/phase8o"
RUNS_8Q = ROOT / "runs/phase8q"
DOCS_8O = ROOT / "docs/phase8o"
DOCS_8Q1 = ROOT / "docs/phase8q1"
DOCS_8Q2 = ROOT / "docs/phase8q2"
RUNS_8Q2 = ROOT / "runs/phase8q2"

ARMS_10 = [
    "Q0_GLOBAL", "Q1_FINE", "Q2_EQUAL_STATIC", "Q3_LEARNED_GLOBAL", "Q4_LEARNED_PRODUCT",
    "Q6_T2_SPATIAL", "Q6_T2_PRODUCT_MEAN", "Q6_T2_IMAGE_MEAN", "Q6_T2_SHUFFLED", "Q6_T2_SPATIAL_PERM",
]


def _save_panel(out_path: Path, title: str, img_path: Path, ma: np.ndarray, mc: np.ndarray, alpha_224: np.ndarray, mf: np.ndarray, gt: np.ndarray) -> None:
    with Image.open(img_path) as im:
        rgb = np.asarray(im.convert("RGB").resize((896, 896), Image.BILINEAR))
    vmax = max(float(ma.max()), float(mc.max()), float(mf.max()), 1.0)
    fig, axes = plt.subplots(1, 6, figsize=(19, 3.3))
    axes[0].imshow(rgb); axes[0].set_title("Input"); axes[0].axis("off")
    axes[1].imshow(ma, cmap="magma", vmin=0, vmax=vmax); axes[1].set_title("A (Global)"); axes[1].axis("off")
    axes[2].imshow(mc, cmap="magma", vmin=0, vmax=vmax); axes[2].set_title("C (Fine)"); axes[2].axis("off")
    axes[3].imshow(cv2.resize(alpha_224, (896, 896)), cmap="viridis", vmin=0, vmax=1); axes[3].set_title("Gate alpha (T=2)"); axes[3].axis("off")
    axes[4].imshow(mf, cmap="magma", vmin=0, vmax=vmax); axes[4].set_title("Fused Q6_T2"); axes[4].axis("off")
    axes[5].imshow(cv2.resize(gt, (896, 896), interpolation=cv2.INTER_NEAREST), cmap="gray"); axes[5].set_title("GT Mask"); axes[5].axis("off")
    fig.suptitle(title, fontsize=10)
    plt.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def run_phase8q2_eval(root: Path) -> dict[str, Any]:
    DOCS_8Q2.mkdir(parents=True, exist_ok=True)
    fig_dir = DOCS_8Q2 / "figures"; fig_dir.mkdir(parents=True, exist_ok=True)
    scratch_root = RUNS_8Q2 / "scratch"; scratch_root.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(RUNS_8Q / "checkpoints/phase8q_gates.pt", map_location="cpu", weights_only=True)
    q1_sum = json.loads((DOCS_8Q1 / "audit_summary.json").read_text(encoding="utf-8"))
    if not q1_sum.get("t2_screen_passed"):
        raise RuntimeError("Phase 8Q.1 T2 screen did not pass!")

    # Compute T2 training-normal product means from train_streams.npz
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    q6_gate = ResolutionSpatialGate().to(device); q6_gate.load_state_dict(ckpt["q6_state_dict"]); q6_gate.eval()
    prod_means_t2 = {}
    with torch.no_grad():
        for cat in CATS:
            z = np.load(RUNS_8Q / "streams" / cat / "train_streams.npz", allow_pickle=False)
            tr_idx = np.flatnonzero(~z["is_dev"].astype(bool))
            ma_c = z["clean_a"][tr_idx].astype(np.float32)
            mc_c = z["clean_c"][tr_idx].astype(np.float32)
            z.close()
            vals = []
            for st in range(0, len(tr_idx), 16):
                x8 = build_8ch_gate_input(torch.from_numpy(ma_c[st:st+16]).to(device), torch.from_numpy(mc_c[st:st+16]).to(device))
                vals.append(forward_with_temperature(q6_gate, x8, 2.0).mean().item() * len(ma_c[st:st+16]))
            prod_means_t2[cat] = float(sum(vals) / len(tr_idx))

    p1 = json.loads((root / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    by_sid = {str(s["sample_id"]): s for s in p1["samples"]}
    th = json.loads((DOCS_8O / "calibration_threshold_lock.json").read_text(encoding="utf-8"))
    sm448 = seam_mask_896(8)

    per_cat_recs: dict[str, list[dict[str, Any]]] = {}
    pixap_by_arm_cat: dict[str, dict[str, float]] = {a: {} for a in ARMS_10}
    aupro_by_arm_cat: dict[str, dict[str, float]] = {a: {} for a in ARMS_10}
    tot_tp = tot_fp = tot_tn = tot_fn = 0
    gate_latency_sec = 0.0
    n_test_total = 0
    saved_ex = {"helps": False, "hurts": False, "neutral": False}

    for cat in CATS:
        za = np.load(RUNS_8M / "maps" / cat / "g3_j3_maps.npz", allow_pickle=False)
        zc = np.load(RUNS_8O / "maps" / cat / "c_overlap_896_maps.npz", allow_pickle=False)
        sids = [str(s) for s in za["test_sids"]]
        assert sids == [str(s) for s in zc["test_sids"]]
        y = za["test_y"].astype(np.int32)
        n_test_total += len(sids)

        sa = np.array([topk_mean_score(za["test_scores_448"][i], 2008) for i in range(len(sids))], dtype=np.float64)
        da = (sa > th["A_448"][cat]["tau"]).astype(np.int32)
        tot_tp += int(((y == 1) & (da == 1)).sum()); tot_fp += int(((y == 0) & (da == 1)).sum())
        tot_tn += int(((y == 0) & (da == 0)).sum()); tot_fn += int(((y == 1) & (da == 0)).sum())

        # Incremental gate latency measurement
        t_g0 = time.perf_counter()
        ma_224 = np.stack([cv2.resize(za["test_scores_448"][i], (224, 224), interpolation=cv2.INTER_AREA) for i in range(len(sids))])
        mc_224 = np.stack([cv2.resize(zc["test_maps_896"][i], (224, 224), interpolation=cv2.INTER_AREA) for i in range(len(sids))])
        a_q6_l = []
        with torch.no_grad():
            for st in range(0, len(sids), 16):
                x8 = build_8ch_gate_input(torch.from_numpy(ma_224[st:st+16]).to(device), torch.from_numpy(mc_224[st:st+16]).to(device))
                a_q6_l.append(forward_with_temperature(q6_gate, x8, 2.0).cpu().numpy())
        a_q6 = np.concatenate(a_q6_l, axis=0)
        gate_latency_sec += time.perf_counter() - t_g0

        rng_sh = np.random.Generator(np.random.PCG64(42 + sum(ord(ch) for ch in cat)))
        a_q6_shuf = a_q6[rng_sh.permutation(len(sids))]
        a_q6_perm = np.stack([spatial_permute_deterministic(a_q6[i], sids[i]) for i in range(len(sids))])

        gts, hw_list, tiny_flags, seam_flags = [], [], [], []
        for i in range(len(sids)):
            if y[i] == 1:
                raw_m = cv2.imread(str(AD1_DIR / by_sid[sids[i]]["mask_path"]), cv2.IMREAD_UNCHANGED)
                gt = (raw_m > 0).astype(np.uint8) if raw_m.ndim == 2 else (raw_m.max(axis=2) > 0).astype(np.uint8)
                gts.append(gt); hw_list.append(gt.shape)
                tiny_flags.append(float(gt.mean()) <= 0.005)
                seam_flags.append(bool(((cv2.resize(gt, (896, 896), interpolation=cv2.INTER_NEAREST) > 0) & sm448).any()))
            else:
                with Image.open(AD1_DIR / by_sid[sids[i]]["image_path"]) as im:
                    w, h = im.size
                gts.append(np.zeros((h, w), dtype=np.uint8)); hw_list.append((h, w))
                tiny_flags.append(False); seam_flags.append(False)

        cat_recs = [
            {"category": cat, "sample_id": sids[i], "source_group": str(by_sid[sids[i]].get("source_group", sids[i])),
             "y": int(y[i]), "da": int(da[i]), "tiny": tiny_flags[i], "in_seam": seam_flags[i], "aps": {}}
            for i in range(len(sids))
        ]

        for arm in ARMS_10:
            pair_list = []
            for i in range(len(sids)):
                ma_896 = cv2.resize(za["test_scores_448"][i], (896, 896), interpolation=cv2.INTER_LINEAR)
                mc_896 = zc["test_maps_896"][i]
                if arm == "Q0_GLOBAL": mf = ma_896
                elif arm == "Q1_FINE": mf = mc_896
                elif arm == "Q2_EQUAL_STATIC": mf = 0.5 * ma_896 + 0.5 * mc_896
                elif arm == "Q3_LEARNED_GLOBAL": w = ckpt["q3_alpha"]; mf = (1 - w) * ma_896 + w * mc_896
                elif arm == "Q4_LEARNED_PRODUCT": w = ckpt["q4_alphas"][cat]; mf = (1 - w) * ma_896 + w * mc_896
                elif arm == "Q6_T2_SPATIAL":
                    au = cv2.resize(a_q6[i], (896, 896), interpolation=cv2.INTER_LINEAR)
                    mf = (1.0 - au) * ma_896 + au * mc_896
                elif arm == "Q6_T2_PRODUCT_MEAN": w = prod_means_t2[cat]; mf = (1 - w) * ma_896 + w * mc_896
                elif arm == "Q6_T2_IMAGE_MEAN": w = float(a_q6[i].mean()); mf = (1 - w) * ma_896 + w * mc_896
                elif arm == "Q6_T2_SHUFFLED":
                    au = cv2.resize(a_q6_shuf[i], (896, 896), interpolation=cv2.INTER_LINEAR)
                    mf = (1.0 - au) * ma_896 + au * mc_896
                else:
                    au = cv2.resize(a_q6_perm[i], (896, 896), interpolation=cv2.INTER_LINEAR)
                    mf = (1.0 - au) * ma_896 + au * mc_896

                h, wn = hw_list[i]
                nat = cv2.resize(mf.astype(np.float32), (wn, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
                pair_list.append((nat, gts[i]))
                if y[i] == 1:
                    cat_recs[i]["aps"][arm] = float(average_precision_score(gts[i].ravel(), nat.ravel()))

            px_ap, _ = compute_exact_bounded_pixel_ap_auroc(pair_list, scratch_root=scratch_root)
            pixap_by_arm_cat[arm][cat] = float(px_ap)
            aupro_by_arm_cat[arm][cat] = float(compute_bounded_aupro(pair_list, max_fpr=0.05, temp_root=scratch_root)["aupro"])

        # Save representative visual panels
        for i in range(len(sids)):
            if y[i] == 1 and da[i] == 1:
                d_vs_q1 = cat_recs[i]["aps"]["Q6_T2_SPATIAL"] - cat_recs[i]["aps"]["Q1_FINE"]
                ma_896 = cv2.resize(za["test_scores_448"][i], (896, 896), interpolation=cv2.INTER_LINEAR)
                mc_896 = zc["test_maps_896"][i]
                au = cv2.resize(a_q6[i], (896, 896), interpolation=cv2.INTER_LINEAR)
                mf = (1.0 - au) * ma_896 + au * mc_896
                if not saved_ex["helps"] and d_vs_q1 >= 0.05:
                    _save_panel(fig_dir / "q6_helps.png", f"Q6_T2 Helps (+{d_vs_q1:.3f} vs Q1): {sids[i]}", AD1_DIR / by_sid[sids[i]]["image_path"], ma_896, mc_896, a_q6[i], mf, gts[i])
                    saved_ex["helps"] = True
                elif not saved_ex["hurts"] and d_vs_q1 <= -0.05:
                    _save_panel(fig_dir / "q6_hurts.png", f"Q6_T2 Hurts ({d_vs_q1:.3f} vs Q1): {sids[i]}", AD1_DIR / by_sid[sids[i]]["image_path"], ma_896, mc_896, a_q6[i], mf, gts[i])
                    saved_ex["hurts"] = True
                elif not saved_ex["neutral"] and abs(d_vs_q1) <= 0.002:
                    _save_panel(fig_dir / "q6_neutral.png", f"Q6_T2 Neutral ({d_vs_q1:+.4f} vs Q1): {sids[i]}", AD1_DIR / by_sid[sids[i]]["image_path"], ma_896, mc_896, a_q6[i], mf, gts[i])
                    saved_ex["neutral"] = True

        per_cat_recs[cat] = cat_recs
        za.close(); zc.close(); gc.collect()

    assert tot_tp == 403 and tot_fn == 34 and tot_fp == 17 and tot_tn == 145

    # Summary table across all 10 arms
    arm_rows = []
    for arm in ARMS_10:
        m_403 = float(np.mean([np.mean([r["aps"][arm] for r in per_cat_recs[c] if r["y"]==1 and r["da"]==1]) for c in CATS]))
        m_437 = float(np.mean([np.mean([r["aps"][arm] for r in per_cat_recs[c] if r["y"]==1]) for c in CATS]))
        m_161 = float(np.mean([np.mean([r["aps"][arm] for r in per_cat_recs[c] if r["y"]==1 and r["da"]==1 and r["tiny"]]) for c in CATS]))
        m_188 = float(np.mean([np.mean([r["aps"][arm] for r in per_cat_recs[c] if r["y"]==1 and r["tiny"]]) for c in CATS]))
        m_util = float(np.mean([np.mean([r["aps"][arm] if r["da"]==1 else 0.0 for r in per_cat_recs[c] if r["y"]==1]) for c in CATS]))
        m_lso = float(np.mean([np.mean([r["aps"][arm] for r in per_cat_recs[c] if r["y"]==1 and r["da"]==1]) for c in CATS if c != "screw"]))
        m_cab = float(np.mean([r["aps"][arm] for r in per_cat_recs["cable"] if r["y"]==1 and r["da"]==1]))
        arm_rows.append({
            "arm": arm, "macro_ap_403": round(m_403, 6), "macro_ap_437": round(m_437, 6),
            "macro_tiny_ap_161": round(m_161, 6), "macro_tiny_ap_188": round(m_188, 6),
            "macro_lso_403": round(m_lso, 6), "cable_ap_403": round(m_cab, 6),
            "macro_native_pixel_ap": round(float(np.mean([pixap_by_arm_cat[arm][c] for c in CATS])), 6),
            "macro_aupro_05": round(float(np.mean([aupro_by_arm_cat[arm][c] for c in CATS])), 6),
            "custom_utility_437": round(m_util, 6),
        })
    with open(DOCS_8Q2 / "arm_comparison.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(arm_rows[0].keys())); w.writeheader(); w.writerows(arm_rows)

    # 2,000-rep paired bootstrap (Q6_T2_SPATIAL minus every eligible control on 403 A-detected defects)
    rng = np.random.Generator(np.random.PCG64(42))
    boot_comps = {}
    for ref in [a for a in ARMS_10 if a != "Q6_T2_SPATIAL"]:
        diffs = []
        for _ in range(2000):
            cd = []
            for cat in CATS:
                sub = [r for r in per_cat_recs[cat] if r["y"] == 1 and r["da"] == 1]
                by_g: dict[str, list[int]] = {}
                for j, r in enumerate(sub): by_g.setdefault(r["source_group"], []).append(j)
                gs = [np.array(v, dtype=np.int32) for v in by_g.values()]
                sel = np.concatenate([gs[g] for g in rng.integers(0, len(gs), size=len(gs))])
                cd.append(float(np.mean([sub[j]["aps"]["Q6_T2_SPATIAL"] - sub[j]["aps"][ref] for j in sel])))
            diffs.append(float(np.mean(cd)))
        obs = float(np.mean([np.mean([r["aps"]["Q6_T2_SPATIAL"] - r["aps"][ref] for r in per_cat_recs[c] if r["y"]==1 and r["da"]==1]) for c in CATS]))
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        boot_comps[f"Q6_T2_minus_{ref}"] = {"macro_diff_403": round(obs, 6), "ci95": [round(float(lo), 6), round(float(hi), 6)]}
    (DOCS_8Q2 / "paired_bootstrap.json").write_text(json.dumps(boot_comps, indent=2) + "\n", encoding="utf-8")

    # Advancement criteria check
    q6_r = [r for r in arm_rows if r["arm"] == "Q6_T2_SPATIAL"][0]
    q1_r = [r for r in arm_rows if r["arm"] == "Q1_FINE"][0]
    best_static = max([r for r in arm_rows if r["arm"] in {"Q0_GLOBAL","Q1_FINE","Q2_EQUAL_STATIC","Q3_LEARNED_GLOBAL","Q4_LEARNED_PRODUCT"}], key=lambda r: r["macro_ap_403"])
    adv_passed = bool(
        (q6_r["macro_ap_403"] - q1_r["macro_ap_403"]) >= 0.010
        and boot_comps["Q6_T2_minus_Q4_LEARNED_PRODUCT"]["macro_diff_403"] >= 0.005
        and q6_r["macro_ap_403"] > best_static["macro_ap_403"]
        and boot_comps["Q6_T2_minus_Q6_T2_IMAGE_MEAN"]["ci95"][0] > 0.0
        and boot_comps["Q6_T2_minus_Q6_T2_SHUFFLED"]["ci95"][0] > 0.0
        and (q6_r["macro_tiny_ap_161"] - q1_r["macro_tiny_ap_161"]) >= -0.005
        and (q6_r["macro_lso_403"] > q1_r["macro_lso_403"])
    )

    summary = {
        "q0_403": [r for r in arm_rows if r["arm"] == "Q0_GLOBAL"][0]["macro_ap_403"],
        "q1_403": q1_r["macro_ap_403"],
        "q6_t2_403": q6_r["macro_ap_403"],
        "best_static_arm": best_static["arm"],
        "best_static_403": best_static["macro_ap_403"],
        "advancement_screen_passed": adv_passed,
        "gate_latency_ms_per_img": round(1000.0 * gate_latency_sec / n_test_total, 2),
        "peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / (1024 ** 3), 3),
    }
    (DOCS_8Q2 / "evaluation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8Q.2 frozen real-defect evaluation")
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    res = run_phase8q2_eval(args.root.resolve())
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

