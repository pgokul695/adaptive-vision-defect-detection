"""Phase 8Q.1 — Offline Gate Saturation and Reliability Audit on dev_val.

Analyzes the saved Phase 8Q checkpoint on cached rebuilt_fit streams only.
Zero test_final access, zero retraining, zero temperature sweeps.
"""

from __future__ import annotations

import argparse
import csv
import json
import resource
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, balanced_accuracy_score
import torch

from model.stage2.phase8q_run import (
    CATS,
    ResolutionImageGate,
    ResolutionSpatialGate,
    SYN_FAMILIES,
    build_8ch_gate_input,
    spatial_permute_deterministic,
)

ROOT = Path(__file__).resolve().parents[2]
RUNS_8Q = ROOT / "runs/phase8q"
DOCS_8Q = ROOT / "docs/phase8q"
DOCS_8Q1 = ROOT / "docs/phase8q1"


def forward_with_temperature(gate: ResolutionSpatialGate, x8: torch.Tensor, temperature: float) -> torch.Tensor:
    logits = gate.head(gate.stem(x8)).squeeze(1)
    return torch.sigmoid(torch.clamp(logits, -6.0, 6.0) / float(temperature))


def _dist_stats(alpha: np.ndarray, ma: np.ndarray, mc: np.ndarray, mask_bool: np.ndarray | None = None) -> dict[str, Any]:
    if mask_bool is not None:
        a = alpha[mask_bool]
        d = mc[mask_bool] - ma[mask_bool]
        mf = (1.0 - a) * ma[mask_bool] + a * mc[mask_bool]
        mx = np.maximum(ma[mask_bool], mc[mask_bool])
    else:
        a = alpha.ravel()
        d = (mc - ma).ravel()
        mf = ((1.0 - alpha) * ma + alpha * mc).ravel()
        mx = np.maximum(ma, mc).ravel()

    if len(a) == 0:
        return {"n_px": 0}
    target_prob = 1.0 / (1.0 + np.exp(-2.0 * np.clip(d, -20.0, 20.0)))
    y_true = (d > 0).astype(np.int32)
    y_pred = (a > 0.5).astype(np.int32)
    sat_mask = (a < 0.05) | (a > 0.95)
    wrong_sat = int((sat_mask & (y_pred != y_true)).sum())
    return {
        "n_px": int(len(a)),
        "mean": round(float(a.mean()), 6),
        "std": round(float(a.std()), 6),
        "frac_lt_005": round(float((a < 0.05).mean()), 6),
        "frac_gt_095": round(float((a > 0.95).mean()), 6),
        "sat_frac": round(float(sat_mask.mean()), 6),
        "branch_acc": round(float((y_pred == y_true).mean()), 6),
        "wrong_sat_count": wrong_sat,
        "wrong_sat_frac": round(wrong_sat / len(a), 6),
        "rel_mse": round(float(((a - target_prob) ** 2).mean()), 6),
        "score_regret": round(float((mx - mf).mean()), 6),
    }


def run_phase8q1_audit(root: Path) -> dict[str, Any]:
    DOCS_8Q1.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(RUNS_8Q / "checkpoints/phase8q_gates.pt", map_location="cpu", weights_only=True)
    ds_8q = json.loads((DOCS_8Q / "dev_screen.json").read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    q5_gate = ResolutionImageGate().to(device); q5_gate.load_state_dict(ckpt["q5_state_dict"]); q5_gate.eval()
    q6_gate = ResolutionSpatialGate().to(device); q6_gate.load_state_dict(ckpt["q6_state_dict"]); q6_gate.eval()

    # Load train_fit & dev_val streams
    tr_clean_ma, tr_clean_mc, tr_clean_ct = [], [], []
    dv_ma, dv_mc, dv_mk, dv_ct, dv_sy, dv_fam, dv_sid = [], [], [], [], [], [], []
    for c_idx, cat in enumerate(CATS):
        z = np.load(RUNS_8Q / "streams" / cat / "train_streams.npz", allow_pickle=False)
        is_dev = z["is_dev"].astype(bool)
        for i in np.flatnonzero(~is_dev):
            tr_clean_ma.append(z["clean_a"][i].astype(np.float32))
            tr_clean_mc.append(z["clean_c"][i].astype(np.float32))
            tr_clean_ct.append(c_idx)
        for prefix, is_syn in [("clean", 0.0), ("syn", 1.0)]:
            ma = z[f"{prefix}_a"].astype(np.float32)
            mc = z[f"{prefix}_c"].astype(np.float32)
            mk = z["syn_masks"] if is_syn > 0.5 else np.zeros_like(ma, dtype=np.uint8)
            for i in np.flatnonzero(is_dev):
                dv_ma.append(ma[i]); dv_mc.append(mc[i]); dv_mk.append(mk[i])
                dv_ct.append(c_idx); dv_sy.append(is_syn)
                dv_fam.append(str(z["syn_families"][i])); dv_sid.append(str(z["sample_ids"][i]))
        z.close()

    tr_c_ma = np.stack(tr_clean_ma); tr_c_mc = np.stack(tr_clean_mc); tr_c_ct = np.array(tr_clean_ct)
    ma_arr = np.stack(dv_ma); mc_arr = np.stack(dv_mc); mk_arr = np.stack(dv_mk)
    ct_arr = np.array(dv_ct); sy_arr = np.array(dv_sy)

    # Compute Q5 and Q6 (T1=1.0, T2=2.0) on dev_val, plus T2 product means on train_fit clean
    a_q5 = np.empty((len(ma_arr), 1, 1), dtype=np.float32)
    a_t1 = np.empty_like(ma_arr, dtype=np.float32)
    a_t2 = np.empty_like(ma_arr, dtype=np.float32)
    with torch.no_grad():
        for st in range(0, len(ma_arr), 16):
            x8 = build_8ch_gate_input(torch.from_numpy(ma_arr[st:st+16]).to(device), torch.from_numpy(mc_arr[st:st+16]).to(device))
            a_q5[st:st+16] = q5_gate(x8).cpu().numpy()
            a_t1[st:st+16] = forward_with_temperature(q6_gate, x8, 1.0).cpu().numpy()
            a_t2[st:st+16] = forward_with_temperature(q6_gate, x8, 2.0).cpu().numpy()

        prod_means_t1 = ckpt["q6_product_means"]
        prod_means_t2 = {}
        for c_idx, cat in enumerate(CATS):
            m_c = np.flatnonzero(tr_c_ct == c_idx)
            vals = []
            for st in range(0, len(m_c), 16):
                sl = m_c[st:st+16]
                x8c = build_8ch_gate_input(torch.from_numpy(tr_c_ma[sl]).to(device), torch.from_numpy(tr_c_mc[sl]).to(device))
                vals.append(forward_with_temperature(q6_gate, x8c, 2.0).mean().item() * len(sl))
            prod_means_t2[cat] = float(sum(vals) / len(m_c))

    # Reproduce T1 Phase 8Q dev_screen metrics exactly
    syn_idx = np.flatnonzero(sy_arr > 0.5)
    y_true_ch, y_pred_ch = [], []
    for i in syn_idx:
        mb = mk_arr[i] > 0
        y_true_ch.extend((mc_arr[i][mb] > ma_arr[i][mb]).astype(int).tolist())
        y_pred_ch.extend((a_t1[i][mb] > 0.5).astype(int).tolist())
    t1_repro = {
        "gate_mean": float(a_t1.mean()),
        "within_img_std": float(a_t1.std(axis=(1, 2)).mean()),
        "sat_frac": float(((a_t1 < 0.05) | (a_t1 > 0.95)).mean()),
        "bal_acc": float(balanced_accuracy_score(y_true_ch, y_pred_ch)),
    }
    assert abs(t1_repro["gate_mean"] - ds_8q["dev_gate_mean"]) < 1e-6
    assert abs(t1_repro["sat_frac"] - ds_8q["dev_saturation_frac"]) < 1e-6
    assert abs(t1_repro["bal_acc"] - ds_8q["dev_branch_choice_bal_acc"]) < 1e-6

    # 1. Detailed T1 vs T2 gate diagnostics across strata
    diag_rows: list[dict[str, Any]] = []
    clean_m = sy_arr < 0.5
    syn_m = sy_arr > 0.5
    def_int_m = syn_m[:, None, None] & (mk_arr > 0)
    def_bg_m = syn_m[:, None, None] & (mk_arr == 0)
    abs_diff = np.abs(mc_arr - ma_arr)

    strata = [
        ("all_dev", None),
        ("clean_images", clean_m[:, None, None] & np.ones_like(mk_arr, dtype=bool)),
        ("syn_defect_interior", def_int_m),
        ("syn_defect_background", def_bg_m),
        ("strong_adv_abs_diff_ge_1", def_int_m & (abs_diff >= 1.0)),
        ("mid_adv_025_to_1", def_int_m & (abs_diff >= 0.25) & (abs_diff < 1.0)),
        ("ambiguous_abs_diff_lt_025", def_int_m & (abs_diff < 0.25)),
    ]
    for c_idx, cat in enumerate(CATS):
        strata.append((f"cat_{cat}_interior", def_int_m & (ct_arr == c_idx)[:, None, None]))
    for fam in SYN_FAMILIES:
        fam_b = np.array([f == fam for f in dv_fam], dtype=bool)
        strata.append((f"fam_{fam}_interior", def_int_m & fam_b[:, None, None]))

    for tname, a_arr in [("T1", a_t1), ("T2", a_t2)]:
        for sname, mask_b in strata:
            st = _dist_stats(a_arr, ma_arr, mc_arr, mask_b)
            diag_rows.append({"temperature": tname, "stratum": sname, **st})

    with open(DOCS_8Q1 / "gate_diagnostics.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(diag_rows[0].keys())); w.writeheader(); w.writerows(diag_rows)

    # 2. Utility evaluation (paired dev_val sources, including empty-mask accounting)
    nonempty_syn = [i for i in syn_idx if mk_arr[i].sum() > 0]
    empty_syn_count = len(syn_idx) - len(nonempty_syn)

    # Fixed shuffle permutation (identical across T1 and T2)
    perm_shuf = np.arange(len(ma_arr))
    rng_sh = np.random.Generator(np.random.PCG64(8842))
    for c_idx in range(len(CATS)):
        for sy_v in (0, 1):
            idxs = np.flatnonzero((ct_arr == c_idx) & ((sy_arr > 0.5) == bool(sy_v)))
            if len(idxs) > 1:
                perm_shuf[idxs] = idxs[rng_sh.permutation(len(idxs))]

    arms_alpha: dict[str, np.ndarray] = {
        "Q0_GLOBAL": np.zeros_like(a_t1),
        "Q1_FINE": np.ones_like(a_t1),
        "Q2_EQUAL_STATIC": np.full_like(a_t1, 0.5),
        "Q3_LEARNED_GLOBAL": np.full_like(a_t1, float(ckpt["q3_alpha"])),
        "Q4_LEARNED_PRODUCT": np.array([np.full((224, 224), float(ckpt["q4_alphas"][CATS[c]])) for c in ct_arr]),
        "Q5_ADAPTIVE_IMAGE": np.broadcast_to(a_q5, a_t1.shape).copy(),
        "Q6_T1_SPATIAL": a_t1,
        "Q6_T1_PRODUCT_MEAN": np.array([np.full((224, 224), float(prod_means_t1[CATS[c]])) for c in ct_arr]),
        "Q6_T1_IMAGE_MEAN": np.broadcast_to(a_t1.mean(axis=(1, 2), keepdims=True), a_t1.shape).copy(),
        "Q6_T1_SHUFFLED": a_t1[perm_shuf],
        "Q6_T1_SPATIAL_PERM": np.stack([spatial_permute_deterministic(a_t1[i], dv_sid[i]) for i in range(len(ma_arr))]),
        "Q6_T2_SPATIAL": a_t2,
        "Q6_T2_PRODUCT_MEAN": np.array([np.full((224, 224), float(prod_means_t2[CATS[c]])) for c in ct_arr]),
        "Q6_T2_IMAGE_MEAN": np.broadcast_to(a_t2.mean(axis=(1, 2), keepdims=True), a_t2.shape).copy(),
        "Q6_T2_SHUFFLED": a_t2[perm_shuf],
        "Q6_T2_SPATIAL_PERM": np.stack([spatial_permute_deterministic(a_t2[i], dv_sid[i]) for i in range(len(ma_arr))]),
    }

    ap_by_arm_img: dict[str, dict[int, float]] = {}
    clean_amp_by_arm: dict[str, float] = {}
    clean_a_mean = float(ma_arr[clean_m].mean())
    util_rows: list[dict[str, Any]] = []

    tiny_nonempty = [i for i in nonempty_syn if mk_arr[i].mean() <= 0.005]
    for arm, a_map in arms_alpha.items():
        mf_all = (1.0 - a_map) * ma_arr + a_map * mc_arr
        clean_amp_by_arm[arm] = float(mf_all[clean_m].mean()) / clean_a_mean
        ap_by_arm_img[arm] = {
            i: float(average_precision_score(mk_arr[i].ravel(), mf_all[i].ravel()))
            for i in nonempty_syn
        }
        macro_ap = float(np.mean([np.mean([ap_by_arm_img[arm][i] for i in nonempty_syn if ct_arr[i] == c]) for c in range(len(CATS))]))
        pooled_ap = float(np.mean([ap_by_arm_img[arm][i] for i in nonempty_syn]))
        tiny_ap = float(np.mean([ap_by_arm_img[arm][i] for i in tiny_nonempty]))
        util_rows.append({
            "arm": arm,
            "macro_syn_ap_nonempty": round(macro_ap, 6),
            "pooled_syn_ap_nonempty": round(pooled_ap, 6),
            "tiny_thin_ap_nonempty": round(tiny_ap, 6),
            "clean_score_amp_vs_q0": round(clean_amp_by_arm[arm], 6),
        })

    with open(DOCS_8Q1 / "utility_comparison.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(util_rows[0].keys())); w.writeheader(); w.writerows(util_rows)

    # 3. 2,000-rep paired product-stratified source bootstrap (T2 vs T1, Q4, T2_IMAGE_MEAN, T2_SHUFFLED)
    rng_b = np.random.Generator(np.random.PCG64(42))
    by_cat_idx = {c: np.array([i for i in nonempty_syn if ct_arr[i] == c], dtype=np.int32) for c in range(len(CATS))}
    boot_comps = {}
    for ref in ["Q6_T1_SPATIAL", "Q4_LEARNED_PRODUCT", "Q6_T2_IMAGE_MEAN", "Q6_T2_SHUFFLED"]:
        diffs = []
        for _ in range(2000):
            cd = []
            for c in range(len(CATS)):
                idxs = by_cat_idx[c]
                sel = idxs[rng_b.integers(0, len(idxs), size=len(idxs))]
                cd.append(float(np.mean([ap_by_arm_img["Q6_T2_SPATIAL"][int(i)] - ap_by_arm_img[ref][int(i)] for i in sel])))
            diffs.append(float(np.mean(cd)))
        obs = float(np.mean([np.mean([ap_by_arm_img["Q6_T2_SPATIAL"][int(i)] - ap_by_arm_img[ref][int(i)] for i in by_cat_idx[c]]) for c in range(len(CATS))]))
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        boot_comps[f"T2_minus_{ref}"] = {"macro_diff": round(obs, 6), "ci95": [round(float(lo), 6), round(float(hi), 6)]}

    # Check T2 decision rules
    t2_all_stats = [r for r in diag_rows if r["temperature"] == "T2" and r["stratum"] == "all_dev"][0]
    t2_within_std = float(a_t2.std(axis=(1, 2)).mean())
    t2_u = [r for r in util_rows if r["arm"] == "Q6_T2_SPATIAL"][0]
    t1_u = [r for r in util_rows if r["arm"] == "Q6_T1_SPATIAL"][0]
    q4_u = [r for r in util_rows if r["arm"] == "Q4_LEARNED_PRODUCT"][0]
    t2_img_u = [r for r in util_rows if r["arm"] == "Q6_T2_IMAGE_MEAN"][0]
    t2_sh_u = [r for r in util_rows if r["arm"] == "Q6_T2_SHUFFLED"][0]

    t2_screen_passed = bool(
        0.10 <= t2_all_stats["mean"] <= 0.90
        and t2_within_std >= 0.03
        and t2_all_stats["sat_frac"] <= 0.50
        and t2_u["macro_syn_ap_nonempty"] > t2_sh_u["macro_syn_ap_nonempty"]
        and t2_u["macro_syn_ap_nonempty"] > t2_img_u["macro_syn_ap_nonempty"]
        and t2_u["macro_syn_ap_nonempty"] > q4_u["macro_syn_ap_nonempty"]
        and (t2_u["macro_syn_ap_nonempty"] - t1_u["macro_syn_ap_nonempty"]) >= -0.005
        and (t2_u["tiny_thin_ap_nonempty"] - t1_u["tiny_thin_ap_nonempty"]) >= -0.005
    )

    summary = {
        "n_nonempty_syn": len(nonempty_syn),
        "n_empty_syn_224": empty_syn_count,
        "t1_repro": t1_repro,
        "t2_gate_mean": t2_all_stats["mean"],
        "t2_within_img_std": round(t2_within_std, 6),
        "t2_sat_frac": t2_all_stats["sat_frac"],
        "t2_branch_acc_interior": [r for r in diag_rows if r["temperature"] == "T2" and r["stratum"] == "syn_defect_interior"][0]["branch_acc"],
        "paired_bootstrap": boot_comps,
        "t2_screen_passed": t2_screen_passed,
        "peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / (1024 ** 3), 3),
    }
    (DOCS_8Q1 / "audit_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8Q.1 offline saturation audit")
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    res = run_phase8q1_audit(args.root.resolve())
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

