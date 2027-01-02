"""Phase 9G — Nested group-disjoint CV selective defect-name display evaluation (F2 vs F0)."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import json
import resource
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import timm
import torch

from model.data.transforms import PairedTransform
from model.stage4.phase9f_crop_typing import compute_s058_guided_crop
from model.stage5.s0_58_adapter import ELIGIBLE_14, ROOT

DOCS_9G = ROOT / "docs/phase9g"
RUNS_9G = ROOT / "runs/phase9g"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def decision_margin_from_scores(df: np.ndarray) -> np.ndarray:
    """Compute top1 - top2 margin from raw sklearn decision_function output."""
    if df.ndim == 1:
        return 2.0 * np.abs(df.astype(np.float64))
    s = np.sort(df.astype(np.float64), axis=1)
    return s[:, -1] - s[:, -2]


def select_inner_oof_cutoff(
    margins: np.ndarray,
    correct: np.ndarray,
    target_precision: float = 0.90,
) -> float:
    """Select smallest margin cutoff achieving inner OOF precision >= target_precision, else +inf."""
    if len(margins) == 0:
        return float("inf")
    candidates = np.unique(margins)
    for c in candidates:
        disp = margins >= c
        n_disp = int(disp.sum())
        if n_disp == 0:
            continue
        prec = float(correct[disp].sum()) / float(n_disp)
        if prec >= target_precision:
            return float(c)
    return float("inf")


def lock_phase9g_protocol(root: Path = ROOT) -> Dict[str, Any]:
    DOCS_9G.mkdir(parents=True, exist_ok=True)
    lock = {
        "phase": "9G",
        "protocol_sha256": _sha256_file(DOCS_9G / "phase9g_protocol.yaml"),
        "code_sha256": _sha256_file(Path(__file__)),
        "phase9f_features_sha256": _sha256_file(root / "runs/phase9f/opaque_features_sealed.npz"),
        "phase9f_oof_sha256": _sha256_file(root / "runs/phase9f/oof_predictions_9f_sealed.csv"),
        "phase9d_routed_sha256": _sha256_file(root / "runs/phase9d/routed_predictions_sealed.json"),
    }
    (DOCS_9G / "phase9g_protocol_lock.json").write_text(json.dumps(lock, indent=2), encoding="utf-8")
    return lock


@torch.no_grad()
def _extract_normal_fp_features(
    root: Path,
    fp_items: List[Dict[str, Any]],
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Extract F0 (full) and F2 (S0_58-guided crop) ResNet-50 features for the 16 normal FPs."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = timm.create_model("resnet50", pretrained=True, num_classes=0).to(device)
    backbone.eval()
    tf = PairedTransform(profile="test", image_size=224)

    p1 = json.loads((root / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    by_sid = {str(s["sample_id"]): s for s in p1["samples"]}

    maps_by_oid: Dict[str, np.ndarray] = {}
    cats_needed = {it["true_category"] for it in fp_items}
    for cat in cats_needed:
        with np.load(root / "runs/phase9a2/predictions" / f"{cat}_replay.npz", allow_pickle=False) as z:
            for oid, m in zip(z["opaque_id"], z["maps_448"]):
                maps_by_oid[str(oid)] = m

    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for it in fp_items:
        sid = it["sample_id"]
        oid = it["opaque_id"]
        img_path = root / "mvtec_anomaly_detection" / str(by_sid[sid]["image_path"])
        with Image.open(img_path) as im:
            pil_rgb = im.convert("RGB")
        orig_w, orig_h = pil_rgb.size
        f2_box = compute_s058_guided_crop(maps_by_oid[oid], (orig_h, orig_w))
        crop_f2 = pil_rgb.crop(f2_box)
        t_full, _, _ = tf(pil_rgb, None)
        t_f2, _, _ = tf(crop_f2, None)
        batch = torch.stack([t_full, t_f2]).to(device)
        feats = backbone(batch).detach().cpu().numpy().astype(np.float32)
        out[sid] = (feats[0], np.concatenate([feats[0], feats[1]], axis=0))
    return out


def run_phase9g(root: Path = ROOT) -> Dict[str, Any]:
    DOCS_9G.mkdir(parents=True, exist_ok=True)
    RUNS_9G.mkdir(parents=True, exist_ok=True)
    lock = lock_phase9g_protocol(root=root)

    # 1. Load Phase 9F sealed features & OOF predictions (1,228 defects)
    oof_9f = list(csv.DictReader((root / "runs/phase9f/oof_predictions_9f_sealed.csv").open("r", encoding="utf-8")))
    oof_by_sid = {r["sample_id"]: r for r in oof_9f}
    with np.load(root / "runs/phase9f/opaque_features_sealed.npz", allow_pickle=False) as z:
        z_oids = [str(x) for x in z["opaque_id"]]
        z_cats = np.asarray([str(x) for x in z["category"]])
        X_full = z["X_full"].astype(np.float32)
        X_f2 = np.concatenate([X_full, z["X_f2"].astype(np.float32)], axis=1)

    opaque_map = json.loads((root / "docs/phase9a2/opaque_id_map.json").read_text(encoding="utf-8"))
    oid_to_sid = {str(e["opaque_id"]): str(e["sample_id"]) for cat in ELIGIBLE_14 for e in opaque_map[cat]}
    sid_to_idx = {oid_to_sid[oid]: i for i, oid in enumerate(z_oids)}

    folds = np.asarray([int(oof_by_sid[oid_to_sid[oid]]["fold"]) for oid in z_oids], dtype=np.int32)
    labels = np.asarray([str(oof_by_sid[oid_to_sid[oid]]["true_class"]) for oid in z_oids])

    # 2. Identify the 1,189-alarm population from Phase 9D
    routed_9d = json.loads((root / "runs/phase9d/routed_predictions_sealed.json").read_text(encoding="utf-8"))
    p5b = {r["sample_id"]: r for r in csv.DictReader((root / "runs/phase5b/live_vs_archive_parity.csv").open("r", encoding="utf-8"))}

    normal_fps: List[Dict[str, Any]] = []
    misroute_item: Dict[str, Any] | None = None
    for oid, rec in routed_9d.items():
        if rec["routed_pred"] != 1:
            continue
        sid = oid_to_sid[oid]
        tc = p5b[sid]["true_category"]
        if p5b[sid]["status"] != "anomalous":
            normal_fps.append({"opaque_id": oid, "sample_id": sid, "true_category": tc, "pred_category": rec["predicted_product"]})
        elif rec["predicted_product"] != tc:
            misroute_item = {"opaque_id": oid, "sample_id": sid, "true_category": tc, "pred_category": rec["predicted_product"]}

    assert len(normal_fps) == 16 and misroute_item is not None
    # Deterministic fold assignment for the 16 normal FPs (each in exactly one outer fold)
    fp_by_cat = defaultdict(list)
    for it in sorted(normal_fps, key=lambda x: x["sample_id"]):
        fp_by_cat[it["pred_category"]].append(it)
    for cat, items in fp_by_cat.items():
        for k, it in enumerate(items):
            it["fold"] = k % 5

    fp_feats = _extract_normal_fp_features(root, normal_fps)

    # 3. Run nested group-disjoint CV for F0 and F2, verifying exact 9F outer OOF parity
    arm_feats = {"F0": X_full, "F2": X_f2}
    alarm_records: Dict[str, Dict[str, Dict[str, Any]]] = {"F0": {}, "F2": {}}
    parity_checks = {"F0": 0, "F2": 0}
    cutoffs_log: List[Dict[str, Any]] = []

    mis_idx = sid_to_idx[misroute_item["sample_id"]]
    mis_fold = int(folds[mis_idx])

    for cat in ELIGIBLE_14:
        cat_idx = np.flatnonzero(z_cats == cat)
        for outer_fold in range(5):
            outer_tr = cat_idx[folds[cat_idx] != outer_fold]
            outer_va = cat_idx[folds[cat_idx] == outer_fold]

            for arm_name, X in arm_feats.items():
                # Inner CV on outer_tr ONLY to select margin cutoff
                inner_margins: List[np.ndarray] = []
                inner_correct: List[np.ndarray] = []
                inner_folds = sorted({int(folds[i]) for i in outer_tr})
                for infold in inner_folds:
                    in_tr = outer_tr[folds[outer_tr] != infold]
                    in_va = outer_tr[folds[outer_tr] == infold]
                    sc_in = StandardScaler().fit(X[in_tr])
                    clf_in = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42)
                    clf_in.fit(sc_in.transform(X[in_tr]), labels[in_tr])
                    p_in = clf_in.predict(sc_in.transform(X[in_va]))
                    df_in = clf_in.decision_function(sc_in.transform(X[in_va]))
                    inner_margins.append(decision_margin_from_scores(df_in))
                    inner_correct.append((p_in == labels[in_va]).astype(np.int32))

                cutoff = select_inner_oof_cutoff(
                    np.concatenate(inner_margins),
                    np.concatenate(inner_correct),
                    target_precision=0.90,
                )

                # Fit outer classifier on outer_tr, evaluate outer_va
                sc_out = StandardScaler().fit(X[outer_tr])
                clf_out = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42)
                clf_out.fit(sc_out.transform(X[outer_tr]), labels[outer_tr])

                p_va = clf_out.predict(sc_out.transform(X[outer_va]))
                df_va = clf_out.decision_function(sc_out.transform(X[outer_va]))
                m_va = decision_margin_from_scores(df_va)

                for pos, pred_cls, marg in zip(outer_va, p_va, m_va):
                    sid = oid_to_sid[z_oids[int(pos)]]
                    if str(pred_cls) == oof_by_sid[sid][f"{arm_name}_pred"]:
                        parity_checks[arm_name] += 1
                    r9f = oof_by_sid[sid]
                    if int(r9f["e3_det"]) == 1 and r9f["e3_pred_product"] == cat:
                        displayed = bool(marg >= cutoff)
                        alarm_records[arm_name][sid] = {
                            "sample_id": sid,
                            "kind": "correctly_routed_defect",
                            "true_category": cat,
                            "pred_category": cat,
                            "fold": outer_fold,
                            "true_class": r9f["true_class"],
                            "pred_type": str(pred_cls),
                            "margin": float(marg),
                            "cutoff": cutoff,
                            "displayed": displayed,
                            "correct_if_displayed": bool(displayed and str(pred_cls) == r9f["true_class"]),
                        }

                # Evaluate normal FPs assigned to (cat, outer_fold)
                for fp_it in [x for x in fp_by_cat.get(cat, []) if x["fold"] == outer_fold]:
                    sid = fp_it["sample_id"]
                    x_fp = fp_feats[sid][0 if arm_name == "F0" else 1].reshape(1, -1)
                    p_fp = str(clf_out.predict(sc_out.transform(x_fp))[0])
                    m_fp = float(decision_margin_from_scores(clf_out.decision_function(sc_out.transform(x_fp)))[0])
                    displayed = bool(m_fp >= cutoff)
                    alarm_records[arm_name][sid] = {
                        "sample_id": sid,
                        "kind": "normal_false_alarm",
                        "true_category": fp_it["true_category"],
                        "pred_category": cat,
                        "fold": outer_fold,
                        "true_class": "__NORMAL__",
                        "pred_type": p_fp,
                        "margin": m_fp,
                        "cutoff": cutoff,
                        "displayed": displayed,
                        "correct_if_displayed": False,
                    }

                # Evaluate misrouted defect under predicted product (metal_nut) at mis_fold
                if cat == misroute_item["pred_category"] and outer_fold == mis_fold:
                    sid = misroute_item["sample_id"]
                    x_mis = X[mis_idx : mis_idx + 1]
                    p_mis = str(clf_out.predict(sc_out.transform(x_mis))[0])
                    m_mis = float(decision_margin_from_scores(clf_out.decision_function(sc_out.transform(x_mis)))[0])
                    displayed = bool(m_mis >= cutoff)
                    alarm_records[arm_name][sid] = {
                        "sample_id": sid,
                        "kind": "misrouted_defect",
                        "true_category": misroute_item["true_category"],
                        "pred_category": cat,
                        "fold": outer_fold,
                        "true_class": oof_by_sid[sid]["true_class"],
                        "pred_type": p_mis,
                        "margin": m_mis,
                        "cutoff": cutoff,
                        "displayed": displayed,
                        "correct_if_displayed": False,
                    }

                cutoffs_log.append({
                    "arm": arm_name,
                    "category": cat,
                    "outer_fold": outer_fold,
                    "cutoff": None if np.isinf(cutoff) else cutoff,
                    "abstain_all": bool(np.isinf(cutoff)),
                })

    assert parity_checks["F0"] == 1228 and parity_checks["F2"] == 1228, f"Parity mismatch: {parity_checks}"
    assert len(alarm_records["F0"]) == 1189 and len(alarm_records["F2"]) == 1189

    # Save source-level outcomes
    out_rows = []
    for sid in sorted(alarm_records["F2"].keys()):
        r0, r2 = alarm_records["F0"][sid], alarm_records["F2"][sid]
        out_rows.append({
            "sample_id": sid,
            "kind": r2["kind"],
            "true_category": r2["true_category"],
            "pred_category": r2["pred_category"],
            "fold": r2["fold"],
            "true_class": r2["true_class"],
            "F0_pred_type": r0["pred_type"],
            "F0_margin": round(r0["margin"], 6),
            "F0_cutoff": "" if np.isinf(r0["cutoff"]) else round(r0["cutoff"], 6),
            "F0_displayed": r0["displayed"],
            "F0_correct": r0["correct_if_displayed"],
            "F2_pred_type": r2["pred_type"],
            "F2_margin": round(r2["margin"], 6),
            "F2_cutoff": "" if np.isinf(r2["cutoff"]) else round(r2["cutoff"], 6),
            "F2_displayed": r2["displayed"],
            "F2_correct": r2["correct_if_displayed"],
        })
    with (DOCS_9G / "source_level_display_outcomes.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)

    summary = _summarize_phase9g(alarm_records, parity_checks, cutoffs_log, lock)
    (DOCS_9G / "phase9g_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _summarize_phase9g(
    alarm_records: Dict[str, Dict[str, Dict[str, Any]]],
    parity_checks: Dict[str, int],
    cutoffs_log: List[Dict[str, Any]],
    lock: Dict[str, Any],
) -> Dict[str, Any]:
    sids = sorted(alarm_records["F2"].keys())
    arms_out: Dict[str, Any] = {}
    for arm in ("F0", "F2"):
        recs = [alarm_records[arm][s] for s in sids]
        disp = [r for r in recs if r["displayed"]]
        corr = [r for r in disp if r["correct_if_displayed"]]
        norm_disp = [r for r in disp if r["kind"] == "normal_false_alarm"]
        mis_disp = [r for r in disp if r["kind"] == "misrouted_defect"]
        lso_recs = [r for r in recs if r["true_category"] != "screw"]
        lso_disp = [r for r in lso_recs if r["displayed"]]
        lso_corr = [r for r in lso_disp if r["correct_if_displayed"]]
        prec = len(corr) / len(disp) if disp else 0.0
        cov = len(disp) / 1189.0
        arms_out[arm] = {
            "all_alarms": 1189,
            "displayed_count": len(disp),
            "abstained_count": 1189 - len(disp),
            "alarm_coverage": cov,
            "correct_displayed_count": len(corr),
            "precision_among_displayed": prec,
            "correct_over_1228_defects": len(corr) / 1228.0,
            "wrong_names_on_16_normals": len(norm_disp),
            "wrong_names_on_1_misroute": len(mis_disp),
            "leave_screw_out_displayed": len(lso_disp),
            "leave_screw_out_correct": len(lso_corr),
            "leave_screw_out_precision": len(lso_corr) / len(lso_disp) if lso_disp else 0.0,
            "exploratory_screen_90_at_50_pass": bool(prec >= 0.90 and cov >= 0.50),
        }

    # Per-product table
    by_cat = defaultdict(list)
    for s in sids:
        by_cat[alarm_records["F2"][s]["pred_category"]].append(s)
    prod_rows = []
    for cat in sorted(by_cat):
        csids = by_cat[cat]
        row: Dict[str, Any] = {"category": cat, "n_alarms": len(csids)}
        for arm in ("F0", "F2"):
            crecs = [alarm_records[arm][s] for s in csids]
            cdisp = [r for r in crecs if r["displayed"]]
            ccorr = [r for r in cdisp if r["correct_if_displayed"]]
            row[f"{arm}_disp"] = len(cdisp)
            row[f"{arm}_cov"] = round(len(cdisp) / len(csids), 4)
            row[f"{arm}_corr"] = len(ccorr)
            row[f"{arm}_prec"] = round(len(ccorr) / len(cdisp), 4) if cdisp else 0.0
        prod_rows.append(row)
    with (DOCS_9G / "per_product_table.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(prod_rows[0].keys()))
        w.writeheader()
        w.writerows(prod_rows)

    # 2,000 paired source bootstrap replicates stratified by (pred_category, kind)
    rng = np.random.default_rng(42)
    strata = defaultdict(list)
    for i, s in enumerate(sids):
        r = alarm_records["F2"][s]
        strata[(r["pred_category"], r["kind"])].append(i)
    strata_arrs = [np.asarray(v, dtype=np.int64) for v in strata.values()]

    f0_d = np.asarray([1 if alarm_records["F0"][s]["displayed"] else 0 for s in sids], dtype=np.float64)
    f0_c = np.asarray([1 if alarm_records["F0"][s]["correct_if_displayed"] else 0 for s in sids], dtype=np.float64)
    f2_d = np.asarray([1 if alarm_records["F2"][s]["displayed"] else 0 for s in sids], dtype=np.float64)
    f2_c = np.asarray([1 if alarm_records["F2"][s]["correct_if_displayed"] else 0 for s in sids], dtype=np.float64)

    f2_prec_b, f2_cov_b, d_cov_b, d_corr_b = [], [], [], []
    for _ in range(2000):
        bi = np.concatenate([a[rng.integers(0, len(a), size=len(a))] for a in strata_arrs])
        d2 = f2_d[bi].sum()
        c2 = f2_c[bi].sum()
        d0 = f0_d[bi].sum()
        c0 = f0_c[bi].sum()
        f2_prec_b.append(c2 / d2 if d2 > 0 else 0.0)
        f2_cov_b.append(d2 / 1189.0)
        d_cov_b.append((d2 - d0) / 1189.0)
        d_corr_b.append((c2 - c0) / 1228.0)

    def _ci(arr):
        a = np.asarray(arr, dtype=np.float64)
        return {"mean": float(a.mean()), "ci95_low": float(np.percentile(a, 2.5)), "ci95_high": float(np.percentile(a, 97.5))}

    return {
        "locks": lock,
        "parity_checks_1228": parity_checks,
        "arms": arms_out,
        "per_product": prod_rows,
        "bootstrap_2000_stratified": {
            "F2_precision": _ci(f2_prec_b),
            "F2_coverage": _ci(f2_cov_b),
            "F2_minus_F0_coverage": _ci(d_cov_b),
            "F2_minus_F0_correct_over_1228": _ci(d_corr_b),
        },
        "peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 ** 2), 3),
    }


if __name__ == "__main__":
    out = run_phase9g()
    print(json.dumps({
        "parity_checks_1228": out["parity_checks_1228"],
        "arms": out["arms"],
        "bootstrap_2000_stratified": out["bootstrap_2000_stratified"],
        "peak_rss_gib": out["peak_rss_gib"],
    }, indent=2))

