"""Phase 5B Tasks 1, 3, 4: Inventory, live-image parity benchmark (1,725 AD1 images), and demo bundle export."""
from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler

from model.stage5.ad1_live_pipeline import AD1LivePipeline
from model.stage5.phase5a_replay import resolve_ad1_image_path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
SCORE_ATOL = 1e-4


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_inventory() -> Dict[str, Any]:
    p1 = json.loads((ROOT_DIR / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    art_inv = json.loads((ROOT_DIR / "docs/phase2/artifact_inventory.json").read_text(encoding="utf-8"))
    bank_inv = json.loads((ROOT_DIR / "docs/phase3f1/bank_inventory.json").read_text(encoding="utf-8"))
    cal_lock = json.loads((ROOT_DIR / "docs/phase4a/p0_per_category_calibration_lock.json").read_text(encoding="utf-8"))
    cv_m = json.loads((ROOT_DIR / "docs/phase4a/phase4a_cv_manifest.json").read_text(encoding="utf-8"))

    cat_id_map = sorted({(s["category"], int(s["category_id"])) for s in p1["samples"]}, key=lambda x: x[1])
    assert len(cat_id_map) == 15
    assert len(bank_inv["banks"]) == 15
    for b in bank_inv["banks"]:
        bp = ROOT_DIR / f"runs/phase3f1/banks/{b['category']}_bank.pt"
        assert _sha256_file(bp) == b["file_sha256"]

    router_p = ROOT_DIR / art_inv["closed_set_router"]["path"]
    assert _sha256_file(router_p) == art_inv["closed_set_router"]["sha256"]

    emb_p = ROOT_DIR / "runs/phase4a/embeddings_cache.npz"
    inv = {
        "dataset": "mvtec_ad1",
        "products_15": [{"category": c, "category_id": cid} for c, cid in cat_id_map],
        "stage1_router": art_inv["closed_set_router"],
        "stage2_p0_banks": {
            "count": len(bank_inv["banks"]),
            "total_disk_mb": bank_inv["total_bank_disk_mb"],
            "banks": bank_inv["banks"],
        },
        "stage2_calibration_lock": {
            "path": "docs/phase4a/p0_per_category_calibration_lock.json",
            "sha256": _sha256_file(ROOT_DIR / "docs/phase4a/p0_per_category_calibration_lock.json"),
            "comparison_operator": cal_lock["comparison_operator"],
            "quantile_method": cal_lock["quantile_method"],
        },
        "stage3_phase4a_artifacts": {
            "fold_models_saved_originally": False,
            "reconstructed_from": "runs/phase4a/embeddings_cache.npz + docs/phase4a/phase4a_cv_manifest.json",
            "embeddings_cache_sha256": _sha256_file(emb_p),
            "cv_manifest_hash": cv_m["manifest_hash"],
            "oof_predictions_sha256": _sha256_file(ROOT_DIR / "docs/phase4a/oof_predictions.csv"),
        },
    }
    (ROOT_DIR / "docs/phase5b/model_inventory.json").write_text(json.dumps(inv, indent=2), encoding="utf-8")
    return inv


def reconstruct_fold_classifiers() -> Tuple[Dict[Tuple[str, int], Dict[str, Any]], Dict[str, Any], np.ndarray, List[Dict[str, Any]]]:
    cv_m = json.loads((ROOT_DIR / "docs/phase4a/phase4a_cv_manifest.json").read_text(encoding="utf-8"))
    oof_df = pd.read_csv(ROOT_DIR / "docs/phase4a/oof_predictions.csv")
    cache = np.load(ROOT_DIR / "runs/phase4a/embeddings_cache.npz", allow_pickle=False)
    assert str(cache["cv_manifest_hash"][0]) == cv_m["manifest_hash"]

    anom_samples = cv_m["samples"]
    X_full_all = cache["anom_full"]
    assert len(anom_samples) == len(X_full_all) == 1228

    cat_pos: Dict[str, List[int]] = defaultdict(list)
    for idx, s in enumerate(anom_samples):
        cat_pos[s["category"]].append(idx)

    fold_models: Dict[Tuple[str, int], Dict[str, Any]] = {}
    oof_reconstructed: Dict[str, str] = {}

    for cat, idxs in sorted(cat_pos.items()):
        classes = sorted({anom_samples[i]["defect_type"] for i in idxs})
        y = np.asarray([classes.index(anom_samples[i]["defect_type"]) for i in idxs])
        folds = np.asarray([int(anom_samples[i]["fold"]) for i in idxs])
        X = X_full_all[idxs]
        for f in range(5):
            tr_m = folds != f
            va_m = folds == f
            sc = StandardScaler().fit(X[tr_m])
            clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42)
            clf.fit(sc.transform(X[tr_m]), y[tr_m])
            fold_models[(cat, f)] = {"classes": classes, "scaler": sc, "classifier": clf}
            preds = clf.predict(sc.transform(X[va_m]))
            for k, loc_i in enumerate(np.where(va_m)[0]):
                sid = anom_samples[idxs[loc_i]]["sample_id"]
                oof_reconstructed[sid] = classes[int(preds[k])]

    # Verify 100% OOF parity with archived oof_predictions.csv
    for _, row in oof_df.iterrows():
        sid = row["sample_id"]
        assert oof_reconstructed[sid] == row["pred_full_image"], f"Fold reconstruction mismatch on {sid}"

    return fold_models, cv_m, X_full_all, anom_samples


def run_live_parity(fold_models: Dict[Tuple[str, int], Dict[str, Any]], cv_m: Dict[str, Any]) -> Dict[str, Any]:
    p1 = json.loads((ROOT_DIR / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    p1_test = {s["sample_id"]: s for s in p1["samples"] if s["experimental_split"] == "test_final"}
    cv_by_sid = {s["sample_id"]: s for s in cv_m["samples"]}
    arch_df = pd.read_csv(ROOT_DIR / "runs/phase5a/per_image_replay.csv").set_index("sample_id")

    pipe = AD1LivePipeline(classifier_bundle_path=None, max_resident_banks=15)
    rows = []
    t_start = time.perf_counter()

    for sid in sorted(p1_test.keys()):
        s = p1_test[sid]
        img_bytes = resolve_ad1_image_path(s["image_path"]).read_bytes()
        f = int(cv_by_sid[sid]["fold"]) if sid in cv_by_sid else 0
        override = {cat: fold_models[(cat, f)] for cat in {c for c, _ in fold_models.keys()}}

        out = pipe.predict(img_bytes, classifier_override=override, include_overlay=False, return_raw_map=False)
        arow = arch_df.loc[sid]
        score_diff = abs(float(out["detector_score"]) - float(arow["p0_score_used"]))
        route_match = int(out["predicted_product"] == arow["pred_category"])
        arch_det = int(arow["det_pred"])
        live_det = 1 if out["decision"] == "anomaly" else 0
        det_match = int(live_det == arch_det)
        arch_type_comparable = (
            str(arow["pred_defect_type"])
            if (arch_det == 1 and int(arow["eligible_for_typing"]) == 1 and str(arow["pred_defect_type"]) != "UNSUPPORTED_WRONG_ROUTE")
            else ""
        )
        type_match = int((out["defect_type"] or "") == arch_type_comparable)

        rows.append({
            "sample_id": sid,
            "true_category": s["category"],
            "status": s["status"],
            "true_defect": s.get("defect_type") or "",
            "live_pred_product": out["predicted_product"],
            "arch_pred_product": arow["pred_category"],
            "route_match": route_match,
            "live_score": out["detector_score"],
            "arch_score": float(arow["p0_score_used"]),
            "score_abs_diff": score_diff,
            "live_det": 1 if out["decision"] == "anomaly" else 0,
            "arch_det": int(arow["det_pred"]),
            "det_match": det_match,
            "live_defect_type": out["defect_type"] or "",
            "arch_defect_type": "" if pd.isna(arow["pred_defect_type"]) else str(arow["pred_defect_type"]),
            "type_match": type_match,
            "total_ms": out["stage_timings_ms"]["total_ms"],
        })

    elapsed_sec = time.perf_counter() - t_start
    df_par = pd.DataFrame(rows)
    df_par.to_csv(ROOT_DIR / "runs/phase5b/live_vs_archive_parity.csv", index=False)

    # Reconcile benchmark counts
    n_routes_ok = int((df_par["live_pred_product"] == df_par["true_category"]).sum())
    y_true_15 = (df_par["status"] == "anomalous").astype(int)
    y_pred_15 = df_par["live_det"].astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true_15, y_pred_15, labels=[0, 1]).ravel()

    elig_def = df_par[(df_par["true_category"] != "toothbrush") & (df_par["status"] == "anomalous")]
    wrong_route = int((elig_def["live_pred_product"] != elig_def["true_category"]).sum())
    missed = int(((elig_def["live_pred_product"] == elig_def["true_category"]) & (elig_def["live_det"] == 0)).sum())
    strict_ok = int(
        ((elig_def["live_pred_product"] == elig_def["true_category"]) & (elig_def["live_det"] == 1) & (elig_def["live_defect_type"] == elig_def["true_defect"])).sum()
    )
    mistyped = int(
        ((elig_def["live_pred_product"] == elig_def["true_category"]) & (elig_def["live_det"] == 1) & (elig_def["live_defect_type"] != elig_def["true_defect"])).sum()
    )
    elig_norm = df_par[(df_par["true_category"] != "toothbrush") & (df_par["status"] == "normal")]
    fa_14 = int(elig_norm["live_det"].sum())

    summary = {
        "total_images": 1725,
        "elapsed_sec": round(elapsed_sec, 2),
        "frozen_score_atol": SCORE_ATOL,
        "max_score_abs_diff": float(df_par["score_abs_diff"].max()),
        "route_mismatches_vs_archive": int((df_par["route_match"] == 0).sum()),
        "decision_mismatches_vs_archive": int((df_par["det_match"] == 0).sum()),
        "type_mismatches_vs_archive": int((df_par["type_match"] == 0).sum()),
        "reconciled_counts": {
            "correct_routes_15": n_routes_ok,
            "all_15_confusion": {"tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)},
            "eligible_defects_1228": {
                "strict_success": strict_ok,
                "detected_mistyped": mistyped,
                "correctly_routed_missed": missed,
                "incorrect_route": wrong_route,
            },
            "eligible_normals_455_false_alarms": fa_14,
        },
    }
    assert n_routes_ok == 1724
    assert (int(tp), int(fp), int(tn), int(fn)) == (914, 45, 422, 344)
    assert (strict_ok, mistyped, missed, wrong_route) == (594, 291, 342, 1)
    assert fa_14 == 42

    (ROOT_DIR / "docs/phase5b/parity_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def export_demo_bundle(cv_m: Dict[str, Any], X_full_all: np.ndarray, anom_samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    cat_pos: Dict[str, List[int]] = defaultdict(list)
    for idx, s in enumerate(anom_samples):
        cat_pos[s["category"]].append(idx)

    models: Dict[str, Dict[str, Any]] = {}
    training_ids: Dict[str, List[str]] = {}
    for cat, idxs in sorted(cat_pos.items()):
        classes = sorted({anom_samples[i]["defect_type"] for i in idxs})
        y = np.asarray([classes.index(anom_samples[i]["defect_type"]) for i in idxs])
        X = X_full_all[idxs]
        sc = StandardScaler().fit(X)
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42)
        clf.fit(sc.transform(X), y)
        models[cat] = {"classes": classes, "scaler": sc, "classifier": clf}
        training_ids[cat] = [anom_samples[i]["sample_id"] for i in idxs]

    bundle = {
        "bundle_version": "phase5b_ad1_demo_full_image_logreg_v1",
        "backbone": "timm/resnet50.a1_in1k (num_classes=0, 2048-d)",
        "preprocessing": "PairedTransform(profile='test', image_size=224)",
        "classifier_recipe": "StandardScaler + LogisticRegression(C=1.0, class_weight='balanced', max_iter=1000, random_state=42)",
        "source_cv_manifest_hash": cv_m["manifest_hash"],
        "validation_disclaimer": "594/1,228 reflects the exploratory 5-fold OOF replay (Phase 5A/5B), NOT independent validation of this all-data demo bundle.",
        "models": models,
        "training_source_ids": training_ids,
    }
    out_p = ROOT_DIR / "runs/phase5b/ad1_demo_defect_classifiers.joblib"
    joblib.dump(bundle, out_p, compress=3)
    loaded = joblib.load(out_p)

    # Save/load parity check
    for cat, idxs in cat_pos.items():
        X = X_full_all[idxs[:5]]
        p1 = models[cat]["classifier"].predict(models[cat]["scaler"].transform(X))
        p2 = loaded["models"][cat]["classifier"].predict(loaded["models"][cat]["scaler"].transform(X))
        assert np.array_equal(p1, p2), f"Save/load parity failed on {cat}"

    manifest = {
        "bundle_path": "runs/phase5b/ad1_demo_defect_classifiers.joblib",
        "bundle_sha256": _sha256_file(out_p),
        "bundle_size_mb": round(out_p.stat().st_size / (1024 * 1024), 3),
        "num_categories": len(models),
        "total_training_images": len(anom_samples),
        "save_load_parity_verified": True,
        "validation_disclaimer": bundle["validation_disclaimer"],
    }
    (ROOT_DIR / "docs/phase5b/demo_bundle_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    (ROOT_DIR / "docs/phase5b").mkdir(parents=True, exist_ok=True)
    (ROOT_DIR / "runs/phase5b").mkdir(parents=True, exist_ok=True)
    build_inventory()
    fold_models, cv_m, X_full_all, anom_samples = reconstruct_fold_classifiers()
    par = run_live_parity(fold_models, cv_m)
    man = export_demo_bundle(cv_m, X_full_all, anom_samples)
    print("=== PARITY SUMMARY ===")
    print(json.dumps(par, indent=2))
    print("=== DEMO BUNDLE ===")
    print(json.dumps(man, indent=2))


if __name__ == "__main__":
    main()

