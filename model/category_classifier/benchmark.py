"""End-to-end Stage 1 benchmarking, calibration, model selection, and frozen evaluation."""

import csv
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import sklearn
import timm
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))

from model.category_classifier.cache import EmbeddingCache
from model.category_classifier.calibration import TemperatureScaler, select_rejection_threshold
from model.category_classifier.features import Stage1FeatureExtractor, get_preprocessing_hash
from model.category_classifier.metrics import (
    compute_closed_set_metrics,
    compute_ece_and_brier,
    compute_open_set_metrics,
)
from model.category_classifier.openset import OpenSetScorer
from model.data.split_manager import SplitManager


class CosinePrototypeEstimator:
    """Nearest-centroid cosine prototype classifier with temperature-scaled logits."""

    def __init__(self, scale: float = 20.0) -> None:
        self.scale = scale
        self.classes_: Optional[np.ndarray] = None
        self.centroids_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "CosinePrototypeEstimator":
        self.classes_ = np.sort(np.unique(y))
        cents = []
        for c in self.classes_:
            mu = X[y == c].mean(axis=0)
            mu = mu / (np.linalg.norm(mu) + 1e-12)
            cents.append(mu)
        self.centroids_ = np.stack(cents, axis=0)
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
        return (Xn @ self.centroids_.T) * self.scale

    def predict(self, X: np.ndarray) -> np.ndarray:
        logits = self.decision_function(X)
        return self.classes_[np.argmax(logits, axis=1)]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits = self.decision_function(X)
        z = logits - np.max(logits, axis=1, keepdims=True)
        e = np.exp(z)
        return e / np.sum(e, axis=1, keepdims=True)


def _fit_head(
    head_type: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    normalize_l2: bool = True,
    C: float = 1.0,
    seed: int = 42,
) -> Tuple[Any, Optional[StandardScaler], bool]:
    scaler = None
    if normalize_l2:
        X_proc = X_train / (np.linalg.norm(X_train, axis=1, keepdims=True) + 1e-12)
    else:
        scaler = StandardScaler().fit(X_train)
        X_proc = scaler.transform(X_train)

    if head_type == "logreg":
        clf = LogisticRegression(C=C, max_iter=1000, random_state=seed)
        clf.fit(X_proc, y_train)
    elif head_type == "linear_svm":
        clf = LinearSVC(C=C, max_iter=5000, random_state=seed)
        clf.fit(X_proc, y_train)
    elif head_type == "cosine_prototype":
        clf = CosinePrototypeEstimator(scale=20.0).fit(X_proc, y_train)
    else:
        raise ValueError(f"Unknown head_type: {head_type}")
    return clf, scaler, normalize_l2


def _transform_X(X: np.ndarray, scaler: Optional[StandardScaler], normalize_l2: bool) -> np.ndarray:
    if normalize_l2:
        return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    return scaler.transform(X) if scaler is not None else X


def _get_logits_and_probs(clf: Any, Xp: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    logits = clf.decision_function(Xp) if hasattr(clf, "decision_function") else None
    probs = clf.predict_proba(Xp) if hasattr(clf, "predict_proba") else None
    return logits, probs


def run_phase2_experiments() -> None:
    dataset_root = ROOT_DIR / "mvtec_anomaly_detection"
    m_closed = SplitManager.load_manifest(ROOT_DIR / "model/data/manifests/v1/r_closed_stage1_mvtec_ad1.json")
    m_open = SplitManager.load_manifest(ROOT_DIR / "model/data/manifests/v1/r_open_stage1_mvtec_ad1.json")

    cache = EmbeddingCache(ROOT_DIR / "runs/phase2/cache")
    docs_dir = ROOT_DIR / "docs/phase2"
    art_dir = ROOT_DIR / "runs/phase2/artifacts"
    docs_dir.mkdir(parents=True, exist_ok=True)
    art_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbones = ["resnet50", "swin_tiny", "mobilenetv3_small", "cnn_swin_combined"]
    extractors: Dict[str, Stage1FeatureExtractor] = {
        bk: Stage1FeatureExtractor(backbone_key=bk, feature_mode="final_gap", pretrained=True)
        for bk in backbones
    }

    # -------------------------------------------------------------------------
    # STEP 1: Extract ONLY permitted train/val/calib/dev_unknown embeddings
    # -------------------------------------------------------------------------
    print("=== [1/5] Extracting permitted train/val/calib/dev_unknown embeddings ===")
    closed_embs: Dict[str, Dict[str, Tuple[np.ndarray, Dict[str, Any]]]] = {}
    open_embs: Dict[str, Dict[str, Tuple[np.ndarray, Dict[str, Any]]]] = {}

    for bk, ext in extractors.items():
        closed_embs[bk] = {}
        for sp in ("train", "val", "calib"):
            closed_embs[bk][sp] = cache.get_or_extract(ext, m_closed, dataset_root, sp, device, batch_size=16)
        open_embs[bk] = {}
        for sp in ("known_train", "known_val", "known_calib", "dev_unknown"):
            open_embs[bk][sp] = cache.get_or_extract(ext, m_open, dataset_root, sp, device, batch_size=16)

    # -------------------------------------------------------------------------
    # STEP 2: Benchmark Closed-Set Classifiers on R-CLOSED (val)
    # -------------------------------------------------------------------------
    print("=== [2/5] Benchmarking classifiers on R-CLOSED val ===")
    closed_classes = sorted(set(closed_embs["resnet50"]["train"][1]["categories"]))
    c_to_idx = {c: i for i, c in enumerate(closed_classes)}
    c_y_train = np.array([c_to_idx[c] for c in closed_embs["resnet50"]["train"][1]["categories"]])
    c_y_val = np.array([c_to_idx[c] for c in closed_embs["resnet50"]["val"][1]["categories"]])
    c_y_calib = np.array([c_to_idx[c] for c in closed_embs["resnet50"]["calib"][1]["categories"]])

    bench_rows: List[Dict[str, Any]] = []
    best_closed_candidate: Optional[Dict[str, Any]] = None

    for bk in backbones:
        X_tr, meta_tr = closed_embs[bk]["train"]
        X_va, _ = closed_embs[bk]["val"]
        for head in ("logreg", "linear_svm", "cosine_prototype"):
            for norm_l2 in (True, False):
                if head == "cosine_prototype" and not norm_l2:
                    continue
                clf, scaler, l2 = _fit_head(head, X_tr, c_y_train, normalize_l2=norm_l2, C=1.0, seed=42)
                Xp_va = _transform_X(X_va, scaler, l2)
                y_pred = clf.predict(Xp_va)
                _, probs = _get_logits_and_probs(clf, Xp_va)
                met = compute_closed_set_metrics(c_y_val, y_pred, probs=probs, class_names=closed_classes)
                row = {
                    "backbone": bk,
                    "head": head,
                    "l2_norm": norm_l2,
                    "embedding_dim": int(X_tr.shape[1]),
                    "backbone_params": int(meta_tr["backbone_params"]),
                    "val_accuracy": met["accuracy"],
                    "val_macro_f1": met["macro_f1"],
                    "val_top3_accuracy": met["top3_accuracy"],
                    "extract_sec_train": meta_tr["extraction_seconds"],
                    "peak_vram_mb": meta_tr["peak_vram_mb"],
                }
                bench_rows.append(row)

    with open(docs_dir / "classifier_benchmark.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(bench_rows[0].keys()))
        w.writeheader()
        w.writerows(bench_rows)

    # Predeclared selection rule:
    # 1. Filter candidates within 0.005 Macro-F1 of max validation Macro-F1.
    # 2. Among practically equivalent candidates, prefer simplest/smallest backbone (lowest backbone_params).
    max_f1 = max(r["val_macro_f1"] for r in bench_rows)
    near_top = [r for r in bench_rows if r["val_macro_f1"] >= max_f1 - 0.005]
    # Prefer probabilistic heads (logreg / cosine_prototype) if tied
    selected_closed_row = sorted(
        near_top,
        key=lambda r: (r["backbone_params"], 0 if r["head"] == "logreg" else 1, -r["val_macro_f1"]),
    )[0]
    print("Selected closed-set candidate:", selected_closed_row)

    # Refit selected closed-set head + temperature scaling on calib
    sel_bk = selected_closed_row["backbone"]
    clf_c, scaler_c, l2_c = _fit_head(
        selected_closed_row["head"],
        closed_embs[sel_bk]["train"][0],
        c_y_train,
        normalize_l2=selected_closed_row["l2_norm"],
    )
    Xp_cal = _transform_X(closed_embs[sel_bk]["calib"][0], scaler_c, l2_c)
    logits_cal, _ = _get_logits_and_probs(clf_c, Xp_cal)
    temp_scaler_c = TemperatureScaler()
    if logits_cal is not None:
        temp_scaler_c.fit(logits_cal, c_y_calib)

    # -------------------------------------------------------------------------
    # STEP 3: Open-Set Benchmarking on R-OPEN (known_val + known_calib vs dev_unknown)
    # -------------------------------------------------------------------------
    print("=== [3/5] Benchmarking open-set methods on R-OPEN dev_unknown ===")
    open_classes = sorted(set(open_embs["resnet50"]["known_train"][1]["categories"]))
    o_to_idx = {c: i for i, c in enumerate(open_classes)}
    o_y_tr = np.array([o_to_idx[c] for c in open_embs["resnet50"]["known_train"][1]["categories"]])
    o_y_va = np.array([o_to_idx[c] for c in open_embs["resnet50"]["known_val"][1]["categories"]])
    o_y_cal = np.array([o_to_idx[c] for c in open_embs["resnet50"]["known_calib"][1]["categories"]])

    os_rows: List[Dict[str, Any]] = []
    for bk in backbones:
        X_otr = open_embs[bk]["known_train"][0]
        X_ova = open_embs[bk]["known_val"][0]
        X_ocal = open_embs[bk]["known_calib"][0]
        X_odev = open_embs[bk]["dev_unknown"][0]

        clf_o, scaler_o, l2_o = _fit_head("logreg", X_otr, o_y_tr, normalize_l2=True)
        Xp_otr = _transform_X(X_otr, scaler_o, l2_o)
        Xp_ova = _transform_X(X_ova, scaler_o, l2_o)
        Xp_ocal = _transform_X(X_ocal, scaler_o, l2_o)
        Xp_odev = _transform_X(X_odev, scaler_o, l2_o)

        scorer = OpenSetScorer(reg_cov=1e-2).fit(Xp_otr, o_y_tr)
        logits_ocal, _ = _get_logits_and_probs(clf_o, Xp_ocal)
        ts_o = TemperatureScaler()
        if logits_ocal is not None:
            ts_o.fit(logits_ocal, o_y_cal)

        logits_ova, _ = _get_logits_and_probs(clf_o, Xp_ova)
        logits_odev, _ = _get_logits_and_probs(clf_o, Xp_odev)
        probs_ova = ts_o.predict_proba(logits_ova)
        probs_ocal = ts_o.predict_proba(logits_ocal)
        probs_odev = ts_o.predict_proba(logits_odev)
        y_pred_ova = clf_o.predict(Xp_ova)

        for method in OpenSetScorer.METHODS:
            s_cal, direction = scorer.score(method, Xp_ocal, probs=probs_ocal, logits=logits_ocal, temperature=ts_o.temperature)
            s_va, _ = scorer.score(method, Xp_ova, probs=probs_ova, logits=logits_ova, temperature=ts_o.temperature)
            s_dev, _ = scorer.score(method, Xp_odev, probs=probs_odev, logits=logits_odev, temperature=ts_o.temperature)

            for target_acc in (0.90, 0.95, 0.99):
                th_info = select_rejection_threshold(s_cal, s_dev, direction, target_known_acceptance=target_acc)
                om = compute_open_set_metrics(s_va, s_dev, o_y_va, y_pred_ova, th_info["threshold"], direction)
                os_rows.append({
                    "backbone": bk,
                    "method": method,
                    "score_direction": direction,
                    "target_known_acc": target_acc,
                    "threshold": th_info["threshold"],
                    "unknown_auroc": om["unknown_auroc"],
                    "unknown_aupr": om["unknown_aupr"],
                    "fpr_at_95_unknown_tpr": om["fpr_at_95_unknown_tpr"],
                    "oscr_auc": om["oscr_auc"],
                    "dev_unknown_recall": om["unknown_recall"],
                    "val_known_frr": om["known_false_rejection_rate"],
                })

    with open(docs_dir / "openset_benchmark.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(os_rows[0].keys()))
        w.writeheader()
        w.writerows(os_rows)

    # Select best open-set configuration at 95% known acceptance on dev_unknown
    cand_95 = [r for r in os_rows if abs(r["target_known_acc"] - 0.95) < 1e-6]
    selected_open_row = sorted(
        cand_95,
        key=lambda r: (-r["unknown_auroc"], -r["oscr_auc"], extractors[r["backbone"]].num_backbone_params),
    )[0]
    print("Selected open-set candidate:", selected_open_row)

    # Refit frozen open-set router
    o_bk = selected_open_row["backbone"]
    clf_open_fin, scaler_open_fin, l2_open_fin = _fit_head("logreg", open_embs[o_bk]["known_train"][0], o_y_tr, normalize_l2=True)
    Xp_otr_f = _transform_X(open_embs[o_bk]["known_train"][0], scaler_open_fin, l2_open_fin)
    Xp_ocal_f = _transform_X(open_embs[o_bk]["known_calib"][0], scaler_open_fin, l2_open_fin)
    scorer_fin = OpenSetScorer(reg_cov=1e-2).fit(Xp_otr_f, o_y_tr)
    logits_ocal_f, _ = _get_logits_and_probs(clf_open_fin, Xp_ocal_f)
    ts_open_fin = TemperatureScaler()
    ts_open_fin.fit(logits_ocal_f, o_y_cal)

    # -------------------------------------------------------------------------
    # STEP 4: Freeze & Save Artifacts BEFORE touching final test splits
    # -------------------------------------------------------------------------
    print("=== [4/5] Freezing and saving versioned Stage 1 artifacts ===")
    closed_reg_map = {c: int(closed_embs[sel_bk]["train"][1]["category_ids"][closed_embs[sel_bk]["train"][1]["categories"].index(c)]) for c in closed_classes}
    open_reg_map = {c: int(open_embs[o_bk]["known_train"][1]["category_ids"][open_embs[o_bk]["known_train"][1]["categories"].index(c)]) for c in open_classes}

    closed_artifact = {
        "artifact_version": "1.0",
        "protocol": "R-CLOSED",
        "backbone_key": sel_bk,
        "pretrained_id": extractors[sel_bk].spec["pretrained_id"],
        "feature_mode": "final_gap",
        "head_type": selected_closed_row["head"],
        "l2_norm": selected_closed_row["l2_norm"],
        "classifier": clf_c,
        "scaler": scaler_c,
        "temperature_scaler": temp_scaler_c,
        "class_names": closed_classes,
        "category_id_map": closed_reg_map,
        "preprocessing_hash": get_preprocessing_hash(224),
        "training_manifest_hash": m_closed["manifest_hash"],
        "calibration_manifest_hash": m_closed["manifest_hash"],
        "seed": 42,
        "validation_metrics": selected_closed_row,
        "dependencies": {"torch": torch.__version__, "timm": timm.__version__, "sklearn": sklearn.__version__, "python": platform.python_version()},
    }
    closed_art_path = art_dir / "closed_set_router.joblib"
    joblib.dump(closed_artifact, closed_art_path)

    open_artifact = {
        "artifact_version": "1.0",
        "protocol": "R-OPEN",
        "backbone_key": o_bk,
        "pretrained_id": extractors[o_bk].spec["pretrained_id"],
        "feature_mode": "final_gap",
        "head_type": "logreg",
        "l2_norm": True,
        "classifier": clf_open_fin,
        "scaler": scaler_open_fin,
        "temperature_scaler": ts_open_fin,
        "openset_scorer": scorer_fin,
        "novelty_method": selected_open_row["method"],
        "score_direction": selected_open_row["score_direction"],
        "rejection_threshold": float(selected_open_row["threshold"]),
        "class_names": open_classes,
        "category_id_map": open_reg_map,
        "dev_unknown_categories": m_open["dev_unknown_categories"],
        "preprocessing_hash": get_preprocessing_hash(224),
        "training_manifest_hash": m_open["manifest_hash"],
        "calibration_manifest_hash": m_open["manifest_hash"],
        "seed": 42,
        "validation_metrics": selected_open_row,
        "dependencies": {"torch": torch.__version__, "timm": timm.__version__, "sklearn": sklearn.__version__, "python": platform.python_version()},
    }
    open_art_path = art_dir / "open_set_router.joblib"
    joblib.dump(open_artifact, open_art_path)

    # -------------------------------------------------------------------------
    # STEP 5: Final Holdout Evaluation (test_final, known_test, eval_unknown)
    # -------------------------------------------------------------------------
    print("=== [5/5] Running frozen final evaluation on test_final / known_test / eval_unknown ===")
    X_ctest, meta_ctest = cache.get_or_extract(extractors[sel_bk], m_closed, dataset_root, "test_final", device, batch_size=16)
    c_y_test = np.array([c_to_idx[c] for c in meta_ctest["categories"]])
    c_stat_test = np.array(meta_ctest["statuses"])

    Xp_ctest = _transform_X(X_ctest, scaler_c, l2_c)
    c_pred_test = clf_c.predict(Xp_ctest)
    c_logits_test, _ = _get_logits_and_probs(clf_c, Xp_ctest)
    c_probs_test = temp_scaler_c.predict_proba(c_logits_test) if c_logits_test is not None else clf_c.predict_proba(Xp_ctest)

    closed_combined = compute_closed_set_metrics(c_y_test, c_pred_test, probs=c_probs_test, class_names=closed_classes)
    norm_mask = c_stat_test == "normal"
    anom_mask = c_stat_test == "anomalous"
    closed_normal = compute_closed_set_metrics(c_y_test[norm_mask], c_pred_test[norm_mask], probs=c_probs_test[norm_mask], class_names=closed_classes)
    closed_anom = compute_closed_set_metrics(c_y_test[anom_mask], c_pred_test[anom_mask], probs=c_probs_test[anom_mask], class_names=closed_classes)
    cal_eval = compute_ece_and_brier(c_y_test, c_probs_test)

    (docs_dir / "closed_set_results.json").write_text(json.dumps({
        "selected_model": selected_closed_row,
        "combined": closed_combined,
        "normal_only": closed_normal,
        "anomalous_only": closed_anom,
    }, indent=2), encoding="utf-8")
    (docs_dir / "confidence_calibration.json").write_text(json.dumps({
        "temperature": round(temp_scaler_c.temperature, 4),
        "held_out_test_final": cal_eval,
    }, indent=2), encoding="utf-8")

    # Open-set final evaluation
    X_okt, meta_okt = cache.get_or_extract(extractors[o_bk], m_open, dataset_root, "known_test", device, batch_size=16)
    X_oeu, meta_oeu = cache.get_or_extract(extractors[o_bk], m_open, dataset_root, "eval_unknown", device, batch_size=16)

    o_y_kt = np.array([o_to_idx[c] for c in meta_okt["categories"]])
    o_stat_kt = np.array(meta_okt["statuses"])
    Xp_okt = _transform_X(X_okt, scaler_open_fin, l2_open_fin)
    Xp_oeu = _transform_X(X_oeu, scaler_open_fin, l2_open_fin)

    pred_okt = clf_open_fin.predict(Xp_okt)
    l_okt, _ = _get_logits_and_probs(clf_open_fin, Xp_okt)
    l_oeu, _ = _get_logits_and_probs(clf_open_fin, Xp_oeu)
    p_okt = ts_open_fin.predict_proba(l_okt)
    p_oeu = ts_open_fin.predict_proba(l_oeu)

    s_okt, s_dir = scorer_fin.score(selected_open_row["method"], Xp_okt, probs=p_okt, logits=l_okt, temperature=ts_open_fin.temperature)
    s_oeu, _ = scorer_fin.score(selected_open_row["method"], Xp_oeu, probs=p_oeu, logits=l_oeu, temperature=ts_open_fin.temperature)
    th_fin = float(selected_open_row["threshold"])

    open_combined = compute_open_set_metrics(s_okt, s_oeu, o_y_kt, pred_okt, th_fin, s_dir)
    kn_norm = o_stat_kt == "normal"
    kn_anom = o_stat_kt == "anomalous"
    open_norm = compute_open_set_metrics(s_okt[kn_norm], s_oeu, o_y_kt[kn_norm], pred_okt[kn_norm], th_fin, s_dir)
    open_anom = compute_open_set_metrics(s_okt[kn_anom], s_oeu, o_y_kt[kn_anom], pred_okt[kn_anom], th_fin, s_dir)

    per_unk_cat = {}
    unk_cats_arr = np.array(meta_oeu["categories"])
    for uc in sorted(set(meta_oeu["categories"])):
        um = unk_cats_arr == uc
        per_unk_cat[uc] = compute_open_set_metrics(s_okt, s_oeu[um], o_y_kt, pred_okt, th_fin, s_dir)

    (docs_dir / "open_set_results.json").write_text(json.dumps({
        "selected_model": selected_open_row,
        "combined": open_combined,
        "known_normal_vs_unknown": open_norm,
        "known_anomalous_vs_unknown": open_anom,
        "per_unknown_category": per_unk_cat,
    }, indent=2), encoding="utf-8")

    # Artifact inventory with SHA-256
    art_inv = {}
    for name, p in [("closed_set_router", closed_art_path), ("open_set_router", open_art_path)]:
        art_inv[name] = {
            "path": str(p.relative_to(ROOT_DIR)),
            "size_bytes": p.stat().st_size,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        }
    (docs_dir / "artifact_inventory.json").write_text(json.dumps(art_inv, indent=2), encoding="utf-8")

    print("CLOSED-SET FINAL:", closed_combined["accuracy"], "Normal:", closed_normal["accuracy"], "Anom:", closed_anom["accuracy"])
    print("OPEN-SET FINAL:", "AUROC=", open_combined["unknown_auroc"], "UnkRecall=", open_combined["unknown_recall"], "KnownFRR=", open_combined["known_false_rejection_rate"])


if __name__ == "__main__":
    run_phase2_experiments()

