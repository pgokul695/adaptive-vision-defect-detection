"""Phase 4A Section 3: Freeze deterministic 5-fold StratifiedGroupKFold supervised manifest & protocol."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from model.data.split_manager import SplitManager

ROOT_DIR = Path(__file__).resolve().parent.parent.parent


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main() -> None:
    docs_dir = ROOT_DIR / "docs/phase4a"
    docs_dir.mkdir(parents=True, exist_ok=True)

    p1 = SplitManager.load_manifest(ROOT_DIR / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json")
    anom = sorted(
        [s for s in p1["samples"] if s["experimental_split"] == "test_final" and s["status"] == "anomalous"],
        key=lambda x: str(x["sample_id"]),
    )

    by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for s in anom:
        by_cat[s["category"]].append(s)

    excluded = []
    cv_samples = []
    fold_summary = {}

    for cat in sorted(by_cat.keys()):
        recs = by_cat[cat]
        classes = sorted({r["defect_type"] for r in recs})
        if len(classes) < 2:
            excluded.append({
                "category": cat,
                "reason": "single_defect_class",
                "num_images": len(recs),
                "classes": classes,
            })
            continue

        y = np.asarray([classes.index(r["defect_type"]) for r in recs])
        groups = np.asarray([r["source_image_id"] for r in recs])
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

        fold_assign = np.full(len(recs), -1, dtype=int)
        for f_idx, (tr_idx, va_idx) in enumerate(sgkf.split(np.zeros(len(recs)), y, groups)):
            fold_assign[va_idx] = f_idx
            tr_classes = set(y[tr_idx].tolist())
            va_classes = set(y[va_idx].tolist())
            assert tr_classes == set(range(len(classes))), f"Missing train class in {cat} fold {f_idx}"
            assert va_classes == set(range(len(classes))), f"Missing val class in {cat} fold {f_idx}"
            assert set(groups[tr_idx]).isdisjoint(set(groups[va_idx])), f"Group leak in {cat} fold {f_idx}"

        assert np.all(fold_assign >= 0)
        for i, r in enumerate(recs):
            cv_samples.append({
                "sample_id": r["sample_id"],
                "source_image_id": r["source_image_id"],
                "category": cat,
                "category_id": int(r["category_id"]),
                "defect_type": r["defect_type"],
                "namespaced_label": f"mvtec_ad1:{cat}:{r['defect_type']}",
                "fold": int(fold_assign[i]),
                "image_path": r["image_path"],
                "mask_path": r["mask_path"],
            })
        fold_summary[cat] = {
            "num_images": len(recs),
            "num_classes": len(classes),
            "n_folds": 5,
            "class_counts": dict(sorted(Counter(r["defect_type"] for r in recs).items())),
        }

    manifest_out = {
        "protocol": "PHASE4A_EXPLORATORY_SUPERVISED_CV",
        "source_manifest": "model/data/manifests/v1/p1_one_class_mvtec_ad1.json",
        "source_manifest_hash": p1["manifest_hash"],
        "prior_exposure_disclosure": "MVTec AD1 test_final was previously observed in Phases 2, 3D, 3E, and 3F.1; CV results are exploratory only.",
        "n_eligible_categories": len(fold_summary),
        "n_eligible_images": len(cv_samples),
        "n_eligible_classes": sum(v["num_classes"] for v in fold_summary.values()),
        "excluded": excluded,
        "fold_summary": fold_summary,
        "samples": cv_samples,
    }
    m_bytes = json.dumps(manifest_out, indent=2).encode("utf-8")
    m_hash = _sha256_bytes(m_bytes)
    manifest_out["manifest_hash"] = m_hash
    (docs_dir / "phase4a_cv_manifest.json").write_text(json.dumps(manifest_out, indent=2), encoding="utf-8")

    protocol_lock = {
        "protocol": "PHASE4A_EXPLORATORY_SUPERVISED_CV",
        "cv_manifest_hash": m_hash,
        "n_eligible_categories": len(fold_summary),
        "n_eligible_images": len(cv_samples),
        "n_eligible_classes": manifest_out["n_eligible_classes"],
        "excluded": excluded,
        "crop_rules": {
            "full_image": "PairedTransform(profile='test', image_size=224)",
            "gt_crop": "Union bbox of gt_mask > 0.5 in 224x224 space with 16px margin clipped to [0, 224), resized bilinear to 224x224",
            "pred_crop": "Bbox of (anomaly_map >= 0.5 * anomaly_map.max()) in 224x224 space with 16px margin clipped to [0, 224), fallback to full image if empty, resized bilinear to 224x224 (zero GT access)",
        },
        "feature_extractor": "timm resnet50.a1_in1k frozen eval mode global_pool='avg' (2048-d FP32)",
        "classifier": "Per-category train-fold-only StandardScaler + LogisticRegression(C=1.0, class_weight='balanced', max_iter=1000, random_state=42)",
        "baseline": "Per-category train-fold-only MajorityClass",
        "aggregation": "Unweighted macro mean across 14 eligible categories (per-category macro_f1 and balanced_accuracy)",
    }
    (docs_dir / "phase4a_protocol_lock.json").write_text(json.dumps(protocol_lock, indent=2), encoding="utf-8")
    print(f"Frozen Phase 4A CV manifest: {len(cv_samples)} images, {len(fold_summary)} cats, {manifest_out['n_eligible_classes']} classes, hash={m_hash[:12]}")


if __name__ == "__main__":
    main()

