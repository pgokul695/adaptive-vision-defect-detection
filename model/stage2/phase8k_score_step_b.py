"""Phase 8K Step B2 Isolated Scoring Worker.

Verifies the complete Step B1 prediction seal BEFORE reading private_test_key.json
or VisA_20220922.tar masks. Uses official one-class binary convention (nonzero raw
mask pixels = anomalous; zero masks for normals) and Phase 8B.2 bounded evaluators
with disk-backed scratch (never /dev/shm).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import tarfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

from model.stage2.aupro_bounded import compute_bounded_aupro
from model.stage2.phase8b2_bounded_metrics import compute_exact_bounded_pixel_ap_auroc
from model.stage2.phase8k_fit_step_a import ARMS, CATEGORIES, sha256_file


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def verify_prediction_seal(root: Path, seal_path: Path) -> dict[str, Any]:
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    th_lock = json.loads((root / "docs/phase8k/step_a_thresholds_lock.json").read_text(encoding="utf-8"))
    if seal.get("unique_ids_per_arm") != 2162 or seal.get("total_arm_image_outcomes") != 8648:
        raise RuntimeError("Invalid seal counts")
    if sha256_file(Path(th_lock["head_ckpt_path"])) != seal["step_a_integrity"]["head_ckpt_sha256"]:
        raise RuntimeError("Step A head checkpoint hash mismatch at seal verification")

    total = 0
    for arm in ARMS:
        seen: set[str] = set()
        for cat in CATEGORIES:
            sh = seal["shards"][arm][cat]
            npz_p = Path(sh["npz_path"])
            meta_p = Path(sh["meta_path"])
            if sha256_file(npz_p) != sh["npz_sha256"] or sha256_file(meta_p) != sh["meta_sha256"]:
                raise RuntimeError(f"Shard hash mismatch for {arm}/{cat}")
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            seen.update(meta["sample_ids"])
            total += len(meta["sample_ids"])
        if len(seen) != 2162:
            raise RuntimeError(f"Arm {arm} unique IDs {len(seen)} != 2162")
    if total != 8648:
        raise RuntimeError(f"Total outcomes {total} != 8648")
    return seal


def binarize_raw_mask(raw_mask: np.ndarray) -> np.ndarray:
    if raw_mask.ndim == 3:
        return (raw_mask.max(axis=2) > 0).astype(np.uint8)
    return (raw_mask > 0).astype(np.uint8)


def load_tar_mask_bytes(tar_path: Path, mask_relpaths: set[str]) -> dict[str, bytes]:
    found: dict[str, bytes] = {}
    clean_targets = {m.lstrip("./") for m in mask_relpaths if m}
    with tarfile.open(tar_path, "r:*") as tf:
        for member in tf:
            if not member.isfile():
                continue
            name = member.name.lstrip("./")
            matched = None
            if name in clean_targets:
                matched = name
            else:
                parts = name.split("/", 1)
                if len(parts) == 2 and parts[1] in clean_targets:
                    matched = parts[1]
            if matched is None:
                continue
            fobj = tf.extractfile(member)
            if fobj is None:
                raise RuntimeError(f"Failed to read mask {member.name}")
            found[matched] = fobj.read()
    missing = sorted(clean_targets - set(found))
    if missing:
        raise RuntimeError(f"Missing {len(missing)} masks in {tar_path}: {missing[:5]}")
    return found


def stratified_bootstrap_ci(
    per_cat_diffs: dict[str, np.ndarray], n_boot: int = 2000, seed: int = 42
) -> tuple[float, float, float]:
    rng = np.random.Generator(np.random.PCG64(seed))
    cats = sorted(per_cat_diffs)
    obs = float(np.mean([float(per_cat_diffs[c].mean()) for c in cats]))
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        cat_means = []
        for c in cats:
            arr = per_cat_diffs[c]
            idx = rng.integers(0, len(arr), size=len(arr))
            cat_means.append(float(arr[idx].mean()))
        boots[b] = float(np.mean(cat_means))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return obs, float(lo), float(hi)


def run_score_step_b(root: Path) -> dict[str, Any]:
    seal_path = root / "docs/phase8k/step_b_prediction_seal.json"
    seal = verify_prediction_seal(root, seal_path)

    priv_key = json.loads((root / "runs/phase8k/step_b_private/private_test_key.json").read_text(encoding="utf-8"))
    key_by_opaque = {r["opaque_id"]: r for r in priv_key["records"]}
    if len(key_by_opaque) != 2162:
        raise RuntimeError(f"Private key size {len(key_by_opaque)} != 2162")

    mask_relpaths = {r["mask_relpath"] for r in priv_key["records"] if r["label"] != "normal"}
    tar_masks = load_tar_mask_bytes(root / "runs/phase8k/raw/VisA_20220922.tar", mask_relpaths)

    scratch_root = root / "runs/phase8k/step_b_scratch"
    scratch_root.mkdir(parents=True, exist_ok=True)

    # Pre-decode native GT masks per category once (bounded: 1 category at a time during scoring)
    per_product_rows: list[dict[str, Any]] = []
    arm_summaries: dict[str, Any] = {}
    # Store per-defective-image native AP for paired comparisons: [arm][cat] -> np.ndarray
    per_img_ap: dict[str, dict[str, np.ndarray]] = {arm: {} for arm in ARMS}
    per_img_tiny_ap: dict[str, dict[str, np.ndarray]] = {arm: {} for arm in ARMS}

    for arm in ARMS:
        tot_tp = tot_fp = tot_tn = tot_fn = 0
        all_y: list[int] = []
        all_sc: list[float] = []
        cat_recalls, cat_fprs, cat_aurocs = [], [], []
        cat_pix_aps, cat_aupros, cat_img_aps, cat_tiny_aps = [], [], [], []

        for cat in CATEGORIES:
            sh = seal["shards"][arm][cat]
            z = np.load(sh["npz_path"], allow_pickle=False)
            sids = [str(s) for s in z["sample_ids"]]
            maps_448 = z["maps_448"]
            scores = z["scores"]
            decisions = z["decisions"]

            y_true = np.array([0 if key_by_opaque[sid]["label"] == "normal" else 1 for sid in sids], dtype=np.int32)
            tp = int(((y_true == 1) & (decisions == 1)).sum())
            fp = int(((y_true == 0) & (decisions == 1)).sum())
            tn = int(((y_true == 0) & (decisions == 0)).sum())
            fn = int(((y_true == 1) & (decisions == 0)).sum())
            tot_tp += tp
            tot_fp += fp
            tot_tn += tn
            tot_fn += fn

            all_y.extend(y_true.tolist())
            all_sc.extend(scores.tolist())
            n_pos = int((y_true == 1).sum())
            n_neg = int((y_true == 0).sum())
            rec = tp / n_pos
            fpr = fp / n_neg
            img_auroc = float(roc_auc_score(y_true, scores))
            cat_recalls.append(rec)
            cat_fprs.append(fpr)
            cat_aurocs.append(img_auroc)

            # Native-resolution masks & bounded pixel metrics
            def_aps: list[float] = []
            tiny_aps: list[float] = []

            def _pair_gen():
                for idx, sid in enumerate(sids):
                    rec_meta = key_by_opaque[sid]
                    with Image.open(rec_meta["staged_image_path"]) as im:
                        w, h = im.size
                    if rec_meta["label"] == "normal":
                        gt = np.zeros((h, w), dtype=np.uint8)
                    else:
                        mbytes = tar_masks[rec_meta["mask_relpath"].lstrip("./")]
                        raw_m = cv2.imdecode(np.frombuffer(mbytes, np.uint8), cv2.IMREAD_UNCHANGED)
                        if raw_m is None or raw_m.shape[:2] != (h, w):
                            raise RuntimeError(
                                f"Mask geometry mismatch for {sid}: {None if raw_m is None else raw_m.shape[:2]} vs {(h, w)}"
                            )
                        gt = binarize_raw_mask(raw_m)
                    amap_nat = cv2.resize(maps_448[idx], (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
                    if rec_meta["label"] != "normal":
                        ap_i = float(average_precision_score(gt.ravel(), amap_nat.ravel()))
                        def_aps.append(ap_i)
                        if float(gt.mean()) <= 0.005:
                            tiny_aps.append(ap_i)
                    yield amap_nat, gt

            pix_ap, _pix_auroc = compute_exact_bounded_pixel_ap_auroc(_pair_gen(), scratch_root=scratch_root)
            # Clear def_aps/tiny_aps before second pass for AUPRO
            def _pair_gen_aupro():
                for idx, sid in enumerate(sids):
                    rec_meta = key_by_opaque[sid]
                    with Image.open(rec_meta["staged_image_path"]) as im:
                        w, h = im.size
                    if rec_meta["label"] == "normal":
                        gt = np.zeros((h, w), dtype=np.uint8)
                    else:
                        mbytes = tar_masks[rec_meta["mask_relpath"].lstrip("./")]
                        raw_m = cv2.imdecode(np.frombuffer(mbytes, np.uint8), cv2.IMREAD_UNCHANGED)
                        gt = binarize_raw_mask(raw_m)
                    amap_nat = cv2.resize(maps_448[idx], (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
                    yield amap_nat, gt

            aupro_res = compute_bounded_aupro(_pair_gen_aupro(), max_fpr=0.05, temp_root=scratch_root)
            aupro = float(aupro_res["aupro"])
            z.close()

            per_img_ap[arm][cat] = np.array(def_aps, dtype=np.float64)
            per_img_tiny_ap[arm][cat] = np.array(tiny_aps, dtype=np.float64)
            mean_img_ap = float(np.mean(def_aps))
            mean_tiny_ap = float(np.mean(tiny_aps)) if tiny_aps else float("nan")

            cat_pix_aps.append(float(pix_ap))
            cat_aupros.append(aupro)
            cat_img_aps.append(mean_img_ap)
            if tiny_aps:
                cat_tiny_aps.append(mean_tiny_ap)

            per_product_rows.append({
                "arm": arm,
                "category": cat,
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn,
                "recall": round(rec, 6),
                "fpr": round(fpr, 6),
                "image_auroc": round(img_auroc, 6),
                "native_pixel_ap": round(float(pix_ap), 6),
                "native_aupro_05": round(aupro, 6),
                "mean_def_img_ap": round(mean_img_ap, 6),
                "n_tiny": len(tiny_aps),
                "mean_tiny_img_ap": round(mean_tiny_ap, 6) if tiny_aps else None,
            })
            print(f"[SCORE] {arm}/{cat}: TP={tp}/{n_pos} FP={fp}/{n_neg} AUROC={img_auroc:.4f} AP={pix_ap:.4f} AUPRO={aupro:.4f}", flush=True)

        pooled_rec = tot_tp / (tot_tp + tot_fn)
        pooled_fpr = tot_fp / (tot_fp + tot_tn)
        arm_summaries[arm] = {
            "tp": tot_tp,
            "fp": tot_fp,
            "tn": tot_tn,
            "fn": tot_fn,
            "meets_1080_tp_and_48_fp": bool(tot_tp >= 1080 and tot_fp <= 48),
            "pooled_recall": pooled_rec,
            "pooled_recall_wilson95": list(wilson_ci(tot_tp, tot_tp + tot_fn)),
            "pooled_fpr": pooled_fpr,
            "pooled_fpr_wilson95": list(wilson_ci(tot_fp, tot_fp + tot_tn)),
            "macro_recall": float(np.mean(cat_recalls)),
            "macro_fpr": float(np.mean(cat_fprs)),
            "pooled_image_auroc": float(roc_auc_score(all_y, all_sc)),
            "macro_image_auroc": float(np.mean(cat_aurocs)),
            "macro_native_pixel_ap": float(np.mean(cat_pix_aps)),
            "macro_native_aupro_05": float(np.mean(cat_aupros)),
            "macro_per_def_img_ap": float(np.mean(cat_img_aps)),
            "macro_tiny_def_img_ap": float(np.mean(cat_tiny_aps)) if cat_tiny_aps else None,
        }

    # Predeclared paired adaptive localization comparisons
    comparisons: dict[str, Any] = {}
    for label, a_arm, b_arm in [
        ("ADAPTIVE_SPATIAL_minus_LEARNED_PRODUCT", "ADAPTIVE_SPATIAL", "LEARNED_PRODUCT"),
        ("ADAPTIVE_SPATIAL_minus_G3_J3", "ADAPTIVE_SPATIAL", "G3_J3"),
        ("ADAPTIVE_SPATIAL_minus_ADAPTIVE_SHUFFLED", "ADAPTIVE_SPATIAL", "ADAPTIVE_SHUFFLED"),
    ]:
        diffs = {c: per_img_ap[a_arm][c] - per_img_ap[b_arm][c] for c in CATEGORIES}
        obs, lo, hi = stratified_bootstrap_ci(diffs, n_boot=2000, seed=42)
        tiny_diffs = {c: per_img_tiny_ap[a_arm][c] - per_img_tiny_ap[b_arm][c] for c in CATEGORIES if len(per_img_tiny_ap[a_arm][c]) > 0}
        t_obs, t_lo, t_hi = stratified_bootstrap_ci(tiny_diffs, n_boot=2000, seed=42)
        comparisons[label] = {
            "macro_per_def_img_ap_diff": obs,
            "bootstrap95_ci": [lo, hi],
            "tiny_macro_img_ap_diff": t_obs,
            "tiny_bootstrap95_ci": [t_lo, t_hi],
            "per_category_mean_diff": {c: float(diffs[c].mean()) for c in CATEGORIES},
        }

    out_json = root / "docs/phase8k/step_b_scores.json"
    payload = {
        "seal_sha256": sha256_file(seal_path),
        "arms": arm_summaries,
        "paired_comparisons": comparisons,
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    csv_path = root / "docs/phase8k/step_b_per_product.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_product_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_product_rows)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8K Step B2 isolated scoring worker")
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    res = run_score_step_b(args.root.resolve())
    print(json.dumps(res["arms"]["G3_J3"], indent=2))


if __name__ == "__main__":
    main()

