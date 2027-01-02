"""Phase 8X — Separately Reported Small-Sample Evaluation of AD1 toothbrush.

Arm: S0_TOOTHBRUSH_ALT_29_25 (6 val_nominal untouched, 29 calib, 25 fit).
Chronology:
  1. --fit-and-calibrate : build banks (16384 at s0-s2, 4900 at s3), verify LOSO
                          counts (4704 at s3), verify replay, lock max(29) tau.
  2. --predict-test      : opaque-ID prediction on 42 test images + seal.
  3. --evaluate          : compute metrics, Wilson CIs, bounded native loc, 15-prod table.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import resource
import shutil
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
import torch

from model.backbones.cnn_backbone import CNNBackbone
from model.data.transforms import PairedTransform
from model.stage2.aupro_bounded import compute_bounded_aupro
from model.stage2.phase6e_density_study import chunked_min_sq_dist
from model.stage2.phase8b2_bounded_metrics import compute_exact_bounded_pixel_ap_auroc
from model.stage2.phase8g_extract import MultiBlockDINOv2, _align_norm
from model.stage2.phase8m_run import size_tier
from model.stage2.phase8u_audit import wilson_ci95
from model.stage2.phase8v_run import SCALE_SPECS, _score_images_with_banks
from model.stage2.phase8w_audit import compute_classification_metrics

ROOT = Path(__file__).resolve().parents[2]
AD1_DIR = ROOT / "mvtec_anomaly_detection"
MANIFEST_P1 = ROOT / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json"
DOCS_8W = ROOT / "docs/phase8w"
DOCS_8X = ROOT / "docs/phase8x"
RUNS_8X = ROOT / "runs/phase8x"


def build_toothbrush_split(samples: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Deterministic 6 val / 29 calib / 25 fit split for toothbrush."""
    sub = [s for s in samples if s["category"] == "toothbrush" and s["official_split"] == "train" and s["status"] == "normal"]
    src_ids = [str(s["source_image_id"]) for s in sub]
    assert len(sub) == 60 and len(set(src_ids)) == 60

    cal_orig = sorted([str(s["sample_id"]) for s in sub if s["experimental_split"] == "calib_nominal"])
    val_orig = sorted([str(s["sample_id"]) for s in sub if s["experimental_split"] == "val_nominal"])
    tr_orig = [str(s["sample_id"]) for s in sub if s["experimental_split"] == "train_nominal"]
    assert len(cal_orig) == 6 and len(val_orig) == 6 and len(tr_orig) == 48

    tr_sorted = sorted(tr_orig, key=lambda x: hashlib.sha256(x.encode("utf-8")).hexdigest())
    exp_sids = cal_orig + tr_sorted[:23]
    fit_sids = tr_sorted[23:]
    assert len(exp_sids) == 29 and len(fit_sids) == 25
    assert not (set(exp_sids) & set(fit_sids))
    assert not (set(exp_sids) & set(val_orig))
    assert not (set(fit_sids) & set(val_orig))
    return {"exp_sids": exp_sids, "fit_sids": fit_sids, "val_sids": val_orig}


def max_threshold_from_29(scores: np.ndarray) -> dict[str, Any]:
    """Strict > max(29 calibration scores), nominal exceedance 1/30=3.33%."""
    arr = np.asarray(scores, dtype=np.float64)
    if arr.shape != (29,):
        raise ValueError(f"Expected 29 scores, got {arr.shape}")
    tau = float(np.max(arr))
    return {
        "tau": tau,
        "k": 29,
        "n_calib": 29,
        "calib_self_fp": int((arr > tau).sum()),
        "calib_eq_tau": int((arr == tau).sum()),
        "nominal_exceedance": "1/30 (3.33%)",
    }


def cmd_fit_and_calibrate(root: Path) -> None:
    DOCS_8X.mkdir(parents=True, exist_ok=True)
    cat_dir = RUNS_8X / "banks" / "toothbrush"
    cat_dir.mkdir(parents=True, exist_ok=True)
    bank_path = cat_dir / "g3_banks_n2_cal.npz"

    p1 = json.loads(MANIFEST_P1.read_text(encoding="utf-8"))
    by_sid = {str(s["sample_id"]): s for s in p1["samples"]}
    split = build_toothbrush_split(p1["samples"])
    fit_sids, exp_sids = split["fit_sids"], split["exp_sids"]
    n_fit = len(fit_sids)

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dino = MultiBlockDINOv2().to(device)
    cnn_s0 = CNNBackbone("resnet50", pretrained=True, out_indices=(1,)).to(device)
    cnn_s0.eval()

    tf448 = PairedTransform(profile="test", image_size=448)
    tr_c0 = torch.empty((n_fit, 112 * 112, 256), dtype=torch.float16)
    tr_b = {b: torch.empty((n_fit, 384, 32, 32), dtype=torch.float16) for b in [6, 11, 9]}
    with torch.no_grad():
        for i, sid in enumerate(fit_sids):
            with Image.open(AD1_DIR / by_sid[sid]["image_path"]) as im:
                img = tf448(im.convert("RGB"), None)[0].unsqueeze(0).to(device)
            tr_c0[i] = cnn_s0(img)[0][0].permute(1, 2, 0).reshape(112 * 112, 256).half().cpu()
            blks = dino.forward_blocks(img)
            for b in [6, 11, 9]:
                tr_b[b][i] = blks[b][0].half().cpu()

    rng = np.random.Generator(np.random.PCG64(42))
    save_dict: dict[str, Any] = {"fit_sids": np.array(fit_sids), "exp_sids": np.array(exp_sids)}
    bank_inv: dict[str, Any] = {"n_fit": n_fit, "n_cal": len(exp_sids), "scales": {}}

    for sname, grid, dim, blk in SCALE_SPECS:
        hs, ws = grid
        p = hs * ws
        total_p = n_fit * p
        target_cap = min(16384, total_p)
        sel = np.sort(rng.choice(total_p, size=target_cap, replace=False))
        assert len(sel) == (4900 if sname == "s3_b9" else 16384)
        img_idx = sel // p
        patch_idx = sel % p
        bank_src_sids = np.array([fit_sids[idx] for idx in img_idx])

        bank_cpu = torch.empty((len(sel), dim), dtype=torch.float32)
        for i in range(n_fit):
            mk = img_idx == i
            if mk.any():
                f = tr_c0[i].float().to(device) if blk is None else _align_norm(tr_b[blk][i : i + 1].float().to(device), grid)[0].permute(1, 2, 0).reshape(p, dim)
                bank_cpu[mk] = f[torch.from_numpy(patch_idx[mk]).to(device)].cpu()
        bank_gpu = bank_cpu.to(device)

        raw_tr = np.zeros((n_fit, p), dtype=np.float32)
        loso_counts = []
        with torch.no_grad():
            for i, sid in enumerate(fit_sids):
                valid = torch.from_numpy(bank_src_sids != sid).to(device)
                loso_counts.append(int(valid.sum().item()))
                q = tr_c0[i].float().to(device) if blk is None else _align_norm(tr_b[blk][i : i + 1].float().to(device), grid)[0].permute(1, 2, 0).reshape(p, dim)
                raw_tr[i] = chunked_min_sq_dist(q, bank_gpu[valid]).cpu().numpy()
        if sname == "s3_b9":
            assert all(c == 4704 for c in loso_counts), f"s3_b9 LOSO counts: {loso_counts}"

        norm_v = float(raw_tr.mean()) + 1e-6
        tr_norm = raw_tr / norm_v
        sorted_tr = np.sort(tr_norm.ravel()).astype(np.float32)
        n_tot = len(sorted_tr)
        e_tr = -np.log((1.0 + (n_tot - np.searchsorted(sorted_tr, tr_norm.ravel(), side="left"))) / (n_tot + 1.0))
        n2_sc = max(float(e_tr.mean()), 1e-6)

        save_dict[f"{sname}_bank"] = bank_cpu.numpy().astype(np.float32)
        save_dict[f"{sname}_norm_v"] = np.array(norm_v, dtype=np.float64)
        save_dict[f"{sname}_sorted_tr"] = sorted_tr
        save_dict[f"{sname}_n2_sc"] = np.array(n2_sc, dtype=np.float64)
        bank_inv["scales"][sname] = {
            "grid": f"{hs}x{ws}",
            "before_exclusion": int(len(sel)),
            "loso_after_exclusion_min": int(min(loso_counts)),
            "loso_after_exclusion_max": int(max(loso_counts)),
            "loso_after_exclusion_mean": round(float(np.mean(loso_counts)), 2),
        }
        del bank_gpu, bank_cpu
        torch.cuda.empty_cache()

    del tr_c0, tr_b
    torch.cuda.empty_cache()
    gc.collect()

    exp_paths = [AD1_DIR / by_sid[sid]["image_path"] for sid in exp_sids]
    exp_448, exp_sc = _score_images_with_banks(exp_paths, save_dict, dino, cnn_s0, device)
    save_dict["exp_scores_448"] = exp_448
    save_dict["exp_sc"] = exp_sc
    np.savez(bank_path, **save_dict)

    with np.load(bank_path, allow_pickle=False) as z:
        loaded = {k: z[k] for k in z.files}
    _, exp_sc_replay = _score_images_with_banks(exp_paths, loaded, dino, cnn_s0, device)
    replay_diff = float(np.max(np.abs(exp_sc - exp_sc_replay)))
    assert replay_diff < 1e-6

    bank_inv["replay_max_abs_diff"] = replay_diff
    bank_inv["bank_sha256"] = hashlib.sha256(bank_path.read_bytes()).hexdigest()
    bank_inv["elapsed_s"] = round(time.perf_counter() - t0, 2)
    bank_inv["peak_vram_mb"] = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0, 2)
    bank_inv["peak_rss_gib"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2), 3)
    (DOCS_8X / "bank_inventory.json").write_text(json.dumps(bank_inv, indent=2) + "\n", encoding="utf-8")

    th = max_threshold_from_29(exp_sc)
    cal_path = DOCS_8X / "calibration_thresholds.json"
    cal_path.write_text(json.dumps({"toothbrush": th, "exp_sids": exp_sids}, indent=2) + "\n", encoding="utf-8")
    cal_hash = hashlib.sha256(cal_path.read_bytes()).hexdigest()
    (DOCS_8X / "calibration_thresholds_lock.json").write_text(
        json.dumps({"file": "docs/phase8x/calibration_thresholds.json", "sha256": cal_hash}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"bank_inv": bank_inv, "threshold": th, "cal_sha256": cal_hash}, indent=2))


def cmd_predict_test(root: Path) -> None:
    cal_lock = json.loads((DOCS_8X / "calibration_thresholds_lock.json").read_text(encoding="utf-8"))
    cal_path = ROOT / cal_lock["file"]
    assert hashlib.sha256(cal_path.read_bytes()).hexdigest() == cal_lock["sha256"]
    tau = float(json.loads(cal_path.read_text(encoding="utf-8"))["toothbrush"]["tau"])

    p1 = json.loads(MANIFEST_P1.read_text(encoding="utf-8"))
    te_samples = sorted([s for s in p1["samples"] if s["category"] == "toothbrush" and s["official_split"] == "test"], key=lambda s: str(s["sample_id"]))
    assert len(te_samples) == 42
    opaque_ids = [f"toothbrush_{i:04d}" for i in range(len(te_samples))]
    img_paths = [AD1_DIR / str(s["image_path"]) for s in te_samples]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dino = MultiBlockDINOv2().to(device)
    cnn_s0 = CNNBackbone("resnet50", pretrained=True, out_indices=(1,)).to(device)
    cnn_s0.eval()

    with np.load(RUNS_8X / "banks/toothbrush/g3_banks_n2_cal.npz", allow_pickle=False) as z:
        bank_data = {k: z[k] for k in z.files}
    maps_448, sc = _score_images_with_banks(img_paths, bank_data, dino, cnn_s0, device)
    preds = (sc > tau).astype(np.int32)

    pred_dir = RUNS_8X / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    out_p = pred_dir / "toothbrush_test_preds.npz"
    np.savez(out_p, opaque_id=np.array(opaque_ids), scores=sc, preds=preds, maps_448=maps_448)

    opaque_map = [{"opaque_id": oid, "sample_id": str(s["sample_id"])} for oid, s in zip(opaque_ids, te_samples)]
    (DOCS_8X / "opaque_id_map.json").write_text(json.dumps(opaque_map, indent=2) + "\n", encoding="utf-8")
    seal = {"n_test": len(te_samples), "sha256": hashlib.sha256(out_p.read_bytes()).hexdigest()}
    (DOCS_8X / "prediction_seal.json").write_text(json.dumps(seal, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(seal, indent=2))


def cmd_evaluate(root: Path) -> None:
    t0 = time.perf_counter()
    seal = json.loads((DOCS_8X / "prediction_seal.json").read_text(encoding="utf-8"))
    out_p = RUNS_8X / "predictions/toothbrush_test_preds.npz"
    assert hashlib.sha256(out_p.read_bytes()).hexdigest() == seal["sha256"]

    opaque_map = json.loads((DOCS_8X / "opaque_id_map.json").read_text(encoding="utf-8"))
    oid_to_sid = {r["opaque_id"]: r["sample_id"] for r in opaque_map}
    p1 = json.loads(MANIFEST_P1.read_text(encoding="utf-8"))
    by_sid = {str(s["sample_id"]): s for s in p1["samples"]}

    with np.load(out_p, allow_pickle=False) as z:
        oids = [str(x) for x in z["opaque_id"]]
        sc = z["scores"].astype(np.float64)
        preds = z["preds"].astype(np.int32)
        maps_448 = z["maps_448"]

    scratch = RUNS_8X / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    ys, tiny_flags, pair_list, img_aps = [], [], [], []
    for i, oid in enumerate(oids):
        s = by_sid[oid_to_sid[oid]]
        y = 0 if s["status"] == "normal" else 1
        ys.append(y)
        is_tiny = False
        if y == 1:
            raw_m = cv2.imread(str(AD1_DIR / s["mask_path"]), cv2.IMREAD_UNCHANGED)
            gt = (raw_m > 0).astype(np.uint8) if raw_m.ndim == 2 else (raw_m.max(axis=2) > 0).astype(np.uint8)
            h, w = gt.shape
            is_tiny = size_tier(float(gt.mean())) == "tiny"
            nat = cv2.resize(maps_448[i], (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            img_aps.append(float(average_precision_score(gt.ravel(), nat.ravel())))
        else:
            with Image.open(AD1_DIR / s["image_path"]) as im:
                w, h = im.size
            gt = np.zeros((h, w), dtype=np.uint8)
            nat = cv2.resize(maps_448[i], (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        tiny_flags.append(is_tiny)
        pair_list.append((nat, gt))

    y_arr = np.array(ys, dtype=np.int32)
    tp = int(((y_arr == 1) & (preds == 1)).sum()); fn = int(((y_arr == 1) & (preds == 0)).sum())
    fp = int(((y_arr == 0) & (preds == 1)).sum()); tn = int(((y_arr == 0) & (preds == 0)).sum())
    assert (tp + fn, fp + tn) == (30, 12)

    m = compute_classification_metrics(tp, fn, fp, tn)
    tiny_n = sum(1 for y, t in zip(ys, tiny_flags) if y == 1 and t)
    tiny_tp = sum(1 for y, t, p in zip(ys, tiny_flags, preds) if y == 1 and t and p == 1)
    nt_n = sum(1 for y, t in zip(ys, tiny_flags) if y == 1 and not t)
    nt_tp = sum(1 for y, t, p in zip(ys, tiny_flags, preds) if y == 1 and not t and p == 1)
    px_ap, _ = compute_exact_bounded_pixel_ap_auroc(pair_list, scratch_root=scratch)
    aupro_05 = float(compute_bounded_aupro(pair_list, max_fpr=0.05, temp_root=scratch)["aupro"])

    m.update({
        "category": "toothbrush",
        "recipe": "S0_TOOTHBRUSH_ALT_29_25",
        "auroc": round(float(roc_auc_score(y_arr, sc)), 6),
        "pauroc_0_05": round(float(roc_auc_score(y_arr, sc, max_fpr=0.05)), 6),
        "tiny_tp": tiny_tp, "tiny_n": tiny_n,
        "tiny_recall": round(tiny_tp / tiny_n, 6) if tiny_n > 0 else None,
        "nontiny_tp": nt_tp, "nontiny_n": nt_n,
        "nontiny_recall": round(nt_tp / nt_n, 6) if nt_n > 0 else None,
        "native_pixel_ap": round(float(px_ap), 6),
        "def_img_ap": round(float(np.mean(img_aps)), 6),
        "aupro_05": round(aupro_05, 6),
        "meets_27_of_30_and_0_of_12": bool(tp >= 27 and fp == 0),
    })
    (DOCS_8X / "toothbrush_metrics.json").write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")

    # 15-product coverage table with explicit recipe column (preserving 14-product S0_58)
    rows_14 = list(csv.DictReader((DOCS_8W / "per_product_14.csv").read_text(encoding="utf-8").splitlines()))
    cov_15 = [
        {
            "category": r["category"],
            "subset": r["subset"],
            "recipe": "S0_58",
            "tp": r["tp"], "fn": r["fn"], "fp": r["fp"], "tn": r["tn"],
            "recall": r["recall"], "fpr": r["fpr"], "auroc": r["auroc"], "meets_90_5": r["meets_90_5"],
        }
        for r in rows_14
    ]
    cov_15.append({
        "category": "toothbrush",
        "subset": "small_sample_separate",
        "recipe": "S0_TOOTHBRUSH_ALT_29_25",
        "tp": m["tp"], "fn": m["fn"], "fp": m["fp"], "tn": m["tn"],
        "recall": m["pooled_recall"], "fpr": m["pooled_fpr"], "auroc": m["auroc"],
        "meets_90_5": m["meets_27_of_30_and_0_of_12"],
    })
    with open(DOCS_8X / "coverage_15_table.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cov_15[0].keys())); w.writeheader(); w.writerows(cov_15)

    res_log = {
        "eval_duration_sec": round(time.perf_counter() - t0, 2),
        "peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / (1024 ** 3), 3),
        "free_disk_gib": round(shutil.disk_usage(root).free / (1024 ** 3), 2),
    }
    (DOCS_8X / "resource_log.json").write_text(json.dumps(res_log, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"toothbrush": m, "resource_log": res_log}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8X toothbrush small-sample evaluation")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--fit-and-calibrate", action="store_true")
    parser.add_argument("--predict-test", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.fit_and_calibrate:
        cmd_fit_and_calibrate(root)
    elif args.predict_test:
        cmd_predict_test(root)
    elif args.evaluate:
        cmd_evaluate(root)
    else:
        raise SystemExit("Specify --fit-and-calibrate, --predict-test, or --evaluate")


if __name__ == "__main__":
    main()

