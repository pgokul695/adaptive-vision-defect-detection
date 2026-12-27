"""Phase 3F.2C: Locked local evaluation of P0, A3, and A0 on MVTec AD2 test_public."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import resource
import subprocess
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix, roc_auc_score

from model.data.transforms import PairedTransform, TransformMetadata, invert_map_to_original
from model.stage2 import build_stage2_variant
from model.stage2.aupro_bounded import AUPRO_BOUNDED_VERSION, compute_bounded_aupro
from model.stage2.aupro_reference import compute_reference_aupro
from model.stage2.patch_nn import PatchNNDetector, load_category_bank
from model.stage2.phase3f2_prepare import verify_ad2_eval_lock

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
AD2_ROOT = ROOT_DIR / "mvtec_ad_2"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
RUN_KEYS = [
    "P0_PATCH_NN",
    "A3_FIXED_FUSION_seed42",
    "A0_CNN_ONLY_seed42",
    "A3_FIXED_FUSION_seed123",
    "A0_CNN_ONLY_seed123",
    "A3_FIXED_FUSION_seed456",
    "A0_CNN_ONLY_seed456",
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def build_test_public_index(categories: List[str], cat_id_map: Dict[str, int]) -> List[Dict[str, Any]]:
    """Index ONLY test_public images and masks; strictly forbid private/private_mixed."""
    records = []
    for cat in categories:
        pub_dir = AD2_ROOT / cat / "test_public"
        assert pub_dir.is_dir(), f"Missing {pub_dir}"
        for split_lbl, status, binary in [("good", "normal", 0), ("bad", "anomalous", 1)]:
            img_dir = pub_dir / split_lbl
            if not img_dir.is_dir():
                continue
            for p in sorted(img_dir.rglob("*")):
                if not (p.is_file() and p.suffix.lower() in IMAGE_EXTS):
                    continue
                rel = p.relative_to(AD2_ROOT).as_posix()
                if "private" in rel.lower() or "test_public" not in rel:
                    raise RuntimeError(f"Forbidden AD2 path in public evaluator: {rel}")
                with Image.open(p) as im:
                    w, h = im.size
                mask_rel = None
                if binary == 1:
                    gt_base = pub_dir / "ground_truth" / "bad"
                    rel_in_bad = p.relative_to(img_dir)
                    # MVTec AD2 uses <stem>_mask.png or matching stem
                    cand1 = gt_base / rel_in_bad.with_name(f"{p.stem}_mask.png")
                    cand2 = gt_base / rel_in_bad.with_suffix(".png")
                    if cand1.is_file():
                        mask_rel = cand1.relative_to(AD2_ROOT).as_posix()
                    elif cand2.is_file():
                        mask_rel = cand2.relative_to(AD2_ROOT).as_posix()
                    else:
                        raise FileNotFoundError(f"Missing public GT mask for {rel} in {gt_base}")
                records.append({
                    "sample_id": f"mvtec_ad2:{cat}:test_public/{split_lbl}/{p.relative_to(img_dir).as_posix()}",
                    "category": cat,
                    "category_id": int(cat_id_map[cat]),
                    "image_path": rel,
                    "mask_path": mask_rel,
                    "status": status,
                    "label": binary,
                    "orig_width": w,
                    "orig_height": h,
                })
    return records


def verify_all_locked_artifacts(final_lock: Dict[str, Any]) -> None:
    assert _sha256_file(ROOT_DIR / final_lock["protocol_file"]) == final_lock["protocol_sha256"]
    assert _sha256_file(ROOT_DIR / "docs/phase3f2b/calibration_summary_all7.csv") == final_lock["calibration_summary_sha256"]
    assert _sha256_file(ROOT_DIR / "docs/phase3f2b/calibration_scores_all7.json") == final_lock["calibration_scores_sha256"]
    for cat, h in final_lock["bank_hashes"].items():
        assert _sha256_file(ROOT_DIR / f"runs/phase3f2b/banks/{cat}_bank.pt") == h
    for rk, h in final_lock["checkpoint_hashes"].items():
        assert _sha256_file(ROOT_DIR / f"runs/phase3f2b/matrix/{rk}/checkpoints/last.pt") == h


def run_inference(records: List[Dict[str, Any]], final_lock: Dict[str, Any], cat_id_map: Dict[str, int]) -> None:
    docs_dir = ROOT_DIR / "docs/phase3f2c"
    pred_dir = ROOT_DIR / "runs/phase3f2c/predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tf = PairedTransform(profile="test", image_size=224)

    by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for idx, r in enumerate(records):
        by_cat[r["category"]].append({**r, "_idx": idx})
    categories = sorted(by_cat.keys())
    n_total = len(records)
    sample_ids_all = [r["sample_id"] for r in records]

    # Execution lock before first public inference
    exec_lock = {
        "final_eval_lock_sha256": _sha256_file(ROOT_DIR / "docs/phase3f2b/phase3f2_final_eval_lock.json"),
        "git_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT_DIR, text=True).strip(),
        "git_dirty": subprocess.check_output(["git", "status", "-s"], cwd=ROOT_DIR, text=True).strip().splitlines(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "num_public_images": n_total,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_write_json(docs_dir / "execution_lock.json", exec_lock)

    inv_runs = []
    for rk in RUN_KEYS:
        npz_path = pred_dir / f"{rk}.npz"
        done_path = pred_dir / f"{rk}.done.json"
        if done_path.exists() and npz_path.exists():
            d = json.loads(done_path.read_text(encoding="utf-8"))
            if d.get("num_records") == n_total and _sha256_file(npz_path) == d.get("npz_sha256"):
                print(f"[SKIP] {rk} verified ({n_total} records)")
                inv_runs.append(d)
                continue

        scores = np.zeros((n_total,), dtype=np.float32)
        maps = np.zeros((n_total, 224, 224), dtype=np.float32)
        switch_ms, infer_ms = [], []
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t_run = time.perf_counter()

        if rk == "P0_PATCH_NN":
            model = PatchNNDetector(pretrained=True).to(device)
            model.eval()
            for cat in categories:
                tsw = time.perf_counter()
                bank = load_category_bank(ROOT_DIR / f"runs/phase3f2b/banks/{cat}_bank.pt", map_location="cpu")["bank_tensor"].to(device)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                switch_ms.append((time.perf_counter() - tsw) * 1000.0)
                crecs = by_cat[cat]
                for start in range(0, len(crecs), 8):
                    br = crecs[start : start + 8]
                    # Preprocessing receives ONLY image_path (zero label/mask fields!)
                    imgs = torch.stack([tf(Image.open(AD2_ROOT / r["image_path"]).convert("RGB"), None)[0] for r in br], dim=0).to(device)
                    ti = time.perf_counter()
                    out = model.predict_with_bank(imgs, bank, bank_chunk_size=4096)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    infer_ms.append(((time.perf_counter() - ti) * 1000.0) / len(br))
                    sc = out["anomaly_score"].cpu().numpy().astype(np.float32)
                    mp = out["anomaly_map"].squeeze(1).cpu().numpy().astype(np.float32)
                    for j, r in enumerate(br):
                        scores[r["_idx"]] = sc[j]
                        maps[r["_idx"]] = mp[j]
                del bank
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            del model
        else:
            arch = "A3_FIXED_FUSION" if rk.startswith("A3_") else "A0_CNN_ONLY"
            ckpt = torch.load(ROOT_DIR / f"runs/phase3f2b/matrix/{rk}/checkpoints/last.pt", map_location=device, weights_only=False)
            model = build_stage2_variant(arch, category_id_map=cat_id_map, emb_dim=32, pretrained_backbones=True).to(device)
            model.load_state_dict(ckpt["model_state_dict"], strict=True)
            model.eval()
            with torch.no_grad():
                for cat in categories:
                    crecs = by_cat[cat]
                    for start in range(0, len(crecs), 8):
                        br = crecs[start : start + 8]
                        imgs = torch.stack([tf(Image.open(AD2_ROOT / r["image_path"]).convert("RGB"), None)[0] for r in br], dim=0).to(device)
                        cids = torch.full((len(br),), cat_id_map[cat], dtype=torch.long, device=device)
                        ti = time.perf_counter()
                        out = model(imgs, category_ids=cids)
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        infer_ms.append(((time.perf_counter() - ti) * 1000.0) / len(br))
                        sc = out["anomaly_score"].cpu().numpy().astype(np.float32)
                        mp = out["anomaly_map"].squeeze(1).cpu().numpy().astype(np.float32)
                        for j, r in enumerate(br):
                            scores[r["_idx"]] = sc[j]
                            maps[r["_idx"]] = mp[j]
            del model

        if device.type == "cuda":
            torch.cuda.empty_cache()
        assert np.all(np.isfinite(scores)) and np.all(np.isfinite(maps))
        peak_vram = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0.0

        tmp_npz = pred_dir / f"{rk}.tmp.npz"
        np.savez_compressed(tmp_npz, sample_id=np.asarray(sample_ids_all), anomaly_score=scores, anomaly_map=maps)
        os.replace(tmp_npz, npz_path)
        rec = {
            "run_key": rk, "num_records": n_total,
            "npz_path": str(npz_path.relative_to(ROOT_DIR)),
            "npz_sha256": _sha256_file(npz_path),
            "npz_size_mb": round(npz_path.stat().st_size / (1024 * 1024), 2),
            "elapsed_sec": round(time.perf_counter() - t_run, 2),
            "mean_infer_ms_per_img": round(float(np.mean(infer_ms)), 3),
            "mean_bank_switch_ms": round(float(np.mean(switch_ms)), 2) if switch_ms else 0.0,
            "peak_vram_mb": round(peak_vram, 2),
        }
        _atomic_write_json(done_path, rec)
        inv_runs.append(rec)
        print(f"[INFER-DONE] {rk}: {n_total} imgs, {rec['npz_size_mb']}MB, {rec['elapsed_sec']}s, {rec['mean_infer_ms_per_img']}ms/img")

    verify_all_locked_artifacts(final_lock)
    _atomic_write_json(docs_dir / "prediction_inventory.json", {"total_public_images": n_total, "runs": inv_runs})


def run_scoring(records: List[Dict[str, Any]]) -> None:
    docs_dir = ROOT_DIR / "docs/phase3f2c"
    cal_rows = list(csv.DictReader((ROOT_DIR / "docs/phase3f2b/calibration_summary_all7.csv").open()))
    cal_lookup = {(r["model"], r["category"]): (float(r["percat_thr"]), float(r["global_thr"])) for r in cal_rows}
    cal_fp_lookup = {(r["model"], r["category"]): (int(r["percat_fp"]), int(r["calib_n"]), int(r["global_pooled_fp"])) for r in cal_rows}

    by_cat: Dict[str, List[int]] = defaultdict(list)
    for idx, r in enumerate(records):
        by_cat[r["category"]].append(idx)
    categories = sorted(by_cat.keys())
    labels_all = np.asarray([r["label"] for r in records], dtype=np.int32)

    cat_rows, run_rows = [], []
    max_temp_bytes = 0

    for rk in RUN_KEYS:
        npz = np.load(ROOT_DIR / f"runs/phase3f2c/predictions/{rk}.npz", allow_pickle=False)
        assert npz["sample_id"].tolist() == [r["sample_id"] for r in records]
        scores = npz["anomaly_score"].astype(np.float64)
        maps_224 = npz["anomaly_map"].astype(np.float32)

        tot_tp_pc = tot_fp_pc = tot_tn_pc = tot_fn_pc = 0
        tot_tp_gl = tot_fp_gl = tot_tn_gl = tot_fn_gl = 0

        for cat in categories:
            idxs = by_cat[cat]
            l_c = labels_all[idxs]
            s_c = scores[idxs]
            pc_thr, gl_thr = cal_lookup[(rk, cat)]
            cal_fp, cal_n, _ = cal_fp_lookup[(rk, cat)]

            # Image AUROC & confusion counts
            img_au = float(roc_auc_score(l_c, s_c)) if len(np.unique(l_c)) > 1 else float("nan")
            d_pc = (s_c >= pc_thr).astype(np.int32)
            d_gl = (s_c >= gl_thr).astype(np.int32)
            tn_p, fp_p, fn_p, tp_p = confusion_matrix(l_c, d_pc, labels=[0, 1]).ravel()
            tn_g, fp_g, fn_g, tp_g = confusion_matrix(l_c, d_gl, labels=[0, 1]).ravel()
            tot_tp_pc += int(tp_p); tot_fp_pc += int(fp_p); tot_tn_pc += int(tn_p); tot_fn_pc += int(fn_p)
            tot_tp_gl += int(tp_g); tot_fp_gl += int(fp_g); tot_tn_gl += int(tn_g); tot_fn_gl += int(fn_g)

            # Stream native-resolution maps & GT masks for exact AU-PRO@0.05 + Pixel AP
            def _cat_gen():
                for gi in idxs:
                    r = records[gi]
                    meta = TransformMetadata(
                        orig_width=r["orig_width"], orig_height=r["orig_height"],
                        target_width=224, target_height=224,
                        scale_x=224.0 / r["orig_width"], scale_y=224.0 / r["orig_height"],
                        profile="test",
                    )
                    pm_orig = invert_map_to_original(maps_224[gi], meta, is_mask=False, clip_0_1=False)
                    if r["mask_path"] is not None:
                        gm = (np.asarray(Image.open(AD2_ROOT / r["mask_path"]).convert("L")) > 127).astype(np.uint8)
                    else:
                        gm = np.zeros((r["orig_height"], r["orig_width"]), dtype=np.uint8)
                    yield pm_orig, gm

            scratch_dir = ROOT_DIR / "runs/phase3f2c/tmp_scratch"
            scratch_dir.mkdir(parents=True, exist_ok=True)
            scores_cache_dir = ROOT_DIR / "runs/phase3f2c/scores"
            scores_cache_dir.mkdir(parents=True, exist_ok=True)
            cat_score_file = scores_cache_dir / f"{rk}_{cat}.json"
            if cat_score_file.exists():
                crow = json.loads(cat_score_file.read_text(encoding="utf-8"))
                cat_rows.append(crow)
                continue

            # Guard: ensure MemAvailable >= 6 GiB and free disk >= 5 GiB
            mem_avail_kb = 0
            with open("/proc/meminfo") as mf:
                for line in mf:
                    if line.startswith("MemAvailable:"):
                        mem_avail_kb = int(line.split()[1])
                        break
            assert mem_avail_kb / (1024 * 1024) >= 6.0, f"Low MemAvailable: {mem_avail_kb/(1024*1024):.2f} GiB"
            import shutil
            free_gb = shutil.disk_usage(ROOT_DIR).free / (1024 ** 3)
            assert free_gb >= 5.0, f"Low disk space: {free_gb:.2f} GiB"

            m_res = compute_bounded_aupro(_cat_gen(), max_fpr=0.05, connectivity=4, temp_root=scratch_dir, compute_ap=True)
            max_temp_bytes = max(max_temp_bytes, int(m_res["temp_bytes_peak"]))

            crow = {
                "run_key": rk, "category": cat,
                "n_normal": int((l_c == 0).sum()), "n_anom": int((l_c == 1).sum()),
                "calib_n": cal_n, "calib_fp": cal_fp,
                "aupro_0_05": round(float(m_res["aupro"]), 6),
                "pixel_ap": round(float(m_res["pixel_ap"]), 6),
                "image_auroc": round(img_au, 6),
                "pc_thr": pc_thr, "pc_tp": int(tp_p), "pc_fp": int(fp_p), "pc_tn": int(tn_p), "pc_fn": int(fn_p),
                "pc_recall": round(float(tp_p / max(1, tp_p + fn_p)), 6),
                "pc_fpr": round(float(fp_p / max(1, fp_p + tn_p)), 6),
                "gl_thr": gl_thr, "gl_tp": int(tp_g), "gl_fp": int(fp_g), "gl_tn": int(tn_g), "gl_fn": int(fn_g),
                "gl_recall": round(float(tp_g / max(1, tp_g + fn_g)), 6),
                "gl_fpr": round(float(fp_g / max(1, fp_g + tn_g)), 6),
            }
            _atomic_write_json(cat_score_file, crow)
            cat_rows.append(crow)
            print(f"[SCORE] {rk:22s} {cat:12s}: AUPRO@0.05={m_res['aupro']:.4f} AP={m_res['pixel_ap']:.4f} imgAUROC={img_au:.4f} pc_rec={tp_p}/{tp_p+fn_p} pc_fp={fp_p}/{fp_p+tn_p}")

        sub = [r for r in cat_rows if r["run_key"] == rk]
        run_rows.append({
            "run_key": rk,
            "macro_aupro_0_05": round(float(np.mean([r["aupro_0_05"] for r in sub])), 6),
            "macro_pixel_ap": round(float(np.mean([r["pixel_ap"] for r in sub])), 6),
            "macro_image_auroc": round(float(np.mean([r["image_auroc"] for r in sub])), 6),
            "pc_macro_recall": round(float(np.mean([r["pc_recall"] for r in sub])), 6),
            "pc_macro_fpr": round(float(np.mean([r["pc_fpr"] for r in sub])), 6),
            "pc_pooled_recall": round(float(tot_tp_pc / max(1, tot_tp_pc + tot_fn_pc)), 6),
            "pc_pooled_fpr": round(float(tot_fp_pc / max(1, tot_fp_pc + tot_tn_pc)), 6),
            "pc_tp": tot_tp_pc, "pc_fp": tot_fp_pc, "pc_tn": tot_tn_pc, "pc_fn": tot_fn_pc,
            "gl_macro_recall": round(float(np.mean([r["gl_recall"] for r in sub])), 6),
            "gl_macro_fpr": round(float(np.mean([r["gl_fpr"] for r in sub])), 6),
            "gl_pooled_recall": round(float(tot_tp_gl / max(1, tot_tp_gl + tot_fn_gl)), 6),
            "gl_pooled_fpr": round(float(tot_fp_gl / max(1, tot_fp_gl + tot_tn_gl)), 6),
            "gl_tp": tot_tp_gl, "gl_fp": tot_fp_gl, "gl_tn": tot_tn_gl, "gl_fn": tot_fn_gl,
        })

    def _wcsv(p: Path, rows: List[Dict[str, Any]]) -> None:
        with p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    _wcsv(docs_dir / "ad2_public_per_category_results.csv", cat_rows)
    _wcsv(docs_dir / "ad2_public_per_run_results.csv", run_rows)
    (docs_dir / "eval_resource_peaks.json").write_text(json.dumps({
        "max_temp_scratch_mb": round(max_temp_bytes / (1024 ** 2), 2),
        "host_max_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2),
    }, indent=2), encoding="utf-8")
    print("AD2 test_public scoring complete.")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--infer", action="store_true")
    p.add_argument("--score", action="store_true")
    args = p.parse_args()

    final_lock = verify_ad2_eval_lock(ROOT_DIR / "docs/phase3f2b/phase3f2_final_eval_lock.json")
    verify_all_locked_artifacts(final_lock)

    norm_m = json.loads((ROOT_DIR / "docs/phase3f2a/ad2_normal_manifest.json").read_text(encoding="utf-8"))
    cat_id_map = {s["category"]: int(s["category_id"]) for s in norm_m["samples"]}
    categories = sorted(cat_id_map.keys())

    idx_path = ROOT_DIR / "docs/phase3f2c/test_public_index.json"
    if idx_path.exists():
        records = json.loads(idx_path.read_text(encoding="utf-8"))
    else:
        records = build_test_public_index(categories, cat_id_map)
        _atomic_write_json(idx_path, records)

    if args.infer:
        run_inference(records, final_lock, cat_id_map)
    if args.score:
        run_scoring(records)


if __name__ == "__main__":
    main()
