"""Phase 3C.2 full 15-category development evaluation and paired comparison script."""
from __future__ import annotations

import csv
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import yaml

from model.data.split_manager import SplitManager
from model.stage2 import build_stage2_variant
from model.stage2.calibration import Stage2Calibrator
from model.stage2.evaluator import evaluate_stage2_predictions
from model.stage2.pilot_analyze import _infer_suite

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
ARCHES = ["A3_FIXED_FUSION", "A4_ADAPTIVE_FUSION", "A6_FILM", "A0_CNN_ONLY"]
SEEDS = [42, 123, 456]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _dir_size_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _measure_b1_latency(model: torch.nn.Module, device: torch.device, cid: int) -> Dict[str, float]:
    model.eval()
    x = torch.randn(1, 3, 224, 224, device=device)
    c = torch.tensor([cid], dtype=torch.long, device=device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for _ in range(10):
            _ = model(x, category_ids=c)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times_ms = []
        for _ in range(50):
            t0 = time.perf_counter()
            _ = model(x, category_ids=c)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0.0
    )
    return {
        "mean_ms": round(float(np.mean(times_ms)), 3),
        "std_ms": round(float(np.std(times_ms)), 3),
        "median_ms": round(float(np.median(times_ms)), 3),
        "infer_peak_vram_mb": round(peak_vram_mb, 2),
    }


def _paired_stats(a_vals: List[float], b_vals: List[float]) -> Dict[str, Any]:
    diffs = [round(a - b, 6) for a, b in zip(a_vals, b_vals)]
    return {
        "per_seed_diff": {str(s): d for s, d in zip(SEEDS, diffs)},
        "mean_diff": round(float(np.mean(diffs)), 6),
        "paired_std": round(float(np.std(diffs, ddof=1)), 6),
        "wins": int(sum(1 for d in diffs if d > 0)),
        "total_seeds": len(SEEDS),
    }


def analyze_phase3c2() -> None:
    spec = yaml.safe_load((ROOT_DIR / "docs/phase3c2/phase3c2_matrix.yaml").read_text(encoding="utf-8"))
    manifest = SplitManager.load_manifest(ROOT_DIR / spec["manifest_path"])
    ds_root = ROOT_DIR / spec["dataset_root"]
    output_root = ROOT_DIR / spec["output_root"]
    docs_dir = ROOT_DIR / "docs/phase3c2"
    docs_dir.mkdir(parents=True, exist_ok=True)

    suites = torch.load(ROOT_DIR / "runs/phase3c2/full_15cat_val_suites.pt", map_location="cpu", weights_only=False)
    categories = sorted({s["category"] for s in manifest["samples"]})
    cat_id_map = {s["category"]: int(s["category_id"]) for s in manifest["samples"] if s["category"] in categories}
    first_cid = next(iter(cat_id_map.values()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    per_run_rows: List[Dict[str, Any]] = []
    per_cat_rows: List[Dict[str, Any]] = []
    ckpt_records: List[Dict[str, Any]] = []
    resource_records: Dict[str, Any] = {"architectures": {}, "runs": {}}

    # Cache single-arch models for latency/params on seed 42
    for arch in ARCHES:
        for seed in SEEDS:
            run_dir = output_root / f"{arch}_seed{seed}"
            done_meta = json.loads((run_dir / "done.json").read_text(encoding="utf-8"))
            assert int(done_meta["successful_updates"]) == 5460, f"{arch} seed={seed} updates={done_meta['successful_updates']}"

            last_path = run_dir / "checkpoints" / "last.pt"
            best_path = run_dir / "checkpoints" / "best.pt"
            last_sha = _sha256_file(last_path)
            best_sha = _sha256_file(best_path)
            ckpt_records.append({
                "arch": arch,
                "seed": seed,
                "last_pt_path": str(last_path.relative_to(ROOT_DIR)),
                "last_pt_sha256": last_sha,
                "best_pt_path": str(best_path.relative_to(ROOT_DIR)),
                "best_pt_sha256": best_sha,
                "successful_updates": int(done_meta["successful_updates"]),
                "amp_skipped_steps": int(done_meta.get("amp_skipped_steps", 0)),
                "resumed": bool(done_meta.get("resumed", False)),
                "elapsed_sec": float(done_meta.get("elapsed_sec", 0.0)),
                "best_val_dice_trainlog": float(done_meta.get("best_val_dice", 0.0)),
                "witness_head_sha256": done_meta.get("witness_head_sha256", ""),
            })
            resource_records["runs"][f"{arch}_seed{seed}"] = {
                "elapsed_sec": float(done_meta.get("elapsed_sec", 0.0)),
                "disk_mb": round(_dir_size_bytes(run_dir) / (1024 * 1024), 2),
                "amp_skipped_steps": int(done_meta.get("amp_skipped_steps", 0)),
                "resumed": bool(done_meta.get("resumed", False)),
            }

            for ckpt_tag, ckpt_path in [("endpoint_5460", last_path), ("best_val", best_path)]:
                ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
                model = build_stage2_variant(
                    arch, category_id_map=cat_id_map, emb_dim=32, pretrained_backbones=True
                ).to(device)
                model.load_state_dict(ckpt["model_state_dict"], strict=True)
                model.eval()

                if seed == 42 and ckpt_tag == "endpoint_5460":
                    total_p = sum(p.numel() for p in model.parameters())
                    train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
                    lat = _measure_b1_latency(model, device, first_cid)
                    resource_records["architectures"][arch] = {
                        "total_params": int(total_p),
                        "trainable_params": int(train_p),
                        **lat,
                    }

                cal = Stage2Calibrator.calibrate(
                    model, manifest, ds_root, device, target_fpr=0.05, categories=categories
                )
                img_thr = float(cal["global_image_threshold"])

                for suite_name in ["V1", "V2"]:
                    s_data = suites[suite_name]
                    inf = _infer_suite(model, s_data, device)
                    gt_masks = [m.squeeze(0).numpy() for m in s_data["masks"]]
                    ev = evaluate_stage2_predictions(
                        inf["scores"], s_data["labels"], inf["maps"], gt_masks, s_data["categories"],
                        img_threshold=img_thr, pix_threshold=0.5,
                    )
                    m_all = ev["macro_average"]
                    m_obj = ev["object_macro"]
                    m_tex = ev["texture_macro"]
                    per_run_rows.append({
                        "arch": arch,
                        "seed": seed,
                        "ckpt": ckpt_tag,
                        "suite": suite_name,
                        "calib_img_thr": round(img_thr, 6),
                        "pixel_aupr": m_all["pixel_aupr"],
                        "pixel_aupro_0_3": m_all["pixel_aupro_0_3"],
                        "pixel_auroc": m_all["pixel_auroc"],
                        "image_auroc": m_all["image_auroc"],
                        "image_aupr": m_all["image_aupr"],
                        "dice": m_all["dice"],
                        "iou": m_all["iou"],
                        "obj_pixel_aupr": m_obj["pixel_aupr"],
                        "obj_aupro_0_3": m_obj["pixel_aupro_0_3"],
                        "tex_pixel_aupr": m_tex["pixel_aupr"],
                        "tex_aupro_0_3": m_tex["pixel_aupro_0_3"],
                    })
                    for cat, cm in ev["per_category"].items():
                        per_cat_rows.append({
                            "arch": arch,
                            "seed": seed,
                            "ckpt": ckpt_tag,
                            "suite": suite_name,
                            "category": cat,
                            **cm,
                        })

                # Clean-normal VN suite
                vn_data = suites["VN"]
                vn_inf = _infer_suite(model, vn_data, device)
                vn_scores = np.asarray(vn_inf["scores"], dtype=np.float32)
                vn_maps = np.stack(vn_inf["maps"])
                vn_rejected = int(np.sum(vn_scores >= img_thr))
                vn_total = int(len(vn_scores))
                vn_img_fpr = float(vn_rejected / max(1, vn_total))
                vn_pix_fpr = float(np.mean(vn_maps >= 0.5))
                per_run_rows.append({
                    "arch": arch,
                    "seed": seed,
                    "ckpt": ckpt_tag,
                    "suite": "VN",
                    "calib_img_thr": round(img_thr, 6),
                    "pixel_aupr": None,
                    "pixel_aupro_0_3": None,
                    "pixel_auroc": None,
                    "image_auroc": None,
                    "image_aupr": None,
                    "dice": None,
                    "iou": None,
                    "obj_pixel_aupr": None,
                    "obj_aupro_0_3": None,
                    "tex_pixel_aupr": None,
                    "tex_aupro_0_3": None,
                    "vn_mean_score": round(float(np.mean(vn_scores)), 6),
                    "vn_max_score": round(float(np.max(vn_scores)), 6),
                    "vn_rejected_count": vn_rejected,
                    "vn_total_count": vn_total,
                    "vn_img_fpr": round(vn_img_fpr, 6),
                    "vn_pix_fpr": round(vn_pix_fpr, 6),
                })
                print(f"[{arch} s={seed} {ckpt_tag}] V1 pixAUPR={per_run_rows[-3]['pixel_aupr']:.4f} V2 pixAUPR={per_run_rows[-2]['pixel_aupr']:.4f} VN FPR={vn_img_fpr:.4f} ({vn_rejected}/{vn_total})")

    # Write CSVs
    run_fields = [
        "arch", "seed", "ckpt", "suite", "calib_img_thr",
        "pixel_aupr", "pixel_aupro_0_3", "pixel_auroc", "image_auroc", "image_aupr",
        "dice", "iou", "obj_pixel_aupr", "obj_aupro_0_3", "tex_pixel_aupr", "tex_aupro_0_3",
        "vn_mean_score", "vn_max_score", "vn_rejected_count", "vn_total_count", "vn_img_fpr", "vn_pix_fpr",
    ]
    with (docs_dir / "phase3c2_per_run_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=run_fields)
        w.writeheader()
        for r in per_run_rows:
            w.writerow({k: r.get(k, "") for k in run_fields})

    cat_fields = list(per_cat_rows[0].keys())
    with (docs_dir / "phase3c2_per_category_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cat_fields)
        w.writeheader()
        w.writerows(per_cat_rows)

    # Paired comparisons
    def _lookup_run(arch: str, seed: int, ckpt: str, suite: str, metric: str) -> float:
        for r in per_run_rows:
            if r["arch"] == arch and r["seed"] == seed and r["ckpt"] == ckpt and r["suite"] == suite:
                return float(r[metric])
        raise KeyError((arch, seed, ckpt, suite, metric))

    def _lookup_cat(arch: str, seed: int, ckpt: str, suite: str, cat: str, metric: str) -> float:
        for r in per_cat_rows:
            if r["arch"] == arch and r["seed"] == seed and r["ckpt"] == ckpt and r["suite"] == suite and r["category"] == cat:
                return float(r[metric])
        raise KeyError((arch, seed, ckpt, suite, cat, metric))

    pairs = [("A4_vs_A3", "A4_ADAPTIVE_FUSION", "A3_FIXED_FUSION"),
             ("A6_vs_A4", "A6_FILM", "A4_ADAPTIVE_FUSION"),
             ("A4_vs_A0", "A4_ADAPTIVE_FUSION", "A0_CNN_ONLY")]
    paired_out: Dict[str, Any] = {}
    for ckpt_tag in ["endpoint_5460", "best_val"]:
        paired_out[ckpt_tag] = {}
        for pname, a_arch, b_arch in pairs:
            p_res: Dict[str, Any] = {}
            for suite_name in ["V1", "V2"]:
                p_res[suite_name] = {}
                for met in ["pixel_aupr", "pixel_aupro_0_3", "image_auroc", "dice", "obj_pixel_aupr", "tex_pixel_aupr"]:
                    av = [_lookup_run(a_arch, s, ckpt_tag, suite_name, met) for s in SEEDS]
                    bv = [_lookup_run(b_arch, s, ckpt_tag, suite_name, met) for s in SEEDS]
                    p_res[suite_name][met] = _paired_stats(av, bv)
                p_res[suite_name]["per_category_pixel_aupr"] = {
                    cat: _paired_stats(
                        [_lookup_cat(a_arch, s, ckpt_tag, suite_name, cat, "pixel_aupr") for s in SEEDS],
                        [_lookup_cat(b_arch, s, ckpt_tag, suite_name, cat, "pixel_aupr") for s in SEEDS],
                    )
                    for cat in categories
                }
            # VN
            av_vn = [_lookup_run(a_arch, s, ckpt_tag, "VN", "vn_img_fpr") for s in SEEDS]
            bv_vn = [_lookup_run(b_arch, s, ckpt_tag, "VN", "vn_img_fpr") for s in SEEDS]
            p_res["VN"] = {"vn_img_fpr": _paired_stats(av_vn, bv_vn)}
            paired_out[ckpt_tag][pname] = p_res

    resource_records["total_matrix_disk_gb"] = round(_dir_size_bytes(output_root) / (1024 ** 3), 3)
    resource_records["total_train_hours"] = round(
        sum(v["elapsed_sec"] for v in resource_records["runs"].values()) / 3600.0, 3
    )

    (docs_dir / "phase3c2_paired_comparisons.json").write_text(json.dumps(paired_out, indent=2), encoding="utf-8")
    (docs_dir / "phase3c2_checkpoint_checksums.json").write_text(json.dumps(ckpt_records, indent=2), encoding="utf-8")
    (docs_dir / "phase3c2_resource_summary.json").write_text(json.dumps(resource_records, indent=2), encoding="utf-8")
    print("Phase 3C.2 analysis complete.")


if __name__ == "__main__":
    analyze_phase3c2()
