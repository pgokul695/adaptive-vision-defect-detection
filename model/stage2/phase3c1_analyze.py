"""Phase 3C.1 paired analysis, A6/A7 conditioning interventions, latency profiling, and figures."""

import csv
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))

from model.data.datasets import denormalize_imagenet
from model.data.split_manager import SplitManager
from model.stage2 import build_stage2_variant
from model.stage2.calibration import Stage2Calibrator
from model.stage2.evaluator import evaluate_stage2_predictions
from model.stage2.pilot_analyze import _infer_suite

NEW_ARCHES = ["A3_FIXED_FUSION", "A6_FILM", "A7_CATEGORY_ADAPTER"]
ALL_ARCHES = ["A0_CNN_ONLY", "A1_SWIN_ONLY", "A3_FIXED_FUSION", "A4_ADAPTIVE_FUSION", "A5_CATEGORY_GATE", "A6_FILM", "A7_CATEGORY_ADAPTER"]
SEEDS = [42, 123, 456]


def _bench_b1_latency(model, device: torch.device) -> Dict[str, float]:
    model.eval()
    x = torch.randn(1, 3, 224, 224, device=device)
    cid = torch.tensor([0], dtype=torch.long, device=device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for _ in range(5):
        with torch.no_grad():
            _ = model(x, category_ids=cid)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    times = []
    for _ in range(25):
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model(x, category_ids=cid)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times.append((time.perf_counter() - t0) * 1000.0)
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
    return {
        "b1_p50_ms": round(float(np.percentile(times, 50)), 2),
        "b1_p95_ms": round(float(np.percentile(times, 95)), 2),
        "b1_peak_vram_mb": round(peak_mb, 2),
    }


def _run_conditioning_interventions(model, arch: str, suite_v1: dict, cat_id_map: dict, img_th: float, device: torch.device) -> Dict[str, Any]:
    """Run correct-ID, wrong-ID, and disabled-conditioning (zeroed cat_emb) on V1."""
    res = {}
    v1i_corr = _infer_suite(model, suite_v1, device)
    ev_corr = evaluate_stage2_predictions(
        v1i_corr["scores"], suite_v1["labels"].tolist(), v1i_corr["maps"],
        suite_v1["masks"].squeeze(1).numpy(), suite_v1["categories"], img_threshold=img_th,
    )
    res["correct_id"] = {"v1_macro_pixel_aupr": ev_corr["macro_average"]["pixel_aupr"], "v1_macro_aupro": ev_corr["macro_average"]["pixel_aupro_0_3"]}

    valid_ids = sorted(cat_id_map.values())
    cids_wrong = torch.tensor([valid_ids[(valid_ids.index(int(c)) + 1) % len(valid_ids)] for c in suite_v1["category_ids"]], dtype=torch.long)
    s_wrong = dict(suite_v1); s_wrong["category_ids"] = cids_wrong
    v1i_wr = _infer_suite(model, s_wrong, device)
    ev_wr = evaluate_stage2_predictions(
        v1i_wr["scores"], suite_v1["labels"].tolist(), v1i_wr["maps"],
        suite_v1["masks"].squeeze(1).numpy(), suite_v1["categories"], img_threshold=img_th,
    )
    res["wrong_id"] = {"v1_macro_pixel_aupr": ev_wr["macro_average"]["pixel_aupr"], "v1_macro_aupro": ev_wr["macro_average"]["pixel_aupro_0_3"]}

    # Disabled conditioning: temporarily zero cat_embedding.embedding.weight
    if model.cat_embedding is not None:
        orig_w = model.cat_embedding.embedding.weight.data.clone()
        with torch.no_grad():
            model.cat_embedding.embedding.weight.data.zero_()
            v1i_dis = _infer_suite(model, suite_v1, device)
            model.cat_embedding.embedding.weight.data.copy_(orig_w)
        ev_dis = evaluate_stage2_predictions(
            v1i_dis["scores"], suite_v1["labels"].tolist(), v1i_dis["maps"],
            suite_v1["masks"].squeeze(1).numpy(), suite_v1["categories"], img_threshold=img_th,
        )
        res["disabled_zero_emb"] = {"v1_macro_pixel_aupr": ev_dis["macro_average"]["pixel_aupr"], "v1_macro_aupro": ev_dis["macro_average"]["pixel_aupro_0_3"]}
        res["map_max_diff_correct_vs_wrong"] = round(float(np.abs(np.stack(v1i_corr["maps"]) - np.stack(v1i_wr["maps"])).max()), 6)
        res["map_max_diff_correct_vs_disabled"] = round(float(np.abs(np.stack(v1i_corr["maps"]) - np.stack(v1i_dis["maps"])).max()), 6)

    return res


def analyze_phase3c1() -> None:
    spec = yaml.safe_load((ROOT_DIR / "docs/phase3c1/phase3c1_matrix.yaml").read_text(encoding="utf-8"))
    manifest = SplitManager.load_manifest(ROOT_DIR / spec["manifest_path"])
    ds_root = ROOT_DIR / spec["dataset_root"]
    output_root = ROOT_DIR / spec["output_root"]
    docs_dir = ROOT_DIR / "docs/phase3c1"
    fig_dir = docs_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    suites = torch.load(ROOT_DIR / "runs/phase3/pilot_val_suites.pt", map_location="cpu", weights_only=False)
    categories = spec["categories"]
    cat_id_map = {s["category"]: int(s["category_id"]) for s in manifest["samples"] if s["category"] in categories}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load existing Phase 3B results
    with open(ROOT_DIR / "docs/phase3/pilot_results.csv") as f:
        all_rows: List[Dict[str, Any]] = [
            {k: (int(v) if k in ("seed", "successful_updates") else (float(v) if k not in ("architecture", "checkpoint") else v)) for k, v in r.items()}
            for r in csv.DictReader(f)
        ]
    with open(ROOT_DIR / "docs/phase3/pilot_per_category_results.csv") as f:
        per_cat_rows: List[Dict[str, Any]] = list(csv.DictReader(f))

    interventions: Dict[str, Any] = {}
    latency_profiles: Dict[str, Any] = {}
    vis_maps: Dict[str, np.ndarray] = {}

    # Evaluate new A3, A6, A7 runs
    for arch in NEW_ARCHES:
        for seed in SEEDS:
            run_dir = output_root / f"{arch}_seed{seed}"
            done_meta = json.loads((run_dir / "done.json").read_text(encoding="utf-8"))
            for ckpt_tag, ckpt_file in [("endpoint_1740", "last.pt"), ("best_val", "best.pt")]:
                ckpt = torch.load(run_dir / "checkpoints" / ckpt_file, map_location=device, weights_only=False)
                model = build_stage2_variant(arch, category_id_map=cat_id_map, emb_dim=32, pretrained_backbones=True).to(device)
                model.load_state_dict(ckpt["model_state_dict"])
                model.eval()

                cal_rep = Stage2Calibrator.calibrate(model, manifest, ds_root, device, target_fpr=0.05, categories=categories)
                img_th = cal_rep["global_image_threshold"]
                v1_inf = _infer_suite(model, suites["V1"], device)
                v2_inf = _infer_suite(model, suites["V2"], device)
                vn_inf = _infer_suite(model, suites["VN"], device)

                v1_ev = evaluate_stage2_predictions(v1_inf["scores"], suites["V1"]["labels"].tolist(), v1_inf["maps"], suites["V1"]["masks"].squeeze(1).numpy(), suites["V1"]["categories"], img_threshold=img_th)
                v2_ev = evaluate_stage2_predictions(v2_inf["scores"], suites["V2"]["labels"].tolist(), v2_inf["maps"], suites["V2"]["masks"].squeeze(1).numpy(), suites["V2"]["categories"], img_threshold=img_th)
                vn_scores = np.array(vn_inf["scores"])
                vn_maps = np.stack(vn_inf["maps"])

                all_rows.append({
                    "architecture": arch, "seed": seed, "checkpoint": ckpt_tag,
                    "successful_updates": ckpt["successful_updates"], "elapsed_sec": done_meta["elapsed_sec"],
                    "calib_img_th_fpr05": img_th,
                    "v1_macro_pixel_aupr": v1_ev["macro_average"]["pixel_aupr"],
                    "v1_macro_aupro": v1_ev["macro_average"]["pixel_aupro_0_3"],
                    "v1_macro_pixel_auroc": v1_ev["macro_average"]["pixel_auroc"],
                    "v1_macro_image_auroc": v1_ev["macro_average"]["image_auroc"],
                    "v1_macro_dice": v1_ev["macro_average"]["dice"],
                    "v1_object_pixel_aupr": v1_ev["object_macro"]["pixel_aupr"],
                    "v1_texture_pixel_aupr": v1_ev["texture_macro"]["pixel_aupr"],
                    "v2_macro_pixel_aupr": v2_ev["macro_average"]["pixel_aupr"],
                    "v2_macro_aupro": v2_ev["macro_average"]["pixel_aupro_0_3"],
                    "vn_mean_score": round(float(vn_scores.mean()), 5),
                    "vn_max_score": round(float(vn_scores.max()), 5),
                    "vn_img_fpr": round(float((vn_scores >= img_th).mean()), 4),
                    "vn_pix_fpr": round(float((vn_maps >= 0.5).mean()), 5),
                })

                if ckpt_tag == "endpoint_1740":
                    for cat, cmet in v1_ev["per_category"].items():
                        per_cat_rows.append({"architecture": arch, "seed": seed, "category": cat, **cmet})
                    if seed == 42:
                        anom_idx = int(torch.where(suites["V1"]["labels"] == 1)[0][0])
                        vis_maps[arch] = v1_inf["maps"][anom_idx]
                        if arch in ("A6_FILM", "A7_CATEGORY_ADAPTER"):
                            interventions[arch] = _run_conditioning_interventions(model, arch, suites["V1"], cat_id_map, img_th, device)

    # Consistent B=1 latency across all 7 architectures (seed 42)
    for arch in ALL_ARCHES:
        base_dir = output_root if arch in NEW_ARCHES else (ROOT_DIR / "runs/phase3/phase3b_pilot")
        ck = torch.load(base_dir / f"{arch}_seed42/checkpoints/last.pt", map_location=device, weights_only=False)
        mod = build_stage2_variant(arch, category_id_map=cat_id_map, emb_dim=32, pretrained_backbones=True).to(device)
        mod.load_state_dict(ck["model_state_dict"])
        mod.set_training_mode("F")
        lat = _bench_b1_latency(mod, device)
        lat["trainable_params"] = sum(p.numel() for p in mod.parameters() if p.requires_grad)
        lat["total_params"] = sum(p.numel() for p in mod.parameters())
        latency_profiles[arch] = lat
        if arch == "A4_ADAPTIVE_FUSION":
            anom_idx = int(torch.where(suites["V1"]["labels"] == 1)[0][0])
            vis_maps[arch] = _infer_suite(mod, suites["V1"], device)["maps"][anom_idx]
        del mod

    with open(docs_dir / "combined_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    with open(docs_dir / "combined_per_category_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_cat_rows[0].keys()))
        w.writeheader()
        w.writerows(per_cat_rows)

    # Paired comparisons: A4-A3, A6-A4, A7-A4, A5-A4
    ep_rows = [r for r in all_rows if r["checkpoint"] == "endpoint_1740"]
    paired_rows = []
    for lhs, rhs in [("A4_ADAPTIVE_FUSION", "A3_FIXED_FUSION"), ("A6_FILM", "A4_ADAPTIVE_FUSION"), ("A7_CATEGORY_ADAPTER", "A4_ADAPTIVE_FUSION"), ("A5_CATEGORY_GATE", "A4_ADAPTIVE_FUSION")]:
        for m in ("v1_macro_pixel_aupr", "v2_macro_pixel_aupr", "v1_macro_aupro", "vn_img_fpr"):
            diffs = []
            for s in SEEDS:
                v_l = [r[m] for r in ep_rows if r["architecture"] == lhs and r["seed"] == s][0]
                v_r = [r[m] for r in ep_rows if r["architecture"] == rhs and r["seed"] == s][0]
                diffs.append(v_l - v_r)
            paired_rows.append({
                "comparison": f"{lhs}_minus_{rhs}",
                "metric": m,
                "diff_seed42": round(diffs[0], 4),
                "diff_seed123": round(diffs[1], 4),
                "diff_seed456": round(diffs[2], 4),
                "mean_diff": round(float(np.mean(diffs)), 4),
                "std_diff": round(float(np.std(diffs, ddof=1)), 4),
                "wins": sum(1 for d in diffs if (d < 0 if m == "vn_img_fpr" else d > 0)),
            })

    with open(docs_dir / "paired_comparisons.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(paired_rows[0].keys()))
        w.writeheader()
        w.writerows(paired_rows)

    (docs_dir / "interventions_a6_a7.json").write_text(json.dumps(interventions, indent=2), encoding="utf-8")
    (docs_dir / "latency_profiles.json").write_text(json.dumps(latency_profiles, indent=2), encoding="utf-8")

    # Summary figures
    plt.figure(figsize=(9, 4.5))
    means = [np.mean([r["v1_macro_pixel_aupr"] for r in ep_rows if r["architecture"] == a]) for a in ALL_ARCHES]
    stds = [np.std([r["v1_macro_pixel_aupr"] for r in ep_rows if r["architecture"] == a], ddof=1) for a in ALL_ARCHES]
    plt.bar(ALL_ARCHES, means, yerr=stds, capsize=4, color="#2563eb")
    plt.ylim(0.93, 0.97)
    plt.xticks(rotation=30, ha="right"); plt.ylabel("V1 Macro Pixel AUPR"); plt.title("Phase 3C.1 All Architectures (Endpoint 1740)")
    plt.tight_layout(); plt.savefig(fig_dir / "01_all_architectures_v1_aupr.png", dpi=150); plt.close()

    anom_idx = int(torch.where(suites["V1"]["labels"] == 1)[0][0])
    fig, axes = plt.subplots(1, 6, figsize=(14, 3))
    axes[0].imshow(denormalize_imagenet(suites["V1"]["images"][anom_idx]).permute(1, 2, 0).numpy()); axes[0].set_title("Input", fontsize=8); axes[0].axis("off")
    axes[1].imshow(suites["V1"]["masks"][anom_idx].squeeze().numpy(), cmap="gray"); axes[1].set_title("GT Mask", fontsize=8); axes[1].axis("off")
    for k, a in enumerate(["A3_FIXED_FUSION", "A4_ADAPTIVE_FUSION", "A6_FILM", "A7_CATEGORY_ADAPTER"], start=2):
        axes[k].imshow(vis_maps[a], cmap="jet", vmin=0, vmax=1); axes[k].set_title(a.split("_")[0], fontsize=8); axes[k].axis("off")
    plt.tight_layout(); plt.savefig(fig_dir / "02_matched_localizations_a3_a4_a6_a7.png", dpi=150); plt.close()

    print("PHASE 3C.1 ANALYSIS COMPLETE!")
    for pr in paired_rows:
        if pr["metric"] == "v1_macro_pixel_aupr":
            print(" ", pr["comparison"], "mean_diff=", pr["mean_diff"], "+/-", pr["std_diff"], "wins=", pr["wins"])


if __name__ == "__main__":
    analyze_phase3c1()

