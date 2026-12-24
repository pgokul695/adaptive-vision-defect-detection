"""Quantitative evaluation, variance analysis, conditioning interventions, and figures for Phase 3B."""

import csv
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))

from model.data.datasets import denormalize_imagenet
from model.data.split_manager import SplitManager
from model.stage2 import build_stage2_variant
from model.stage2.calibration import Stage2Calibrator
from model.stage2.evaluator import evaluate_stage2_predictions

ARCHES = ["A0_CNN_ONLY", "A1_SWIN_ONLY", "A4_ADAPTIVE_FUSION", "A5_CATEGORY_GATE"]
SEEDS = [42, 123, 456]


def _infer_suite(model, suite: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    model.eval()
    imgs = suite["images"]
    cids = suite["category_ids"]
    scores, maps, gates_all = [], [], []
    with torch.no_grad():
        for i in range(0, len(imgs), 8):
            bi = imgs[i : i + 8].to(device)
            bc = cids[i : i + 8].to(device)
            out = model(bi, category_ids=bc)
            scores.extend(out["anomaly_score"].cpu().tolist())
            maps.extend(out["anomaly_map"].squeeze(1).cpu().numpy())
            if out["gate_weights"]:
                g_stack = torch.stack(out["gate_weights"], dim=1).mean(dim=2).cpu().numpy()  # [B, 4]
                gates_all.append(g_stack)
    return {
        "scores": scores,
        "maps": maps,
        "gates": np.vstack(gates_all) if gates_all else None,
    }


def analyze_pilot() -> None:
    spec = yaml.safe_load((ROOT_DIR / "docs/phase3/phase3b_pilot_matrix.yaml").read_text(encoding="utf-8"))
    manifest = SplitManager.load_manifest(ROOT_DIR / spec["manifest_path"])
    ds_root = ROOT_DIR / spec["dataset_root"]
    output_root = ROOT_DIR / spec["output_root"]
    docs_dir = ROOT_DIR / "docs/phase3"
    fig_dir = docs_dir / "figures" / "phase3b"
    fig_dir.mkdir(parents=True, exist_ok=True)

    suites = torch.load(ROOT_DIR / "runs/phase3/pilot_val_suites.pt", map_location="cpu", weights_only=False)
    categories = spec["categories"]
    cat_id_map = {s["category"]: int(s["category_id"]) for s in manifest["samples"] if s["category"] in categories}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    result_rows: List[Dict[str, Any]] = []
    per_cat_rows: List[Dict[str, Any]] = []
    cond_analysis: Dict[str, Any] = {"gate_stats": {}, "interventions": {}, "embedding_similarity": {}}

    # Save sample maps for Fig 11/12
    sample_vis_maps: Dict[str, np.ndarray] = {}

    for arch in ARCHES:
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

                v1_ev = evaluate_stage2_predictions(
                    v1_inf["scores"], suites["V1"]["labels"].tolist(), v1_inf["maps"],
                    suites["V1"]["masks"].squeeze(1).numpy(), suites["V1"]["categories"],
                    img_threshold=img_th, pix_threshold=0.5,
                )
                v2_ev = evaluate_stage2_predictions(
                    v2_inf["scores"], suites["V2"]["labels"].tolist(), v2_inf["maps"],
                    suites["V2"]["masks"].squeeze(1).numpy(), suites["V2"]["categories"],
                    img_threshold=img_th, pix_threshold=0.5,
                )

                vn_scores = np.array(vn_inf["scores"])
                vn_maps = np.stack(vn_inf["maps"])
                vn_fpr = float((vn_scores >= img_th).mean())
                vn_pix_fpr = float((vn_maps >= 0.5).mean())

                row = {
                    "architecture": arch,
                    "seed": seed,
                    "checkpoint": ckpt_tag,
                    "successful_updates": ckpt["successful_updates"],
                    "elapsed_sec": done_meta["elapsed_sec"],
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
                    "vn_img_fpr": round(vn_fpr, 4),
                    "vn_pix_fpr": round(vn_pix_fpr, 5),
                }
                result_rows.append(row)

                if ckpt_tag == "endpoint_1740":
                    for cat, cmet in v1_ev["per_category"].items():
                        per_cat_rows.append({"architecture": arch, "seed": seed, "category": cat, **cmet})

                    if seed == 42:
                        # Save first anomalous V1 sample map for visualization
                        anom_idx = int(torch.where(suites["V1"]["labels"] == 1)[0][0])
                        sample_vis_maps[arch] = v1_inf["maps"][anom_idx]

                    # Gate & conditioning analysis for A4 and A5
                    if arch in ("A4_ADAPTIVE_FUSION", "A5_CATEGORY_GATE") and v1_inf["gates"] is not None:
                        cond_analysis["gate_stats"][f"{arch}_seed{seed}"] = {
                            "mean_per_scale": [round(float(x), 4) for x in v1_inf["gates"].mean(axis=0)],
                            "std_per_scale": [round(float(x), 4) for x in v1_inf["gates"].std(axis=0)],
                        }

                    if arch == "A5_CATEGORY_GATE" and seed == 42:
                        # Category embedding cosine similarity
                        emb_w = model.cat_embedding.embedding.weight.detach().cpu()
                        emb_n = F.normalize(emb_w, dim=1)
                        sim = (emb_n @ emb_n.T).numpy().tolist()
                        cond_analysis["embedding_similarity"]["seed42"] = {
                            "categories": sorted(cat_id_map.keys(), key=lambda c: cat_id_map[c]),
                            "cosine_similarity_matrix": [[round(x, 4) for x in r] for r in sim],
                        }
                        # Interventions on V1: wrong ID (shifted) & shuffled IDs
                        cids_orig = suites["V1"]["category_ids"]
                        valid_ids = sorted(cat_id_map.values())
                        cids_wrong = torch.tensor([valid_ids[(valid_ids.index(int(c)) + 1) % len(valid_ids)] for c in cids_orig], dtype=torch.long)
                        rng_shuf = np.random.default_rng(42)
                        cids_shuf = torch.tensor(rng_shuf.permutation(cids_orig.numpy()), dtype=torch.long)

                        for itag, cid_t in [("wrong_id", cids_wrong), ("shuffled_ids", cids_shuf)]:
                            s_mod = dict(suites["V1"])
                            s_mod["category_ids"] = cid_t
                            inf_i = _infer_suite(model, s_mod, device)
                            ev_i = evaluate_stage2_predictions(
                                inf_i["scores"], suites["V1"]["labels"].tolist(), inf_i["maps"],
                                suites["V1"]["masks"].squeeze(1).numpy(), suites["V1"]["categories"],
                                img_threshold=img_th, pix_threshold=0.5,
                            )
                            cond_analysis["interventions"][itag] = {
                                "v1_macro_pixel_aupr": ev_i["macro_average"]["pixel_aupr"],
                                "v1_macro_aupro": ev_i["macro_average"]["pixel_aupro_0_3"],
                            }
                        cond_analysis["interventions"]["correct_id"] = {
                            "v1_macro_pixel_aupr": v1_ev["macro_average"]["pixel_aupr"],
                            "v1_macro_aupro": v1_ev["macro_average"]["pixel_aupro_0_3"],
                        }

    with open(docs_dir / "pilot_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(result_rows[0].keys()))
        w.writeheader()
        w.writerows(result_rows)

    with open(docs_dir / "pilot_per_category_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_cat_rows[0].keys()))
        w.writeheader()
        w.writerows(per_cat_rows)

    # Seed variance & paired differences (on fixed-budget endpoint_1740)
    ep_rows = [r for r in result_rows if r["checkpoint"] == "endpoint_1740"]
    var_summary = {}
    metrics_to_agg = ["v1_macro_pixel_aupr", "v1_macro_aupro", "v1_macro_pixel_auroc", "v1_macro_image_auroc", "v2_macro_pixel_aupr", "vn_img_fpr"]
    for arch in ARCHES:
        ar = [r for r in ep_rows if r["architecture"] == arch]
        var_summary[arch] = {}
        for m in metrics_to_agg:
            vals = [r[m] for r in ar]
            var_summary[arch][m] = {
                "seeds": vals,
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals, ddof=1)), 4),
                "min": round(float(np.min(vals)), 4),
                "max": round(float(np.max(vals)), 4),
                "median": round(float(np.median(vals)), 4),
            }
    (docs_dir / "pilot_seed_variance.json").write_text(json.dumps(var_summary, indent=2), encoding="utf-8")

    # Paired differences vs A4_ADAPTIVE_FUSION
    paired_rows = []
    for comp in ("A5_CATEGORY_GATE", "A0_CNN_ONLY", "A1_SWIN_ONLY"):
        for m in ("v1_macro_pixel_aupr", "v1_macro_aupro", "v1_macro_image_auroc", "v2_macro_pixel_aupr"):
            diffs = []
            for s in SEEDS:
                v_c = [r[m] for r in ep_rows if r["architecture"] == comp and r["seed"] == s][0]
                v_a4 = [r[m] for r in ep_rows if r["architecture"] == "A4_ADAPTIVE_FUSION" and r["seed"] == s][0]
                diffs.append(v_c - v_a4)
            paired_rows.append({
                "comparison": f"{comp}_minus_A4",
                "metric": m,
                "diff_seed42": round(diffs[0], 4),
                "diff_seed123": round(diffs[1], 4),
                "diff_seed456": round(diffs[2], 4),
                "mean_diff": round(float(np.mean(diffs)), 4),
                "std_diff": round(float(np.std(diffs, ddof=1)), 4),
                "positive_seeds": sum(1 for d in diffs if d > 0),
            })
    with open(docs_dir / "pilot_paired_differences.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(paired_rows[0].keys()))
        w.writeheader()
        w.writerows(paired_rows)

    (docs_dir / "category_conditioning_analysis.json").write_text(json.dumps(cond_analysis, indent=2), encoding="utf-8")

    # Generate core Phase 3B figures
    # 1. Training & Val loss curves (seed 42)
    plt.figure(figsize=(10, 4.5))
    for arch in ARCHES:
        with open(output_root / f"{arch}_seed42/training_log.csv") as f:
            lg = list(csv.DictReader(f))
        plt.plot([int(x["successful_updates"]) for x in lg], [float(x["train_loss"]) for x in lg], label=f"{arch} train")
    plt.xlabel("Successful Updates"); plt.ylabel("Train Loss"); plt.title("Pilot Training Loss Trajectories (Seed 42)")
    plt.legend(); plt.tight_layout(); plt.savefig(fig_dir / "01_training_loss_trajectories.png", dpi=150); plt.close()

    plt.figure(figsize=(10, 4.5))
    for arch in ARCHES:
        with open(output_root / f"{arch}_seed42/training_log.csv") as f:
            lg = list(csv.DictReader(f))
        plt.plot([int(x["successful_updates"]) for x in lg], [float(x["val_dice"]) for x in lg], label=arch)
    plt.xlabel("Successful Updates"); plt.ylabel("Val Synthetic Dice"); plt.title("Validation Dice Trajectories (Seed 42)")
    plt.legend(); plt.tight_layout(); plt.savefig(fig_dir / "02_validation_metric_trajectories.png", dpi=150); plt.close()

    # 3 & 4. Seed results & Mean +/- Std
    plt.figure(figsize=(8, 4.5))
    for i, arch in enumerate(ARCHES):
        vals = var_summary[arch]["v1_macro_pixel_aupr"]["seeds"]
        plt.scatter([i] * 3, vals, s=60, zorder=3)
        plt.errorbar(i, var_summary[arch]["v1_macro_pixel_aupr"]["mean"], yerr=var_summary[arch]["v1_macro_pixel_aupr"]["std"], fmt="s", color="black", capsize=5)
    plt.xticks(range(len(ARCHES)), ARCHES, rotation=20); plt.ylabel("V1 Macro Pixel AUPR"); plt.title("Individual Seed Results & Mean±SD (Endpoint 1740)")
    plt.tight_layout(); plt.savefig(fig_dir / "03_seed_results_and_variance.png", dpi=150); plt.close()

    # 5. Paired A5 - A4 differences
    a5_diffs = [r for r in paired_rows if r["comparison"] == "A5_CATEGORY_GATE_minus_A4" and r["metric"] == "v1_macro_pixel_aupr"][0]
    plt.figure(figsize=(6, 4))
    plt.bar(["Seed 42", "Seed 123", "Seed 456"], [a5_diffs["diff_seed42"], a5_diffs["diff_seed123"], a5_diffs["diff_seed456"]], color="#4f46e5")
    plt.axhline(0, color="black", lw=1); plt.ylabel("A5 - A4 (V1 Pixel AUPR)"); plt.title("Paired A5 vs A4 Differences")
    plt.tight_layout(); plt.savefig(fig_dir / "04_paired_a4_vs_a5.png", dpi=150); plt.close()

    # 6. Representative matched localization across 4 architectures
    anom_idx = int(torch.where(suites["V1"]["labels"] == 1)[0][0])
    fig, axes = plt.subplots(1, 6, figsize=(14, 3))
    axes[0].imshow(denormalize_imagenet(suites["V1"]["images"][anom_idx]).permute(1, 2, 0).numpy()); axes[0].set_title("Input", fontsize=8); axes[0].axis("off")
    axes[1].imshow(suites["V1"]["masks"][anom_idx].squeeze().numpy(), cmap="gray"); axes[1].set_title("GT Mask", fontsize=8); axes[1].axis("off")
    for k, arch in enumerate(ARCHES, start=2):
        axes[k].imshow(sample_vis_maps[arch], cmap="jet", vmin=0, vmax=1); axes[k].set_title(arch.split("_")[0], fontsize=8); axes[k].axis("off")
    plt.tight_layout(); plt.savefig(fig_dir / "05_matched_localizations.png", dpi=150); plt.close()

    print("PILOT ANALYSIS COMPLETE! Summary V1 Macro Pixel AUPR:")
    for arch in ARCHES:
        print(f"  {arch}: mean={var_summary[arch]['v1_macro_pixel_aupr']['mean']:.4f} +/- {var_summary[arch]['v1_macro_pixel_aupr']['std']:.4f}")


if __name__ == "__main__":
    analyze_pilot()

