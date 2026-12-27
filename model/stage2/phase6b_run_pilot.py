"""Phase 6B: Five-product pilot of 4-scale adaptive CNN-Swin normal-patch fusion."""
from __future__ import annotations

import hashlib
import json
import random
import resource
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

from model.data.datasets import denormalize_imagenet
from model.data.transforms import PairedTransform
from model.stage2.aupro_reference import compute_reference_aupro
from model.stage2.phase6b_paired_fusion import (
    AlignedFourScaleBackbones,
    FourScalePairedFusion,
    build_paired_bank_for_category,
)
from model.stage2.synthetic import _renormalize, generate_cutpaste

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
AD1_DIR = ROOT_DIR / "mvtec_anomaly_detection"
PILOT_CATS = ["screw", "cable", "grid", "capsule", "wood"]
ARMS = [
    "B0_CNN_ONLY_NN",
    "B1_SWIN_ONLY_NN",
    "B2_FIXED_EQUAL_NN",
    "B3_STATIC_LEARNED_NN",
    "B4_ADAPTIVE_GATE_NN",
    "B4_MEAN_GATE_NN",
    "B4_SHUFFLED_GATE_NN",
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_synthetic_batch(
    imgs_norm: torch.Tensor,
    rng: random.Random,
    anomaly_prob: float = 0.5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Deterministic synthetic cutpaste anomaly batch from normalized images."""
    out_imgs, out_masks = [], []
    for i in range(imgs_norm.shape[0]):
        if rng.random() < anomaly_prob:
            img01 = denormalize_imagenet(imgs_norm[i].cpu())
            cor01, m = generate_cutpaste(img01, rng)
            out_imgs.append(_renormalize(cor01))
            out_masks.append(m.squeeze(0))
        else:
            out_imgs.append(imgs_norm[i].cpu())
            out_masks.append(torch.zeros((224, 224), dtype=torch.float32))
    return torch.stack(out_imgs, dim=0), torch.stack(out_masks, dim=0)


def train_gate_arm(
    arm: str,
    backbones: AlignedFourScaleBackbones,
    banks: Dict[str, Dict[str, Any]],
    train_by_cat: Dict[str, List[Dict[str, Any]]],
    device: torch.device,
    epochs: int = 5,
    batch_size: int = 2,
    lr: float = 1e-3,
    seed: int = 42,
) -> Tuple[FourScalePairedFusion, Dict[str, Any]]:
    model = FourScalePairedFusion(backbones.cnn_channels, backbones.vit_channels, arm=arm).to(device)
    trainable = (
        [model.static_logits, model.margin, model.logit_scale]
        if arm == "B3_STATIC_LEARNED_NN"
        else list(model.gates.parameters()) + [model.margin, model.logit_scale]
    )
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss()
    tf = PairedTransform(profile="test", image_size=224)

    # Pre-load normalized training images per category (sorted deterministically matching bank source_sample_ids)
    imgs_by_cat: Dict[str, torch.Tensor] = {}
    for c in PILOT_CATS:
        recs = sorted(train_by_cat[c], key=lambda x: str(x["sample_id"]))
        assert [r["sample_id"] for r in recs] == banks[c]["source_sample_ids"]
        imgs_by_cat[c] = torch.stack([tf(Image.open(AD1_DIR / r["image_path"]).convert("RGB"), None)[0] for r in recs], dim=0)

    rng = random.Random(seed)
    np_rng = np.random.Generator(np.random.PCG64(seed))
    losses = []
    t0 = time.perf_counter()

    for ep in range(epochs):
        # Build shuffled list of (cat, img_idx) across the 5 categories
        order = [(c, i) for c in PILOT_CATS for i in range(len(imgs_by_cat[c]))]
        perm = np_rng.permutation(len(order))
        # Group by category in microbatches of size 2 for paired bank lookup
        by_cat_idx: Dict[str, List[int]] = defaultdict(list)
        for pi in perm:
            c, i = order[int(pi)]
            by_cat_idx[c].append(i)

        ep_losses = []
        for c in PILOT_CATS:
            idxs = by_cat_idx[c]
            bank_scales = banks[c]["scales"]
            for st in range(0, len(idxs), batch_size):
                b_idxs = idxs[st : st + batch_size]
                raw_b = imgs_by_cat[c][b_idxs]
                syn_b, syn_m = _make_synthetic_batch(raw_b, rng, anomaly_prob=0.5)
                syn_b = syn_b.to(device)
                syn_m = syn_m.to(device)

                with torch.no_grad():
                    cf, vf = backbones.extract_4scales(syn_b)

                out = model.forward_with_bank(cf, vf, bank_scales, exclude_img_indices=b_idxs)
                logits = model.logit_scale * (out["anomaly_map"] - model.margin)
                loss = bce(logits.float(), syn_m.float())
                assert torch.isfinite(loss), "Non-finite loss during gate training"

                opt.zero_grad()
                loss.backward()
                opt.step()
                ep_losses.append(float(loss.item()))
        losses.append(round(float(np.mean(ep_losses)), 5))

    elapsed = time.perf_counter() - t0
    return model, {"epochs": epochs, "epoch_losses": losses, "train_sec": round(elapsed, 2)}


@torch.no_grad()
def predict_category_split(
    model: FourScalePairedFusion,
    backbones: AlignedFourScaleBackbones,
    bank_scales: List[Dict[str, Any]],
    recs: List[Dict[str, Any]],
    device: torch.device,
    override_alphas: torch.Tensor | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    tf = PairedTransform(profile="test", image_size=224)
    scores_all, maps_all, alphas_all = [], [], []
    for st in range(0, len(recs), 4):
        br = recs[st : st + 4]
        imgs = torch.stack([tf(Image.open(AD1_DIR / r["image_path"]).convert("RGB"), None)[0] for r in br], dim=0).to(device)
        cf, vf = backbones.extract_4scales(imgs)
        ov = override_alphas[st : st + len(br)] if override_alphas is not None else None
        out = model.forward_with_bank(cf, vf, bank_scales, exclude_img_indices=None, override_alphas=ov)
        scores_all.append(out["anomaly_score"].cpu().numpy())
        maps_all.append(out["anomaly_map"].cpu().numpy())
        alphas_all.append(out["alphas"].cpu().numpy())
    return (
        np.concatenate(scores_all, axis=0).astype(np.float32),
        np.concatenate(maps_all, axis=0).astype(np.float32),
        np.concatenate(alphas_all, axis=0).astype(np.float32),
    )


def main() -> None:
    docs_dir = ROOT_DIR / "docs/phase6b"
    runs_dir = ROOT_DIR / "runs/phase6b"
    banks_dir = runs_dir / "banks"
    fig_dir = docs_dir / "figures"
    for d in (docs_dir, runs_dir, banks_dir, fig_dir):
        d.mkdir(parents=True, exist_ok=True)

    lock = json.loads((docs_dir / "phase6b_protocol_lock.json").read_text(encoding="utf-8"))
    assert _sha256_file(docs_dir / "phase6b_protocol.yaml") == lock["protocol_sha256"]

    p1 = json.loads((ROOT_DIR / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    train_by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    val_by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    cal_by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    test_by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    cat_id_map: Dict[str, int] = {}

    for s in p1["samples"]:
        c = s["category"]
        if c not in PILOT_CATS:
            continue
        cat_id_map[c] = int(s["category_id"])
        sp = s["experimental_split"]
        if sp == "train_nominal":
            train_by_cat[c].append(s)
        elif sp == "val_nominal":
            val_by_cat[c].append(s)
        elif sp == "calib_nominal":
            cal_by_cat[c].append(s)
        elif sp == "test_final":
            test_by_cat[c].append(s)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbones = AlignedFourScaleBackbones(pretrained=True).to(device)

    # 1. Profile first category (screw) before full construction
    t_prof0 = time.perf_counter()
    screw_bank = build_paired_bank_for_category(backbones, "screw", cat_id_map["screw"], train_by_cat["screw"], max_patches_per_scale=4096, device=device)
    screw_bank_sec = time.perf_counter() - t_prof0
    proj_5cat_bank_min = (screw_bank_sec * 5.0) / 60.0
    print(f"[PROFILE] screw bank build: {screw_bank_sec:.2f}s -> projected 5 cats: {proj_5cat_bank_min:.2f} min")
    assert proj_5cat_bank_min < 10.0, f"Bank build projection too high: {proj_5cat_bank_min:.2f} min"

    # 2. Build & save all 5 paired banks
    banks: Dict[str, Dict[str, Any]] = {"screw": screw_bank}
    bank_inv = []
    for c in PILOT_CATS:
        t_b0 = time.perf_counter()
        if c not in banks:
            banks[c] = build_paired_bank_for_category(backbones, c, cat_id_map[c], train_by_cat[c], max_patches_per_scale=4096, device=device)
        dt_b = time.perf_counter() - t_b0 if c != "screw" else screw_bank_sec
        bp = banks_dir / f"{c}_paired_bank.pt"
        torch.save(banks[c], bp)
        bank_inv.append({
            "category": c,
            "file_sha256": _sha256_file(bp),
            "file_mb": round(bp.stat().st_size / (1024 * 1024), 2),
            "num_train_images": banks[c]["num_train_images"],
            "bank_patches_per_scale": [sc["bank_patches"] for sc in banks[c]["scales"]],
            "build_sec": round(dt_b, 2),
        })
    (docs_dir / "bank_inventory.json").write_text(json.dumps({"banks": bank_inv}, indent=2), encoding="utf-8")

    # 3. Train B3 and B4 gates on synthetic anomalies (train_nominal only)
    b3_model, b3_info = train_gate_arm("B3_STATIC_LEARNED_NN", backbones, banks, train_by_cat, device=device, epochs=5)
    b4_model, b4_info = train_gate_arm("B4_ADAPTIVE_GATE_NN", backbones, banks, train_by_cat, device=device, epochs=5)
    torch.save(b3_model.state_dict(), runs_dir / "b3_static_gate.pt")
    torch.save(b4_model.state_dict(), runs_dir / "b4_adaptive_gate.pt")
    print("[TRAIN] B3:", b3_info, "static_alphas=", torch.sigmoid(b3_model.static_logits).detach().cpu().numpy().round(4).tolist())
    print("[TRAIN] B4:", b4_info)

    # Compute train_nominal mean B4 gate per scale (and per category for dev audit)
    tf = PairedTransform(profile="test", image_size=224)
    train_alphas_all = []
    val_gate_by_cat = {}
    with torch.no_grad():
        for c in PILOT_CATS:
            t_recs = sorted(train_by_cat[c], key=lambda x: str(x["sample_id"]))
            for st in range(0, len(t_recs), 8):
                br = t_recs[st : st + 8]
                imgs = torch.stack([tf(Image.open(AD1_DIR / r["image_path"]).convert("RGB"), None)[0] for r in br], dim=0).to(device)
                cf, vf = backbones.extract_4scales(imgs)
                train_alphas_all.append(b4_model.compute_alphas(cf, vf).cpu().numpy())

            v_recs = sorted(val_by_cat[c], key=lambda x: str(x["sample_id"]))
            v_al = []
            for st in range(0, len(v_recs), 8):
                br = v_recs[st : st + 8]
                imgs = torch.stack([tf(Image.open(AD1_DIR / r["image_path"]).convert("RGB"), None)[0] for r in br], dim=0).to(device)
                cf, vf = backbones.extract_4scales(imgs)
                v_al.append(b4_model.compute_alphas(cf, vf).cpu().numpy())
            val_alphas_c = np.concatenate(v_al, axis=0)
            val_gate_by_cat[c] = {
                "mean_per_scale": val_alphas_c.mean(axis=0).round(4).tolist(),
                "std_per_scale": val_alphas_c.std(axis=0).round(4).tolist(),
            }

    b4_train_mean_alpha = torch.tensor(np.concatenate(train_alphas_all, axis=0).mean(axis=0), dtype=torch.float32)

    # 4. Calibrate all 7 arms on calib_nominal ONLY and freeze lock before test_final
    models_by_arm: Dict[str, FourScalePairedFusion] = {
        "B0_CNN_ONLY_NN": FourScalePairedFusion(backbones.cnn_channels, backbones.vit_channels, arm="B0_CNN_ONLY_NN").to(device),
        "B1_SWIN_ONLY_NN": FourScalePairedFusion(backbones.cnn_channels, backbones.vit_channels, arm="B1_SWIN_ONLY_NN").to(device),
        "B2_FIXED_EQUAL_NN": FourScalePairedFusion(backbones.cnn_channels, backbones.vit_channels, arm="B2_FIXED_EQUAL_NN").to(device),
        "B3_STATIC_LEARNED_NN": b3_model,
        "B4_ADAPTIVE_GATE_NN": b4_model,
        "B4_MEAN_GATE_NN": b4_model,
        "B4_SHUFFLED_GATE_NN": b4_model,
    }
    for m in models_by_arm.values():
        m.eval()

    calib_thresholds: Dict[str, Dict[str, float]] = defaultdict(dict)
    shuf_rng = np.random.default_rng(123)

    for arm in ARMS:
        for c in PILOT_CATS:
            c_recs = sorted(cal_by_cat[c], key=lambda x: str(x["sample_id"]))
            ov = None
            if arm == "B4_MEAN_GATE_NN":
                ov = b4_train_mean_alpha.unsqueeze(0).expand(len(c_recs), 4)
            elif arm == "B4_SHUFFLED_GATE_NN":
                _, _, al_c = predict_category_split(b4_model, backbones, banks[c]["scales"], c_recs, device)
                perm = shuf_rng.permutation(len(c_recs))
                ov = torch.from_numpy(al_c[perm])
            sc_c, _, _ = predict_category_split(models_by_arm[arm], backbones, banks[c]["scales"], c_recs, device, override_alphas=ov)
            calib_thresholds[arm][c] = float(np.quantile(sc_c.astype(np.float64), 0.95))

    eval_lock = {
        "protocol_sha256": lock["protocol_sha256"],
        "b3_ckpt_sha256": _sha256_file(runs_dir / "b3_static_gate.pt"),
        "b4_ckpt_sha256": _sha256_file(runs_dir / "b4_adaptive_gate.pt"),
        "b4_train_mean_alpha": b4_train_mean_alpha.numpy().round(6).tolist(),
        "b3_static_alphas": torch.sigmoid(b3_model.static_logits).detach().cpu().numpy().round(6).tolist(),
        "calib_thresholds_per_category": dict(calib_thresholds),
    }
    (docs_dir / "calibration_and_eval_lock.json").write_text(json.dumps(eval_lock, indent=2), encoding="utf-8")

    # 5. Single locked evaluation on test_final
    cat_rows = []
    run_rows = []
    per_image_records = []
    test_decisions: Dict[Tuple[str, str], np.ndarray] = {}
    test_maps_sample: Dict[str, Dict[str, np.ndarray]] = defaultdict(dict)

    for arm in ARMS:
        t_arm0 = time.perf_counter()
        tot_tp = tot_fp = tot_tn = tot_fn = 0
        for c in PILOT_CATS:
            t_recs = sorted(test_by_cat[c], key=lambda x: str(x["sample_id"]))
            ov = None
            if arm == "B4_MEAN_GATE_NN":
                ov = b4_train_mean_alpha.unsqueeze(0).expand(len(t_recs), 4)
            elif arm == "B4_SHUFFLED_GATE_NN":
                _, _, al_t = predict_category_split(b4_model, backbones, banks[c]["scales"], t_recs, device)
                perm = np.random.default_rng(123 + cat_id_map[c]).permutation(len(t_recs))
                ov = torch.from_numpy(al_t[perm])

            sc_t, mp_t, al_t = predict_category_split(models_by_arm[arm], backbones, banks[c]["scales"], t_recs, device, override_alphas=ov)
            thr = calib_thresholds[arm][c]
            dc_t = (sc_t.astype(np.float64) >= thr).astype(np.int32)
            test_decisions[(arm, c)] = dc_t

            y_img = np.asarray([1 if r["status"] == "anomalous" else 0 for r in t_recs], dtype=np.int32)
            gt_masks = np.stack([
                (np.asarray(Image.open(AD1_DIR / r["mask_path"]).convert("L").resize((224, 224), Image.Resampling.NEAREST)) > 127).astype(np.uint8)
                if r["mask_path"] else np.zeros((224, 224), dtype=np.uint8)
                for r in t_recs
            ], axis=0)

            tn, fp, fn, tp = confusion_matrix(y_img, dc_t, labels=[0, 1]).ravel()
            tot_tp += int(tp); tot_fp += int(fp); tot_tn += int(tn); tot_fn += int(fn)

            img_auroc = float(roc_auc_score(y_img, sc_t))
            img_ap = float(average_precision_score(y_img, sc_t))
            pix_ap = float(average_precision_score(gt_masks.ravel(), mp_t.ravel()))
            aupro30 = float(compute_reference_aupro(mp_t, gt_masks, max_fpr=0.30, connectivity=4)["aupro"])
            aupro05 = float(compute_reference_aupro(mp_t, gt_masks, max_fpr=0.05, connectivity=4)["aupro"])

            cat_rows.append({
                "arm": arm, "category": c,
                "n_normal": int((y_img == 0).sum()), "n_anom": int((y_img == 1).sum()),
                "image_auroc": round(img_auroc, 6), "image_ap": round(img_ap, 6),
                "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
                "recall": round(float(tp / (tp + fn)), 6), "fpr": round(float(fp / (fp + tn)), 6),
                "pixel_ap": round(pix_ap, 6), "aupro_0_30": round(aupro30, 6), "aupro_0_05": round(aupro05, 6),
                "mean_alpha_s0": round(float(al_t[:, 0].mean()), 4),
                "mean_alpha_s3": round(float(al_t[:, 3].mean()), 4),
            })

            # Save first anomalous image per category for visual comparison
            anom_first = next((idx for idx, r in enumerate(t_recs) if r["status"] == "anomalous"), 0)
            test_maps_sample[c][arm] = mp_t[anom_first]

            if arm in ("B0_CNN_ONLY_NN", "B1_SWIN_ONLY_NN", "B3_STATIC_LEARNED_NN", "B4_ADAPTIVE_GATE_NN", "B4_MEAN_GATE_NN", "B4_SHUFFLED_GATE_NN"):
                for idx, r in enumerate(t_recs):
                    per_image_records.append({
                        "arm": arm, "category": c, "sample_id": r["sample_id"],
                        "label": int(y_img[idx]), "score": float(sc_t[idx]), "decision": int(dc_t[idx]),
                    })

        arm_sec = time.perf_counter() - t_arm0
        arm_cat_df = pd.DataFrame([r for r in cat_rows if r["arm"] == arm])
        run_rows.append({
            "arm": arm,
            "macro_image_auroc": round(float(arm_cat_df["image_auroc"].mean()), 6),
            "macro_image_ap": round(float(arm_cat_df["image_ap"].mean()), 6),
            "macro_pixel_ap": round(float(arm_cat_df["pixel_ap"].mean()), 6),
            "macro_aupro_0_30": round(float(arm_cat_df["aupro_0_30"].mean()), 6),
            "macro_aupro_0_05": round(float(arm_cat_df["aupro_0_05"].mean()), 6),
            "tp": tot_tp, "fp": tot_fp, "tn": tot_tn, "fn": tot_fn,
            "pooled_recall": round(float(tot_tp / (tot_tp + tot_fn)), 6),
            "pooled_fpr": round(float(tot_fp / (tot_fp + tot_tn)), 6),
            "macro_recall": round(float(arm_cat_df["recall"].mean()), 6),
            "macro_fpr": round(float(arm_cat_df["fpr"].mean()), 6),
            "eval_sec": round(arm_sec, 2),
        })

    pd.DataFrame(cat_rows).to_csv(docs_dir / "phase6b_per_category_results.csv", index=False)
    pd.DataFrame(run_rows).to_csv(docs_dir / "phase6b_summary.csv", index=False)
    pd.DataFrame(per_image_records).to_csv(runs_dir / "per_image_results.csv", index=False)

    # 6. B0 vs B1 complementarity & B4 recovery
    both_det = b0_only = b1_only = both_miss = b4_rec_b0 = b4_rec_b1 = 0
    for c in PILOT_CATS:
        t_recs = sorted(test_by_cat[c], key=lambda x: str(x["sample_id"]))
        y_img = np.asarray([1 if r["status"] == "anomalous" else 0 for r in t_recs], dtype=np.int32)
        m = y_img == 1
        d0 = test_decisions[("B0_CNN_ONLY_NN", c)][m] == 1
        d1 = test_decisions[("B1_SWIN_ONLY_NN", c)][m] == 1
        d4 = test_decisions[("B4_ADAPTIVE_GATE_NN", c)][m] == 1
        both_det += int((d0 & d1).sum())
        b0_only += int((d0 & ~d1).sum())
        b1_only += int((~d0 & d1).sum())
        both_miss += int((~d0 & ~d1).sum())
        b4_rec_b0 += int((d0 & ~d1 & d4).sum())
        b4_rec_b1 += int((~d0 & d1 & d4).sum())

    # Save visual comparison for screw and cable
    for c in ["screw", "cable", "grid"]:
        t_recs = sorted(test_by_cat[c], key=lambda x: str(x["sample_id"]))
        r0 = next(r for r in t_recs if r["status"] == "anomalous")
        img = Image.open(AD1_DIR / r0["image_path"]).convert("RGB").resize((224, 224))
        gt = Image.open(AD1_DIR / r0["mask_path"]).convert("L").resize((224, 224), Image.Resampling.NEAREST)
        fig, axes = plt.subplots(1, 6, figsize=(18, 3))
        axes[0].imshow(img); axes[0].set_title(f"{c} Input")
        axes[1].imshow(np.asarray(gt) > 127, cmap="gray"); axes[1].set_title("GT Mask")
        for idx_a, arm_k in enumerate(["B0_CNN_ONLY_NN", "B1_SWIN_ONLY_NN", "B3_STATIC_LEARNED_NN", "B4_ADAPTIVE_GATE_NN"], start=2):
            axes[idx_a].imshow(test_maps_sample[c][arm_k], cmap="inferno")
            axes[idx_a].set_title(arm_k.replace("_NN", ""))
        for ax in axes:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(fig_dir / f"branch_fusion_{c}.png", dpi=150)
        plt.close(fig)

    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0

    comp = {
        "b0_vs_b1_anom": {
            "total_anom": both_det + b0_only + b1_only + both_miss,
            "both_detected": both_det,
            "b0_cnn_only": b0_only,
            "b1_swin_only": b1_only,
            "both_missed": both_miss,
            "b4_recovered_from_b0_only": b4_rec_b0,
            "b4_recovered_from_b1_only": b4_rec_b1,
        },
        "val_nominal_b4_gates_by_cat": val_gate_by_cat,
        "peak_host_rss_mb": round(peak_rss_mb, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
    }
    (docs_dir / "phase6b_complementarity.json").write_text(json.dumps(comp, indent=2), encoding="utf-8")
    print("=== PHASE 6B SUMMARY ===")
    print(pd.DataFrame(run_rows).to_string(index=False))
    print("=== COMPLEMENTARITY ===")
    print(json.dumps(comp, indent=2))


if __name__ == "__main__":
    main()

