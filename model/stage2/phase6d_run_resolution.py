"""Phase 6D: Matched 224x224 vs 448x448 resolution study at fixed 4,096 bank size (dev only)."""
from __future__ import annotations

import hashlib
import json
import random
import resource
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

from model.backbones.cnn_backbone import CNNBackbone
from model.backbones.vit_backbone import ViTBackbone
from model.data.transforms import PairedTransform, invert_map_to_original
from model.stage2.aupro_bounded import compute_bounded_aupro
from model.stage2.phase6b_paired_fusion import _chunked_sq_dists

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
AD1_DIR = ROOT_DIR / "mvtec_anomaly_detection"
PILOT_CATS = ["screw", "cable", "grid", "capsule", "wood"]
ARMS = ["B0_CNN_ONLY_NN", "B1_SWIN_ONLY_NN", "FIXED_0010_NN"]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class AlignedBackbonesRes(torch.nn.Module):
    def __init__(self, img_size: int) -> None:
        super().__init__()
        self.img_size = img_size
        self.cnn = CNNBackbone("resnet50", pretrained=True, out_indices=(1, 2, 3, 4))
        self.vit = ViTBackbone("swin_tiny_patch4_window7_224", pretrained=True, out_indices=(0, 1, 2, 3), img_size=img_size)
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def extract_4scales(self, x: torch.Tensor) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        cf = self.cnn(x)
        vf = self.vit(x)
        for s in range(4):
            assert cf[s].shape[-2:] == vf[s].shape[-2:]
        return cf, vf


@torch.no_grad()
def build_448_bank_matched(
    bb448: AlignedBackbonesRes,
    bank224: Dict[str, Any],
    train_samples: List[Dict[str, Any]],
    device: torch.device,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    tf448 = PairedTransform(profile="test", image_size=448)
    recs = sorted(train_samples, key=lambda x: str(x["sample_id"]))
    assert [r["sample_id"] for r in recs] == bank224["source_sample_ids"]
    n_imgs = len(recs)

    cnn_per_scale = [[] for _ in range(4)]
    swin_per_scale = [[] for _ in range(4)]
    hw_448 = [(0, 0)] * 4

    for st in range(0, n_imgs, 4):
        br = recs[st : st + 4]
        imgs = torch.stack([tf448(Image.open(AD1_DIR / r["image_path"]).convert("RGB"), None)[0] for r in br], dim=0).to(device)
        cf, vf = bb448.extract_4scales(imgs)
        for s in range(4):
            hw_448[s] = (cf[s].shape[2], cf[s].shape[3])
            cnn_per_scale[s].append(cf[s].permute(0, 2, 3, 1).reshape(len(br), -1, cf[s].shape[1]).cpu().float())
            swin_per_scale[s].append(vf[s].permute(0, 2, 3, 1).reshape(len(br), -1, vf[s].shape[1]).cpu().float())

    scales_448 = []
    coverage_stats = {}
    for s in range(4):
        sc224 = bank224["scales"][s]
        h224, w224 = sc224["grid"]
        h448, w448 = hw_448[s]
        assert (h448, w448) == (2 * h224, 2 * w224)

        p224 = h224 * w224
        p448 = h448 * w448
        sel224 = sc224["selected_indices"]
        img_i = sel224 // p224
        rem = sel224 % p224
        y224, x224 = rem // w224, rem % w224
        sel448 = img_i * p448 + (2 * y224) * w448 + (2 * x224)
        assert len(np.unique(sel448)) == len(sel448) == len(sel224)

        c_all = torch.cat(cnn_per_scale[s], dim=0)
        v_all = torch.cat(swin_per_scale[s], dim=0)
        c_flat = c_all.reshape(n_imgs * p448, c_all.shape[2])
        v_flat = v_all.reshape(n_imgs * p448, v_all.shape[2])
        src_idx_all = torch.arange(n_imgs, dtype=torch.int32).unsqueeze(1).expand(n_imgs, p448).reshape(-1)

        sel_t = torch.from_numpy(sel448).long()
        c_bank = c_flat[sel_t].to(device)
        v_bank = v_flat[sel_t].to(device)
        src_bank = src_idx_all[sel_t].to(device)

        c_mins, v_mins = [], []
        for i in range(n_imgs):
            valid_m = src_bank != i
            dc = _chunked_sq_dists(c_all[i].to(device), c_bank[valid_m])
            dv = _chunked_sq_dists(v_all[i].to(device), v_bank[valid_m])
            c_mins.append(dc.min(dim=1).values.mean().item())
            v_mins.append(dv.min(dim=1).values.mean().item())

        scales_448.append({
            "scale": s,
            "grid": (h448, w448),
            "total_patches": int(n_imgs * p448),
            "bank_patches": int(len(sel448)),
            "selected_indices": sel448.astype(np.int64),
            "source_img_idx": src_bank.cpu(),
            "cnn_bank": c_bank.cpu(),
            "swin_bank": v_bank.cpu(),
            "norm_cnn": float(np.mean(c_mins)) + 1e-6,
            "norm_swin": float(np.mean(v_mins)) + 1e-6,
        })
        coverage_stats[f"scale_{s}"] = {
            "cov_224": round(len(sel224) / float(n_imgs * p224), 6),
            "cov_448": round(len(sel448) / float(n_imgs * p448), 6),
        }

    return {
        "category": bank224["category"],
        "category_id": bank224["category_id"],
        "num_train_images": n_imgs,
        "source_sample_ids": bank224["source_sample_ids"],
        "scales": scales_448,
    }, coverage_stats


def _generate_source_res_fixture(img_pil: Image.Image, kind: str, py_rng: random.Random, np_rng: np.random.Generator) -> Tuple[Image.Image, np.ndarray]:
    """Generate synthetic corruption directly at source-image resolution (H, W)."""
    arr = np.asarray(img_pil, dtype=np.uint8).copy()
    h, w = arr.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    if kind == "clean":
        return img_pil, mask
    if kind == "tiny_scar":
        # Thin scratch ~2-4 px wide, ~25-45 px long (< 0.2% area at ~900x900)
        length = py_rng.randint(max(18, int(0.03 * min(h, w))), max(30, int(0.06 * min(h, w))))
        thickness = py_rng.randint(2, 4)
        y0 = py_rng.randint(int(0.15 * h), int(0.75 * h))
        x0 = py_rng.randint(int(0.15 * w), int(0.75 * w))
        ang = py_rng.uniform(0, np.pi)
        y1 = int(np.clip(y0 + length * np.sin(ang), 2, h - 3))
        x1 = int(np.clip(x0 + length * np.cos(ang), 2, w - 3))
        cv2.line(mask, (x0, y0), (x1, y1), 1, thickness=thickness)
        # Local intensity/contrast scratch
        delta = py_rng.choice([-55, 55])
        sc_arr = np.clip(arr.astype(np.int16) + delta, 0, 255).astype(np.uint8)
        arr[mask == 1] = sc_arr[mask == 1]
        return Image.fromarray(arr), mask
    if kind == "medium_patch":
        ph = py_rng.randint(int(0.08 * h), int(0.15 * h))
        pw = py_rng.randint(int(0.08 * w), int(0.15 * w))
        sy, sx = py_rng.randint(0, h - ph), py_rng.randint(0, w - pw)
        dy, dx = py_rng.randint(0, h - ph), py_rng.randint(0, w - pw)
        patch = arr[sy : sy + ph, sx : sx + pw].copy()
        noise = np_rng.normal(0, 18, size=patch.shape)
        patch = np.clip(patch.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        arr[dy : dy + ph, dx : dx + pw] = patch
        mask[dy : dy + ph, dx : dx + pw] = 1
        return Image.fromarray(arr), mask
    raise ValueError(kind)


@torch.no_grad()
def score_single_image(
    bb: AlignedBackbonesRes,
    bank_scales: List[Dict[str, Any]],
    img_tensor: torch.Tensor,
    orig_hw: Tuple[int, int],
    device: torch.device,
) -> Dict[str, Tuple[float, np.ndarray]]:
    """Return {arm: (image_score, native_res_map)} for B0, B1, FIXED_0010."""
    sz = bb.img_size
    cf, vf = bb.extract_4scales(img_tensor.unsqueeze(0).to(device))
    dc_ups, dv_ups = [], []
    for s in range(4):
        sc_d = bank_scales[s]
        qc = cf[s][0].permute(1, 2, 0).reshape(-1, cf[s].shape[1])
        qv = vf[s][0].permute(1, 2, 0).reshape(-1, vf[s].shape[1])
        dc = _chunked_sq_dists(qc, sc_d["cnn_bank"].to(device)) / float(sc_d["norm_cnn"])
        dv = _chunked_sq_dists(qv, sc_d["swin_bank"].to(device)) / float(sc_d["norm_swin"])
        hs, ws = cf[s].shape[2], cf[s].shape[3]
        dc_min = dc.min(dim=1).values.view(1, 1, hs, ws)
        dv_min = dv.min(dim=1).values.view(1, 1, hs, ws)
        # Joint FIXED_0010 at scale s: Swin at 0,1,3; CNN at 2
        dc_ups.append(F.interpolate(dc_min, size=(sz, sz), mode="bilinear", align_corners=False).squeeze())
        dv_ups.append(F.interpolate(dv_min, size=(sz, sz), mode="bilinear", align_corners=False).squeeze())

    m_b0 = (0.25 * sum(dc_ups)).cpu().numpy().astype(np.float32)
    m_b1 = (0.25 * sum(dv_ups)).cpu().numpy().astype(np.float32)
    m_0010 = (0.25 * (dv_ups[0] + dv_ups[1] + dc_ups[2] + dv_ups[3])).cpu().numpy().astype(np.float32)

    oh, ow = orig_hw
    out = {}
    for arm_k, m_sz in [("B0_CNN_ONLY_NN", m_b0), ("B1_SWIN_ONLY_NN", m_b1), ("FIXED_0010_NN", m_0010)]:
        sc = float(m_sz.max())
        m_nat = cv2.resize(m_sz, (ow, oh), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        out[arm_k] = (sc, m_nat)
    return out


def main() -> None:
    docs_dir = ROOT_DIR / "docs/phase6d"
    runs_dir = ROOT_DIR / "runs/phase6d"
    banks_448_dir = runs_dir / "banks_448"
    fig_dir = docs_dir / "figures"
    scratch_dir = runs_dir / "tmp_scratch"
    for d in (docs_dir, runs_dir, banks_448_dir, fig_dir, scratch_dir):
        d.mkdir(parents=True, exist_ok=True)

    lock = json.loads((docs_dir / "phase6d_protocol_lock.json").read_text(encoding="utf-8"))
    assert _sha256_file(docs_dir / "phase6d_protocol.yaml") == lock["protocol_sha256"]

    p1 = json.loads((ROOT_DIR / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    train_by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    val_by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for s in p1["samples"]:
        if s["category"] in PILOT_CATS:
            if s["experimental_split"] == "train_nominal":
                train_by_cat[s["category"]].append(s)
            elif s["experimental_split"] == "val_nominal":
                val_by_cat[s["category"]].append(s)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bb224 = AlignedBackbonesRes(224).to(device)
    bb448 = AlignedBackbonesRes(448).to(device)

    # 1. Profile screw first
    t_p0 = time.perf_counter()
    bank224_screw = torch.load(ROOT_DIR / "runs/phase6b/banks/screw_paired_bank.pt", map_location="cpu", weights_only=False)
    bank448_screw, cov_screw = build_448_bank_matched(bb448, bank224_screw, train_by_cat["screw"], device)
    dt_screw_bank = time.perf_counter() - t_p0
    proj_min = (dt_screw_bank * 5.0) / 60.0 + 3.0
    print(f"[PROFILE] screw 448 bank: {dt_screw_bank:.2f}s -> est total 5-cat pilot: {proj_min:.2f} min")
    assert proj_min < 25.0

    # 2. Build/save 448 banks for all 5 categories
    banks224 = {"screw": bank224_screw}
    banks448 = {"screw": bank448_screw}
    cov_all = {"screw": cov_screw}
    for c in PILOT_CATS:
        if c not in banks224:
            banks224[c] = torch.load(ROOT_DIR / f"runs/phase6b/banks/{c}_paired_bank.pt", map_location="cpu", weights_only=False)
            banks448[c], cov_all[c] = build_448_bank_matched(bb448, banks224[c], train_by_cat[c], device)
        torch.save(banks448[c], banks_448_dir / f"{c}_paired_bank_448.pt")

    # 3. Generate deterministic source-resolution fixtures & evaluate 224 vs 448 one category at a time
    tf224 = PairedTransform(profile="test", image_size=224)
    tf448 = PairedTransform(profile="test", image_size=448)
    py_rng = random.Random(2026)
    np_rng = np.random.Generator(np.random.PCG64(2026))

    per_img_rows = []
    cat_arm_res_rows = []
    footprint_stats = {"tiny_zero_224": 0, "tiny_zero_448": 0, "tiny_total": 0}

    for c in PILOT_CATS:
        recs = sorted(val_by_cat[c], key=lambda x: str(x["sample_id"]))
        b224 = banks224[c]["scales"]
        b448 = banks448[c]["scales"]

        # Store native predictions per (res, arm) for category AUPRO & pixel AP
        preds_store = {(res, arm): [] for res in (224, 448) for arm in ARMS}
        masks_native = []
        kinds_list = []
        scores_store = {(res, arm): [] for res in (224, 448) for arm in ARMS}
        sids_list = []

        for r in recs:
            pil_orig = Image.open(AD1_DIR / r["image_path"]).convert("RGB")
            ow, oh = pil_orig.size
            for kind in ("clean", "tiny_scar", "medium_patch"):
                cor_pil, mask_nat = _generate_source_res_fixture(pil_orig, kind, py_rng, np_rng)
                x224, m224, _ = tf224(cor_pil, Image.fromarray(mask_nat * 255, mode="L"))
                x448, m448, _ = tf448(cor_pil, Image.fromarray(mask_nat * 255, mode="L"))

                if kind == "tiny_scar":
                    footprint_stats["tiny_total"] += 1
                    footprint_stats["tiny_zero_224"] += int((m224.numpy() > 0.5).sum() == 0)
                    footprint_stats["tiny_zero_448"] += int((m448.numpy() > 0.5).sum() == 0)

                out224 = score_single_image(bb224, b224, x224, (oh, ow), device)
                out448 = score_single_image(bb448, b448, x448, (oh, ow), device)

                masks_native.append(mask_nat)
                kinds_list.append(kind)
                sids_list.append(r["sample_id"])

                row_rec = {"category": c, "sample_id": r["sample_id"], "kind": kind, "orig_mask_px": int(mask_nat.sum())}
                for arm in ARMS:
                    sc2, mp2 = out224[arm]
                    sc4, mp4 = out448[arm]
                    scores_store[(224, arm)].append(sc2)
                    scores_store[(448, arm)].append(sc4)
                    preds_store[(224, arm)].append(mp2)
                    preds_store[(448, arm)].append(mp4)
                    row_rec[f"score_224_{arm}"] = sc2
                    row_rec[f"score_448_{arm}"] = sc4
                    if kind != "clean":
                        ap2 = float(average_precision_score(mask_nat.ravel(), mp2.ravel()))
                        ap4 = float(average_precision_score(mask_nat.ravel(), mp4.ravel()))
                        row_rec[f"pix_ap_224_{arm}"] = ap2
                        row_rec[f"pix_ap_448_{arm}"] = ap4
                per_img_rows.append(row_rec)

        # Save one tiny_scar figure for screw and cable comparing 224 vs 448 FIXED_0010
        if c in ("screw", "cable"):
            ti = next(idx for idx, k in enumerate(kinds_list) if k == "tiny_scar")
            fig, axes = plt.subplots(1, 4, figsize=(12, 3))
            axes[0].imshow(Image.open(AD1_DIR / recs[ti // 3]["image_path"]).convert("RGB").resize((448, 448))); axes[0].set_title(f"{c} Input")
            axes[1].imshow(cv2.resize(masks_native[ti], (448, 448), interpolation=cv2.INTER_NEAREST), cmap="gray"); axes[1].set_title("Tiny GT Mask")
            axes[2].imshow(cv2.resize(preds_store[(224, "FIXED_0010_NN")][ti], (448, 448)), cmap="inferno"); axes[2].set_title("224 FIXED_0010")
            axes[3].imshow(cv2.resize(preds_store[(448, "FIXED_0010_NN")][ti], (448, 448)), cmap="inferno"); axes[3].set_title("448 FIXED_0010")
            for ax in axes:
                ax.axis("off")
            fig.tight_layout()
            fig.savefig(fig_dir / f"res_224_vs_448_{c}.png", dpi=150)
            plt.close(fig)

        y_img = np.asarray([0 if k == "clean" else 1 for k in kinds_list], dtype=np.int32)
        tiny_idxs = [idx for idx, k in enumerate(kinds_list) if k in ("clean", "tiny_scar")]
        y_tiny = np.asarray([0 if kinds_list[idx] == "clean" else 1 for idx in tiny_idxs], dtype=np.int32)

        for res in (224, 448):
            for arm in ARMS:
                sc_all = np.asarray(scores_store[(res, arm)], dtype=np.float64)
                img_auroc = float(roc_auc_score(y_img, sc_all))
                norm_sc = sc_all[y_img == 0]

                # Exact native-resolution AUPRO@0.05, @0.30, Pixel AP
                m_all = compute_bounded_aupro(
                    ((preds_store[(res, arm)][j], masks_native[j]) for j in range(len(masks_native))),
                    max_fpr=0.30, temp_root=scratch_dir, compute_ap=True,
                )
                m_05 = compute_bounded_aupro(
                    ((preds_store[(res, arm)][j], masks_native[j]) for j in range(len(masks_native))),
                    max_fpr=0.05, temp_root=scratch_dir, compute_ap=False,
                )
                m_tiny = compute_bounded_aupro(
                    ((preds_store[(res, arm)][j], masks_native[j]) for j in tiny_idxs),
                    max_fpr=0.05, temp_root=scratch_dir, compute_ap=True,
                )
                cat_arm_res_rows.append({
                    "category": c, "resolution": res, "arm": arm,
                    "image_auroc": round(img_auroc, 6),
                    "all_pixel_ap": round(float(m_all["pixel_ap"]), 6),
                    "all_aupro_0_30": round(float(m_all["aupro"]), 6),
                    "all_aupro_0_05": round(float(m_05["aupro"]), 6),
                    "tiny_pixel_ap": round(float(m_tiny["pixel_ap"]), 6),
                    "tiny_aupro_0_05": round(float(m_tiny["aupro"]), 6),
                    "norm_p95": round(float(np.quantile(norm_sc, 0.95)), 4),
                    "norm_p99": round(float(np.quantile(norm_sc, 0.99)), 4),
                })

    df_pi = pd.DataFrame(per_img_rows)
    df_cat = pd.DataFrame(cat_arm_res_rows)
    df_pi.to_csv(runs_dir / "per_image_resolution_results.csv", index=False)
    df_cat.to_csv(docs_dir / "phase6d_per_category_results.csv", index=False)

    # Source-grouped paired delta for tiny_scar under FIXED_0010 (448 - 224)
    tiny_df = df_pi[df_pi["kind"] == "tiny_scar"]
    delta_by_src = tiny_df["pix_ap_448_FIXED_0010_NN"] - tiny_df["pix_ap_224_FIXED_0010_NN"]
    macro_summary = df_cat.groupby(["arm", "resolution"])[["image_auroc", "all_pixel_ap", "all_aupro_0_30", "all_aupro_0_05", "tiny_pixel_ap", "tiny_aupro_0_05"]].mean().round(6)
    macro_summary.to_csv(docs_dir / "phase6d_macro_summary.csv")

    summary = {
        "unique_source_images": 127,
        "total_fixture_evaluations": len(df_pi),
        "coverage_224_vs_448": cov_all,
        "tiny_defect_disappeared_counts": footprint_stats,
        "primary_diagnostic_tiny_pix_ap_delta_FIXED_0010": {
            "mean_source_paired_delta": round(float(delta_by_src.mean()), 6),
            "sd_source_paired": round(float(delta_by_src.std(ddof=1)), 6),
            "se_source_paired": round(float(delta_by_src.std(ddof=1) / np.sqrt(len(delta_by_src))), 6),
            "n_unique_sources": int(len(delta_by_src)),
            "helped_count": int((delta_by_src > 1e-4).sum()),
            "harmed_count": int((delta_by_src < -1e-4).sum()),
        },
        "macro_summary": macro_summary.reset_index().to_dict(orient="records"),
        "peak_host_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0, 2),
    }
    (docs_dir / "phase6d_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("=== PHASE 6D MACRO SUMMARY ===")
    print(macro_summary.to_string())
    print("\n=== PRIMARY DIAGNOSTIC ===")
    print(json.dumps(summary["primary_diagnostic_tiny_pix_ap_delta_FIXED_0010"], indent=2))
    print("tiny disappeared:", footprint_stats)


if __name__ == "__main__":
    main()

