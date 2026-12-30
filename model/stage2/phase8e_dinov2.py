"""Phase 8E: Frozen DINOv2 ViT-S/14 scale-2 extractor, alignment verification, bank build, and N2 fit."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import resource
import time
from typing import Any, Dict, List

import numpy as np
from PIL import Image
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.data.transforms import PairedTransform
from model.stage2.phase6e_density_study import chunked_min_sq_dist
from tests.test_phase6e_nested_banks import expand_2x2_nested_indices

ROOT = Path(__file__).resolve().parents[2]
AD1_DIR = ROOT / "mvtec_anomaly_detection"
DOCS_8E = ROOT / "docs/phase8e"
RUNS_8E = ROOT / "runs/phase8e"
CATS = ["screw", "cable", "grid", "capsule", "wood"]


class FrozenDINOv2Scale2(nn.Module):
    """Official frozen non-register DINOv2 ViT-S/14 mapped from 32x32 -> 28x28."""

    def __init__(self) -> None:
        super().__init__()
        self.model = timm.create_model(
            "vit_small_patch14_dinov2.lvd142m",
            pretrained=True,
            img_size=448,
        )
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.model.forward_features(x)  # (B, 1 + 1024, 384), post-norm
        patch_tokens = tokens[:, 1:, :]          # Exclude CLS token -> (B, 1024, 384)
        b = patch_tokens.shape[0]
        feat_32 = patch_tokens.transpose(1, 2).reshape(b, 384, 32, 32)
        feat_28 = F.interpolate(feat_32, size=(28, 28), mode="bilinear", align_corners=False)
        return F.normalize(feat_28, p=2, dim=1)


def verify_alignment_and_provenance(dino: FrozenDINOv2Scale2, device: torch.device) -> Dict[str, Any]:
    # 1. Synthetic corner/center orientation test on 448x448
    img = torch.zeros((1, 3, 448, 448), device=device, dtype=torch.float32)
    img[:, :, 0:56, 0:56] = 3.0       # top-left corner perturbation
    img[:, :, 392:448, 392:448] = -3.0  # bottom-right corner perturbation
    base = torch.zeros((1, 3, 448, 448), device=device, dtype=torch.float32)
    with torch.no_grad():
        f_pert = dino(img)[0]   # (384, 28, 28)
        f_base = dino(base)[0]
        norms = torch.linalg.norm(f_pert, dim=0)
        assert f_pert.shape == (384, 28, 28)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)
        diff = torch.linalg.norm(f_pert - f_base, dim=0)  # (28, 28)
        tl_diff = float(diff[0:4, 0:4].mean().item())
        br_diff = float(diff[24:28, 24:28].mean().item())
        ctr_diff = float(diff[12:16, 12:16].mean().item())
        assert tl_diff > ctr_diff and br_diff > ctr_diff

    # 2. Record cache file hash & metadata
    hf_dir = Path.home() / ".cache/huggingface/hub/models--timm--vit_small_patch14_dinov2.lvd142m"
    weight_files = list(hf_dir.rglob("*.safetensors")) + list(hf_dir.rglob("*.bin")) + list(hf_dir.rglob("*.pth"))
    w_info = []
    for wf in weight_files:
        if wf.is_file():
            h = hashlib.sha256(wf.read_bytes()).hexdigest()
            w_info.append({"path": str(wf), "size_bytes": wf.stat().st_size, "sha256": h})

    return {
        "model_name": "vit_small_patch14_dinov2.lvd142m",
        "timm_version": timm.__version__,
        "license": "Apache-2.0",
        "patch_grid_at_448": [32, 32],
        "aligned_grid": [28, 28],
        "descriptor_dim": 384,
        "cls_excluded": True,
        "l2_normalized": True,
        "alignment_test": {
            "top_left_diff": round(tl_diff, 4),
            "bottom_right_diff": round(br_diff, 4),
            "center_diff": round(ctr_diff, 4),
            "passed": bool(tl_diff > ctr_diff and br_diff > ctr_diff),
        },
        "weight_files": w_info,
    }


def _get_sel_b_and_sources(cat: str, n_imgs: int) -> tuple[np.ndarray, np.ndarray]:
    b224 = torch.load(ROOT / f"runs/phase6b/banks/{cat}_paired_bank.pt", map_location="cpu", weights_only=False)
    idx224 = np.asarray(b224["scales"][2]["selected_indices"], dtype=np.int64)
    img_idx = idx224 // (14 * 14)
    rem = idx224 % (14 * 14)
    y224, x224 = rem // 14, rem % 14
    idx_a = img_idx * (28 * 28) + (2 * y224) * 28 + (2 * x224)
    sel_b = expand_2x2_nested_indices(idx_a, 28, 28)
    src_all = np.repeat(np.arange(n_imgs, dtype=np.int32), 784)
    return sel_b, src_all[sel_b]


def process_category(
    cat: str,
    dino: FrozenDINOv2Scale2,
    train_samples: List[Dict[str, Any]],
    calib_samples: List[Dict[str, Any]],
    test_samples: List[Dict[str, Any]],
    device: torch.device,
    profile_only: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    tf448 = PairedTransform(profile="test", image_size=448)
    recs_tr = sorted(train_samples, key=lambda x: str(x["sample_id"]))
    n_tr = len(recs_tr)

    # Extract train_nominal (batch size 1)
    tr_feats = torch.empty((n_tr, 784, 384), dtype=torch.float32)
    with torch.no_grad():
        for i, r in enumerate(recs_tr):
            img = tf448(Image.open(AD1_DIR / r["image_path"]).convert("RGB"), None)[0].unsqueeze(0).to(device)
            f28 = dino(img)[0].permute(1, 2, 0).reshape(784, 384).cpu()
            tr_feats[i] = f28

    sel_b, bank_src_idx = _get_sel_b_and_sources(cat, n_tr)
    bank_src_sids = np.array([str(recs_tr[idx]["sample_id"]) for idx in bank_src_idx])
    dino_bank = tr_feats.reshape(n_tr * 784, 384)[torch.from_numpy(sel_b).long()].to(device)

    # Leave-one-image-out raw distances verified by stable sample_id
    dv2_raw_tr = np.zeros((n_tr, 28, 28), dtype=np.float32)
    excluded_counts = []
    with torch.no_grad():
        for i, r in enumerate(recs_tr):
            sid_i = str(r["sample_id"])
            valid = torch.from_numpy(bank_src_sids != sid_i).to(device)
            excluded_counts.append(int((~valid).sum().item()))
            q = tr_feats[i].to(device)
            dv2_raw_tr[i] = chunked_min_sq_dist(q, dino_bank[valid]).view(28, 28).cpu().numpy()

    norm_dino = float(dv2_raw_tr.mean()) + 1e-6
    dv2_tr = dv2_raw_tr / norm_dino
    sorted_dino_tr = np.sort(dv2_tr.ravel()).astype(np.float32)
    n_tot = len(sorted_dino_tr)
    idx_ge = np.searchsorted(sorted_dino_tr, dv2_tr.ravel(), side="left")
    e_tr = -np.log((1.0 + (n_tot - idx_ge)) / (n_tot + 1.0))
    n2_scale = max(float(e_tr.mean()), 1e-6)

    if profile_only:
        dt = time.perf_counter() - t0
        vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        return {
            "category": cat, "n_train": n_tr, "elapsed_s": round(dt, 2),
            "peak_vram_mb": round(vram_mb, 2), "peak_rss_mb": round(rss_mb, 2),
            "min_excluded": int(min(excluded_counts)), "max_excluded": int(max(excluded_counts)),
            "norm_dino": norm_dino, "n2_scale": n2_scale,
        }

    def _extract_split(recs: List[Dict[str, Any]]) -> np.ndarray:
        recs_s = sorted(recs, key=lambda x: str(x["sample_id"]))
        out = np.zeros((len(recs_s), 28, 28), dtype=np.float32)
        with torch.no_grad():
            for i, r in enumerate(recs_s):
                img = tf448(Image.open(AD1_DIR / r["image_path"]).convert("RGB"), None)[0].unsqueeze(0).to(device)
                q = dino(img)[0].permute(1, 2, 0).reshape(784, 384)
                out[i] = (chunked_min_sq_dist(q, dino_bank) / norm_dino).view(28, 28).cpu().numpy()
        return out

    dv2_cal = _extract_split(calib_samples)
    dv2_test = _extract_split(test_samples)

    cat_dir = RUNS_8E / "cache" / cat
    cat_dir.mkdir(parents=True, exist_ok=True)
    bank_path = cat_dir / "dino_bank_and_splits.npz"
    np.savez(
        bank_path,
        dino_bank=dino_bank.cpu().numpy().astype(np.float32),
        bank_src_idx=bank_src_idx,
        sorted_dino_tr=sorted_dino_tr,
        norm_dino=np.array([norm_dino], dtype=np.float64),
        n2_scale=np.array([n2_scale], dtype=np.float64),
        dv2_cal=dv2_cal,
        dv2_test=dv2_test,
    )
    del dino_bank, tr_feats
    torch.cuda.empty_cache()
    dt = time.perf_counter() - t0
    vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return {
        "category": cat, "n_train": n_tr, "n_calib": len(calib_samples), "n_test": len(test_samples),
        "elapsed_s": round(dt, 2), "peak_vram_mb": round(vram_mb, 2), "peak_rss_mb": round(rss_mb, 2),
        "min_excluded": int(min(excluded_counts)), "max_excluded": int(max(excluded_counts)),
        "norm_dino": norm_dino, "n2_scale": n2_scale,
        "npz_sha256": hashlib.sha256(bank_path.read_bytes()).hexdigest(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile-only", action="store_true")
    ap.add_argument("--run-all", action="store_true")
    args = ap.parse_args()

    DOCS_8E.mkdir(parents=True, exist_ok=True)
    RUNS_8E.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dino = FrozenDINOv2Scale2().to(device)
    prov = verify_alignment_and_provenance(dino, device)
    (DOCS_8E / "backbone_provenance_and_alignment.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")

    p1 = json.loads((ROOT / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text())
    splits: Dict[str, Dict[str, List[Dict[str, Any]]]] = {c: defaultdict(list) for c in CATS}
    for s in p1["samples"]:
        if s["category"] in CATS:
            splits[s["category"]][s["experimental_split"]].append(s)

    if args.profile_only:
        res = process_category("screw", dino, splits["screw"]["train_nominal"], splits["screw"]["calib_nominal"], splits["screw"]["test_final"], device, profile_only=True)
        res["projected_5cat_gpu_min"] = round(res["elapsed_s"] * (1858 / 320) / 60.0, 2)
        (DOCS_8E / "resource_profile.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print("PROFILE COMPLETE:", json.dumps(res, indent=2))
    else:
        inv = []
        for c in CATS:
            r = process_category(c, dino, splits[c]["train_nominal"], splits[c]["calib_nominal"], splits[c]["test_final"], device, profile_only=False)
            inv.append(r)
            print(f"DONE {c}: elapsed={r['elapsed_s']}s vram={r['peak_vram_mb']}MB rss={r['peak_rss_mb']}MB", flush=True)
        (DOCS_8E / "bank_and_norm_inventory.json").write_text(json.dumps(inv, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

