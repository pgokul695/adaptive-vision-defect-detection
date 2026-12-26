"""Phase 3F.2A: AD2 split guards, dry-run matrix, bounded GTX 1650 normal-only profiling & eval lock gate."""
from __future__ import annotations

import argparse
import hashlib
import json
import resource
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import yaml
from PIL import Image

from model.data.transforms import PairedTransform, TransformMetadata, invert_map_to_original
from model.stage2 import build_stage2_variant
from model.stage2.aupro_reference import compute_reference_aupro
from model.stage2.losses import Stage2Loss
from model.stage2.patch_nn import PatchNNDetector, build_category_bank

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
AD2_ROOT = ROOT_DIR / "mvtec_ad_2"


def assert_ad2_normal_only_manifest(manifest: Dict[str, Any]) -> None:
    """Fail closed if any test path or calib->train leakage exists."""
    fit_ids, dev_ids, cal_ids = set(), set(), set()
    for s in manifest["samples"]:
        rel = str(s["image_path"]).lower()
        if "test" in rel or s["official_split"] not in ("train", "validation") or s["status"] != "normal":
            raise RuntimeError(f"Forbidden sample in AD2 normal-only manifest: {s['sample_id']}")
        sp = s["experimental_split"]
        if sp == "ad2_train_fit":
            assert s["official_split"] == "train"
            fit_ids.add(s["sample_id"])
        elif sp == "ad2_dev_val":
            assert s["official_split"] == "train"
            dev_ids.add(s["sample_id"])
        elif sp == "ad2_calib_nominal":
            assert s["official_split"] == "validation"
            cal_ids.add(s["sample_id"])
        else:
            raise RuntimeError(f"Unknown split {sp}")
    assert fit_ids.isdisjoint(dev_ids) and fit_ids.isdisjoint(cal_ids) and dev_ids.isdisjoint(cal_ids)


def verify_ad2_eval_lock(lock_path: Path) -> Dict[str, Any]:
    """Refuse to run official AD2 evaluation without a verified final lock."""
    if not lock_path.is_file():
        raise FileNotFoundError(f"Refusing AD2 evaluation: missing lock file {lock_path}")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if lock.get("status") != "authorized_final_eval" or not lock.get("protocol_sha256"):
        raise RuntimeError("Refusing AD2 evaluation: lock is not authorized for final eval.")
    return lock


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()

    docs_dir = ROOT_DIR / "docs/phase3f2a"
    manifest = json.loads((docs_dir / "ad2_normal_manifest.json").read_text(encoding="utf-8"))
    assert_ad2_normal_only_manifest(manifest)

    proto_path = docs_dir / "phase3f2_protocol_v1.yaml"
    proto_sha = hashlib.sha256(proto_path.read_bytes()).hexdigest()
    proto = yaml.safe_load(proto_path.read_text(encoding="utf-8"))

    matrix = {
        "protocol_sha256": proto_sha,
        "manifest_hash": manifest["manifest_hash"],
        "counts": manifest["counts"],
        "runs": [
            {"model": "P0_PATCH_NN", "seed": "deterministic_42", "fit_images": manifest["counts"]["ad2_train_fit"]},
            *[{"model": a, "seed": s, "fit_images": manifest["counts"]["ad2_train_fit"], "updates": 4275}
              for s in [42, 123, 456] for a in ["A3_FIXED_FUSION", "A0_CNN_ONLY"]],
        ],
    }
    (docs_dir / "dry_run_matrix.json").write_text(json.dumps(matrix, indent=2), encoding="utf-8")

    if args.dry_run:
        print("AD2 Dry-Run Matrix:", json.dumps(matrix, indent=2))
        return

    if args.profile:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        fit_by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        cat_id_map: Dict[str, int] = {}
        for s in manifest["samples"]:
            cat_id_map[s["category"]] = int(s["category_id"])
            if s["experimental_split"] == "ad2_train_fit":
                fit_by_cat[s["category"]].append(s)

        # 1. Profile P0 on 40 train_fit images of 'can' (deterministic subset)
        sub_recs = sorted(fit_by_cat["can"], key=lambda x: str(x["sample_id"]))[:40]
        # Temporarily adapt split field check via in-memory copy
        p0_recs = [{**r, "experimental_split": "train_nominal"} for r in sub_recs]
        det = PatchNNDetector(pretrained=True).to(device)
        det.eval()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        b_sub = build_category_bank(det, "can", cat_id_map["can"], p0_recs, AD2_ROOT, device, sample_fraction=0.10, batch_size=8)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        p0_build_40_s = time.perf_counter() - t0
        p0_vram = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0.0
        del det, b_sub
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # 2. Profile A3 & A0 20 training steps (batch=4) on synthetic dummy tensors (no test data!)
        step_times = {}
        vram_train = {}
        loss_fn = Stage2Loss(mode="focal_dice")
        for arch in ["A0_CNN_ONLY", "A3_FIXED_FUSION"]:
            m = build_stage2_variant(arch, category_id_map=cat_id_map, emb_dim=32, pretrained_backbones=True).to(device)
            m.set_training_mode("F")
            opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-4)
            bx = torch.randn(4, 3, 224, 224, device=device)
            by = torch.zeros(4, 1, 224, 224, device=device); by[:, :, 80:120, 80:120] = 1.0
            bc = torch.full((4,), cat_id_map["can"], dtype=torch.long, device=device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            for _ in range(3):
                opt.zero_grad()
                out = m(bx, category_ids=bc)
                l, _ = loss_fn(out["anomaly_map"], by)
                l.backward(); opt.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            ts = time.perf_counter()
            for _ in range(15):
                opt.zero_grad()
                out = m(bx, category_ids=bc)
                l, _ = loss_fn(out["anomaly_map"], by)
                l.backward(); opt.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            step_times[arch] = (time.perf_counter() - ts) / 15.0
            vram_train[arch] = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0.0
            del m, opt
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # 3. Profile full-resolution (2448x2048) CPU AUPRO@0.05 cost on 10 synthetic maps
        t_au0 = time.perf_counter()
        rng = np.random.default_rng(0)
        fm = rng.uniform(0, 1, size=(10, 2048, 2448)).astype(np.float32)
        fg = np.zeros((10, 2048, 2448), dtype=np.uint8); fg[:5, 100:150, 100:150] = 1
        _ = compute_reference_aupro(fm, fg, max_fpr=0.05)
        aupro_10_s = time.perf_counter() - t_au0

        # Projections: 2,276 train_fit images -> 569 microbatches/epoch * 15 epochs = 8,535 microbatches (4,275 updates)
        p0_proj_min = (p0_build_40_s / 40.0) * 2276.0 / 60.0 + 2.0  # +2 min calib/eval
        a0_proj_hr = (step_times["A0_CNN_ONLY"] * 8535.0) / 3600.0
        a3_proj_hr = (step_times["A3_FIXED_FUSION"] * 8535.0) / 3600.0
        prof = {
            "measured": {
                "p0_40imgs_build_sec": round(p0_build_40_s, 2),
                "p0_peak_vram_mb": round(p0_vram, 2),
                "a0_microbatch_sec": round(step_times["A0_CNN_ONLY"], 4),
                "a0_train_vram_mb": round(vram_train["A0_CNN_ONLY"], 2),
                "a3_microbatch_sec": round(step_times["A3_FIXED_FUSION"], 4),
                "a3_train_vram_mb": round(vram_train["A3_FIXED_FUSION"], 2),
                "fullres_2448x2048_aupro05_10imgs_sec": round(aupro_10_s, 2),
                "host_max_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2),
            },
            "projected_full_ad2": {
                "p0_only_minutes": round(p0_proj_min, 2),
                "p0_bank_storage_gb": round((2276 * 784 * 0.10 * 1536 * 4) / (1024 ** 3), 2),
                "a0_per_seed_hours": round(a0_proj_hr, 2),
                "a3_per_seed_hours": round(a3_proj_hr, 2),
                "full_matrix_3seeds_hours": round(3 * (a0_proj_hr + a3_proj_hr) + p0_proj_min / 60.0, 2),
                "lower_cost_option": "Run P0 (~4 min) + 1 seed each of A3 & A0 (~4.5 hr) or P0-only (~4 min) before committing to 3 seeds (~13.5 hr)",
            },
        }
        (docs_dir / "resource_profile.json").write_text(json.dumps(prof, indent=2), encoding="utf-8")
        print("AD2 Profile:", json.dumps(prof, indent=2))


if __name__ == "__main__":
    main()

