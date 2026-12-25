"""Phase 3D Task 3D.0 (Pre-evaluation integrity gate & lock) and Task 3D.1 (Operational calibration)."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import torch
import yaml

from model.data.leakage import LeakageAuditor
from model.data.split_manager import SplitManager
from model.stage2 import build_stage2_variant
from model.stage2.calibration import Stage2Calibrator

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
ARCHES = ["A0_CNN_ONLY", "A3_FIXED_FUSION", "A4_ADAPTIVE_FUSION", "A6_FILM"]
SEEDS = [42, 123, 456]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    out_dir = ROOT_DIR / "docs/phase3d"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)

    # 1. Disk space check
    free_gb = shutil.disk_usage(ROOT_DIR).free / (1024 ** 3)
    assert free_gb >= 10.0, f"Insufficient disk space: {free_gb:.2f} GiB"

    # 2. Git revision & source fingerprint
    git_rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT_DIR, text=True).strip()
    git_status = subprocess.check_output(["git", "status", "-s"], cwd=ROOT_DIR, text=True).strip()
    key_files = [
        "docs/phase3c2/phase3c2_matrix.yaml",
        "docs/phase3c2/phase3d_evaluation_plan.md",
        "model/stage2/trainer.py",
        "model/stage2/calibration.py",
        "model/stage2/evaluator.py",
        "model/metrics.py",
        "model/data/manifests/v1/p1_one_class_mvtec_ad1.json",
    ]
    source_hashes = {p: _sha256_file(ROOT_DIR / p) for p in key_files}

    # 3. Manifest & split verification (without opening test images)
    spec = yaml.safe_load((ROOT_DIR / "docs/phase3c2/phase3c2_matrix.yaml").read_text(encoding="utf-8"))
    manifest_path = ROOT_DIR / spec["manifest_path"]
    manifest = SplitManager.load_manifest(manifest_path)
    LeakageAuditor.assert_clean(manifest, expected_protocol="P1_ONE_CLASS")

    split_counts: Dict[str, int] = {}
    for s in manifest["samples"]:
        sp = s["experimental_split"]
        split_counts[sp] = split_counts.get(sp, 0) + 1
    assert split_counts.get("train_nominal") == 2905
    assert split_counts.get("val_nominal") == 362
    assert split_counts.get("calib_nominal") == 362
    assert split_counts.get("test_final") == 1725

    categories = sorted({s["category"] for s in manifest["samples"]})
    assert len(categories) == 15
    cat_id_map = {s["category"]: int(s["category_id"]) for s in manifest["samples"]}

    # 4. Verify all 12 endpoint checkpoints + loadability + calibration
    ckpt_ref = json.loads((ROOT_DIR / "docs/phase3c2/phase3c2_checkpoint_checksums.json").read_text(encoding="utf-8"))
    ref_map = {(r["arch"], int(r["seed"])): r for r in ckpt_ref}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds_root = ROOT_DIR / spec["dataset_root"]

    inventory: List[Dict[str, Any]] = []
    calib_artifacts: Dict[str, Any] = {
        "protocol": "P1_ONE_CLASS",
        "manifest_hash": manifest["manifest_hash"],
        "target_fpr": 0.05,
        "quantile_method": "numpy.quantile(linear)",
        "comparison_operator": ">=",
        "score_composition": "image_score=top_k_mean, pixel_calibration=quantile_0.95_of_per_image_p99",
        "num_calib_total": 362,
        "runs": {},
    }

    for arch in ARCHES:
        for seed in SEEDS:
            run_dir = ROOT_DIR / spec["output_root"] / f"{arch}_seed{seed}"
            done_meta = json.loads((run_dir / "done.json").read_text(encoding="utf-8"))
            last_pt = run_dir / "checkpoints" / "last.pt"
            actual_sha = _sha256_file(last_pt)
            expected_sha = ref_map[(arch, seed)]["last_pt_sha256"]
            assert actual_sha == expected_sha, f"SHA mismatch for {arch} seed={seed}"
            assert int(done_meta["successful_updates"]) == 5460
            assert int(done_meta.get("amp_skipped_steps", 0)) == 0
            assert done_meta.get("manifest_hash") == manifest["manifest_hash"]

            ckpt = torch.load(last_pt, map_location=device, weights_only=False)
            assert int(ckpt["successful_updates"]) == 5460

            model = build_stage2_variant(arch, category_id_map=cat_id_map, emb_dim=32, pretrained_backbones=True).to(device)
            model.load_state_dict(ckpt["model_state_dict"], strict=True)
            model.eval()

            cal = Stage2Calibrator.calibrate(
                model, manifest, ds_root, device, target_fpr=0.05, categories=categories
            )
            cal_json = json.dumps(cal, sort_keys=True).encode("utf-8")
            cal["artifact_sha256"] = _sha256_bytes(cal_json)
            calib_artifacts["runs"][f"{arch}_seed{seed}"] = cal

            inventory.append({
                "arch": arch,
                "seed": seed,
                "checkpoint_tag": "endpoint_5460",
                "checkpoint_path": str(last_pt.relative_to(ROOT_DIR)),
                "sha256": actual_sha,
                "successful_updates": int(ckpt["successful_updates"]),
                "amp_skipped_steps": int(done_meta.get("amp_skipped_steps", 0)),
                "resumed": bool(done_meta.get("resumed", False)),
                "witness_head_sha256": done_meta.get("witness_head_sha256"),
                "witness_status": "verified_seed42_head" if seed == 42 else "seed_configured_no_witness_recorded",
                "pretrained_backbones": "resnet50_imagenet1k_v1+swin_tiny_patch4_window7_224",
                "legacy_initialized": False,
                "global_image_threshold": cal["global_image_threshold"],
                "global_pixel_threshold": cal["global_pixel_threshold"],
                "calibration_sha256": cal["artifact_sha256"],
            })
            print(f"[GATE+CALIB] {arch} s={seed}: sha={actual_sha[:12]} img_thr={cal['global_image_threshold']:.4f} pix_thr={cal['global_pixel_threshold']:.4f}")

    (out_dir / "final_checkpoint_inventory.json").write_text(json.dumps(inventory, indent=2), encoding="utf-8")
    (out_dir / "calibration_artifacts.json").write_text(json.dumps(calib_artifacts, indent=2), encoding="utf-8")

    lock = {
        "phase": "3D",
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_revision": git_rev,
        "git_dirty_files": git_status.splitlines() if git_status else [],
        "source_hashes": source_hashes,
        "manifest_hash": manifest["manifest_hash"],
        "split_counts": split_counts,
        "categories": categories,
        "architectures": ARCHES,
        "seeds": SEEDS,
        "checkpoint_tag": "endpoint_5460",
        "resolution": 224,
        "precision": "fp32",
        "conditioning": "ground_truth_category_id",
        "primary_endpoint": "macro_pixel_ap (sklearn.metrics.average_precision_score, per-category macro average)",
        "primary_comparisons": [
            "A4_ADAPTIVE_FUSION - A3_FIXED_FUSION",
            "A6_FILM - A4_ADAPTIVE_FUSION",
            "A4_ADAPTIVE_FUSION - A0_CNN_ONLY",
            "A3_FIXED_FUSION - A0_CNN_ONLY",
        ],
        "calibration_policy": "P1 calib_nominal (N=362) quantile 0.95 (target_fpr=0.05), global + per-category logged",
        "checkpoint_hashes": {f"{r['arch']}_seed{r['seed']}": r["sha256"] for r in inventory},
        "free_disk_gb": round(free_gb, 2),
    }
    (out_dir / "evaluation_lock.json").write_text(json.dumps(lock, indent=2), encoding="utf-8")
    print("Phase 3D gate & calibration freeze complete.")


if __name__ == "__main__":
    main()
