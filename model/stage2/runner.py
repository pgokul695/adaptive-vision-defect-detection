"""Manifest-driven Phase 3 experiment matrix runner with dry-run & resume support."""

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))

from model.data.split_manager import SplitManager
from model.stage2.trainer import TrainConfig, run_stage2_training


def run_matrix(matrix_path: Path, dry_run: bool = False, resume: bool = True) -> Dict[str, Any]:
    spec = yaml.safe_load(matrix_path.read_text(encoding="utf-8"))
    manifest_path = ROOT_DIR / spec["manifest_path"]
    dataset_root = ROOT_DIR / spec.get("dataset_root", "mvtec_anomaly_detection")
    output_root = ROOT_DIR / spec.get("output_root", "runs/phase3/matrix")
    manifest = SplitManager.load_manifest(manifest_path)

    arches: List[str] = spec["architectures"]
    seeds: List[int] = spec["seeds"]
    categories: List[str] = spec.get("categories")
    base_cfg = spec.get("train_config", {})

    train_count = sum(
        1 for s in manifest["samples"]
        if s["experimental_split"] == "train_nominal"
        and (categories is None or s["category"] in categories)
    )
    bs = int(base_cfg.get("batch_size", 8))
    accum = int(base_cfg.get("grad_accum_steps", 1))
    epochs = int(base_cfg.get("epochs", 15))
    steps_per_epoch = max(1, (train_count + bs - 1) // bs)
    updates_per_traj = (steps_per_epoch // accum) * epochs

    total_runs = len(arches) * len(seeds)
    summary = {
        "matrix_name": spec.get("name", matrix_path.stem),
        "manifest_hash": manifest["manifest_hash"],
        "num_experiments": len(arches),
        "num_seeds": len(seeds),
        "num_trajectories": total_runs,
        "train_images": train_count,
        "optimizer_updates_per_trajectory": updates_per_traj,
        "total_optimizer_updates": updates_per_traj * total_runs,
        "estimated_storage_gb": round(total_runs * 0.28, 2),
        "estimated_vram_gb_batch8": 1.6,
        "dry_run": dry_run,
    }

    if dry_run:
        print(json.dumps(summary, indent=2))
        return summary

    for arch in arches:
        for seed in seeds:
            run_dir = output_root / f"{arch}_seed{seed}"
            done_file = run_dir / "done.json"
            tcfg = TrainConfig(arch_name=arch, seed=seed, categories=categories, **base_cfg)
            if done_file.is_file():
                done_meta = json.loads(done_file.read_text(encoding="utf-8"))
                if done_meta.get("config_hash") == tcfg.config_hash() and done_meta.get("manifest_hash") == manifest["manifest_hash"]:
                    print(f"[SKIP] {arch} seed={seed} already completed.")
                    continue
            resume_ckpt = run_dir / "checkpoints" / "last.pt" if resume else None
            res = run_stage2_training(
                manifest_path=manifest_path,
                dataset_root=dataset_root,
                output_dir=run_dir,
                cfg=tcfg,
                resume_from=resume_ckpt,
            )
            done_file.write_text(json.dumps({
                "config_hash": tcfg.config_hash(),
                "manifest_hash": manifest["manifest_hash"],
                "best_val_dice": res["best_val_dice"],
            }, indent=2), encoding="utf-8")

    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Phase 3 Experiment Matrix Runner")
    p.add_argument("--matrix", required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--no-resume", action="store_true")
    args = p.parse_args()
    run_matrix(Path(args.matrix), dry_run=args.dry_run, resume=not args.no_resume)

