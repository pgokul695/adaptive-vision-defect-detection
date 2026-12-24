"""Execute the 12-trajectory Phase 3B pilot matrix with matched initialization & snapshot saving."""

import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict

import numpy as np
import torch
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))

from model.data.split_manager import SplitManager
from model.stage2 import build_stage2_variant
from model.stage2.trainer import TrainConfig, run_stage2_training


def run_pilot() -> None:
    spec = yaml.safe_load((ROOT_DIR / "docs/phase3/phase3b_pilot_matrix.yaml").read_text(encoding="utf-8"))
    manifest_path = ROOT_DIR / spec["manifest_path"]
    dataset_root = ROOT_DIR / spec["dataset_root"]
    output_root = ROOT_DIR / spec["output_root"]
    manifest = SplitManager.load_manifest(manifest_path)

    categories = spec["categories"]
    cat_id_map = {s["category"]: int(s["category_id"]) for s in manifest["samples"] if s["category"] in categories}
    base_cfg = spec["train_config"]

    for seed in spec["seeds"]:
        # Build matched reference A4 initial weights for this seed
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        ref_a4 = build_stage2_variant("A4_ADAPTIVE_FUSION", category_id_map=cat_id_map, emb_dim=base_cfg["emb_dim"], pretrained_backbones=True)
        ref_a4_sd = {k: v.cpu().clone() for k, v in ref_a4.state_dict().items()}
        del ref_a4

        for arch in spec["architectures"]:
            run_dir = output_root / f"{arch}_seed{seed}"
            done_file = run_dir / "done.json"
            tcfg = TrainConfig(arch_name=arch, seed=seed, categories=categories, **base_cfg)
            if done_file.is_file():
                dm = json.loads(done_file.read_text(encoding="utf-8"))
                if dm.get("config_hash") == tcfg.config_hash() and dm.get("manifest_hash") == manifest["manifest_hash"]:
                    print(f"[SKIP] {arch} seed={seed} already completed.")
                    continue

            print(f"\n>>> Starting {arch} seed={seed} (epochs={tcfg.epochs}, bs={tcfg.batch_size}, accum={tcfg.grad_accum_steps})...")
            t0 = time.perf_counter()
            resume_ckpt = run_dir / "checkpoints" / "last.pt" if (run_dir / "checkpoints" / "last.pt").is_file() else None
            matched_ref = ref_a4_sd if arch in ("A4_ADAPTIVE_FUSION", "A5_CATEGORY_GATE") else None

            res = run_stage2_training(
                manifest_path=manifest_path,
                dataset_root=dataset_root,
                output_dir=run_dir,
                cfg=tcfg,
                resume_from=resume_ckpt,
                matched_ref_state=matched_ref,
            )
            elapsed = time.perf_counter() - t0
            done_file.write_text(json.dumps({
                "arch_name": arch,
                "seed": seed,
                "config_hash": tcfg.config_hash(),
                "manifest_hash": manifest["manifest_hash"],
                "successful_updates": res["successful_updates"],
                "amp_skipped_steps": res["amp_skipped_steps"],
                "best_val_dice": res["best_val_dice"],
                "elapsed_sec": round(elapsed, 2),
                "init_checksums": res["init_checksums"],
                "status": "completed",
            }, indent=2), encoding="utf-8")
            print(f"<<< Completed {arch} seed={seed} in {elapsed:.1f}s | updates={res['successful_updates']} | best_val_dice={res['best_val_dice']:.4f}")


if __name__ == "__main__":
    run_pilot()

