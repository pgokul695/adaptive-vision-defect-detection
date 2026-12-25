"""Resumable Phase 3C.1 matrix runner (A3_FIXED_FUSION, A6_FILM, A7_CATEGORY_ADAPTER) with atomic done.json."""

import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))

from model.data.split_manager import SplitManager
from model.stage2 import build_stage2_variant
from model.stage2.trainer import TrainConfig, run_stage2_training


def _is_valid_completed(run_dir: Path, cfg_hash: str, man_hash: str, expected_updates: int = 1740) -> bool:
    done_file = run_dir / "done.json"
    last_ckpt = run_dir / "checkpoints" / "last.pt"
    if not done_file.is_file() or done_file.stat().st_size == 0 or not last_ckpt.is_file():
        return False
    try:
        dm = json.loads(done_file.read_text(encoding="utf-8"))
        if dm.get("config_hash") != cfg_hash or dm.get("manifest_hash") != man_hash:
            return False
        ck = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        return int(ck.get("successful_updates", -1)) == expected_updates
    except Exception:
        return False


def _write_json_atomic(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def run_phase3c1() -> None:
    spec = yaml.safe_load((ROOT_DIR / "docs/phase3c1/phase3c1_matrix.yaml").read_text(encoding="utf-8"))
    manifest_path = ROOT_DIR / spec["manifest_path"]
    dataset_root = ROOT_DIR / spec["dataset_root"]
    output_root = ROOT_DIR / spec["output_root"]
    manifest = SplitManager.load_manifest(manifest_path)

    categories = spec["categories"]
    cat_id_map = {s["category"]: int(s["category_id"]) for s in manifest["samples"] if s["category"] in categories}
    base_cfg = spec["train_config"]

    for seed in spec["seeds"]:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        ref_a4 = build_stage2_variant(
            "A4_ADAPTIVE_FUSION",
            category_id_map=cat_id_map,
            emb_dim=base_cfg["emb_dim"],
            pretrained_backbones=True,
        )
        ref_a4_sd = {k: v.cpu().clone() for k, v in ref_a4.state_dict().items()}
        del ref_a4

        for arch in spec["architectures"]:
            run_dir = output_root / f"{arch}_seed{seed}"
            tcfg = TrainConfig(arch_name=arch, seed=seed, categories=categories, **base_cfg)
            if _is_valid_completed(run_dir, tcfg.config_hash(), manifest["manifest_hash"], expected_updates=1740):
                print(f"[SKIP] {arch} seed={seed} verified complete (1740 updates).")
                continue

            print(f"\n>>> Starting {arch} seed={seed}...")
            t0 = time.perf_counter()
            resume_ckpt = run_dir / "checkpoints" / "last.pt" if (run_dir / "checkpoints" / "last.pt").is_file() else None
            res = run_stage2_training(
                manifest_path=manifest_path,
                dataset_root=dataset_root,
                output_dir=run_dir,
                cfg=tcfg,
                resume_from=resume_ckpt,
                matched_ref_state=ref_a4_sd,
            )
            elapsed = time.perf_counter() - t0
            _write_json_atomic(
                run_dir / "done.json",
                {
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
                },
            )
            print(f"<<< Completed {arch} seed={seed} in {elapsed:.1f}s | updates={res['successful_updates']} | best_val_dice={res['best_val_dice']:.4f}")


if __name__ == "__main__":
    run_phase3c1()

