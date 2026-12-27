"""Phase 3F.2B Section 3b: Matched AD2 Stage 2 training runner (A3_FIXED_FUSION & A0_CNN_ONLY)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

from model.stage2 import build_stage2_variant
from model.stage2.phase3f2_prepare import assert_ad2_normal_only_manifest
from model.stage2.trainer import TrainConfig, run_stage2_training

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
AD2_ROOT = ROOT_DIR / "mvtec_ad_2"
ARCHES = ["A3_FIXED_FUSION", "A0_CNN_ONLY"]
EXPECTED_UPDATES = 4275  # 2276 images, batch=4 -> 569 microbatches/epoch, accum=2 -> 285 updates/epoch * 15 = 4275


def _build_p1_runtime_manifest(ad2_norm_path: Path, out_path: Path) -> Path:
    m = json.loads(ad2_norm_path.read_text(encoding="utf-8"))
    assert_ad2_normal_only_manifest(m)
    split_map = {"ad2_train_fit": "train_nominal", "ad2_dev_val": "val_nominal", "ad2_calib_nominal": "calib_nominal"}
    p1_samples = []
    for s in m["samples"]:
        p1_samples.append({
            "sample_id": s["sample_id"],
            "source_image_id": s["source_image_id"],
            "dataset_id": "mvtec_ad2",
            "dataset_version": "2.0",
            "category": s["category"],
            "category_id": int(s["category_id"]),
            "official_split": s["official_split"],
            "experimental_split": split_map[s["experimental_split"]],
            "image_path": s["image_path"],
            "mask_path": None,
            "status": "normal",
            "defect_type": "good",
            "defect_label_id": 0,
            "width": int(s["width"]),
            "height": int(s["height"]),
            "channels": 3,
            "group_id": s["source_image_id"],
            "image_sha256": s["image_sha256"],
            "mask_sha256": None,
            "provenance": "mvtec_ad2",
            "has_mask": False,
            "license": "CC-BY-NC-SA-4.0",
        })
    out_obj = {
        "manifest_version": "1.0",
        "protocol": "P1_ONE_CLASS",
        "protocol_version": "1.0",
        "dataset_id": "mvtec_ad2",
        "source_normal_manifest_hash": m["manifest_hash"],
        "samples": p1_samples,
    }
    out_obj["manifest_hash"] = hashlib.sha256(json.dumps(out_obj, sort_keys=True).encode("utf-8")).hexdigest()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    return out_path


def _atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _check_frozen_backbone_invariance(model_init_sd: Dict[str, torch.Tensor], last_pt: Path) -> float:
    last_sd = torch.load(last_pt, map_location="cpu", weights_only=False)["model_state_dict"]
    max_diff = 0.0
    for k, v in model_init_sd.items():
        if (k.startswith("cnn_backbone.") or k.startswith("vit_backbone.")) and k in last_sd:
            d = float((v.float() - last_sd[k].float()).abs().max())
            if d > max_diff:
                max_diff = d
    assert max_diff == 0.0, f"Frozen backbone/BN mutated! max_diff={max_diff}"
    return max_diff


def run_ad2_matrix(seeds: List[int]) -> None:
    runs_root = ROOT_DIR / "runs/phase3f2b/matrix"
    runs_root.mkdir(parents=True, exist_ok=True)
    runtime_manifest = _build_p1_runtime_manifest(
        ROOT_DIR / "docs/phase3f2a/ad2_normal_manifest.json",
        ROOT_DIR / "runs/phase3f2b/ad2_p1_runtime_manifest.json",
    )
    m_raw = json.loads(runtime_manifest.read_text(encoding="utf-8"))
    cat_id_map = {s["category"]: int(s["category_id"]) for s in m_raw["samples"]}
    cats = sorted(cat_id_map.keys())

    for seed in seeds:
        # Matched initialization from A3_FIXED_FUSION for this seed
        torch.manual_seed(seed)
        ref_model = build_stage2_variant("A3_FIXED_FUSION", category_id_map=cat_id_map, emb_dim=32, pretrained_backbones=True)
        ref_sd = {k: v.clone() for k, v in ref_model.state_dict().items()}
        del ref_model

        for arch in ARCHES:
            run_dir = runs_root / f"{arch}_seed{seed}"
            done_path = run_dir / "done.json"
            last_pt = run_dir / "checkpoints" / "last.pt"

            if done_path.exists() and last_pt.exists():
                d = json.loads(done_path.read_text(encoding="utf-8"))
                ckpt = torch.load(last_pt, map_location="cpu", weights_only=False)
                if d.get("status") == "completed" and int(ckpt.get("successful_updates", -1)) == EXPECTED_UPDATES:
                    print(f"[SKIP] {arch} seed={seed} already verified ({EXPECTED_UPDATES} updates)")
                    continue

            resume_ckpt = last_pt if last_pt.exists() else None
            print(f"\n>>> Starting AD2 {arch} seed={seed} (resumed={resume_ckpt is not None})...")
            cfg = TrainConfig(
                arch_name=arch,
                seed=seed,
                categories=cats,
                training_mode="F",
                emb_dim=32,
                image_size=224,
                batch_size=4,
                grad_accum_steps=2,
                epochs=15,
                backbone_lr=1e-5,
                head_lr=1e-4,
                weight_decay=1e-4,
                grad_clip_norm=1.0,
                use_amp=False,
                sampling="category_balanced",
                synthetic_strategy="mixed",
                synthetic_prob=0.5,
                loss_mode="focal_dice",
                patience=999,
                snapshot_steps=[0, 1069, 2138, 3207, 4275],
            )
            t0 = time.perf_counter()
            rolling_id = hashlib.sha256()
            rolling_img = hashlib.sha256()
            rolling_msk = hashlib.sha256()
            mb_count = 0
            checkpoints_fp: Dict[str, Any] = {}

            def _on_mb(ep: int, st: int, sids: List[str], b_img: torch.Tensor, b_msk: torch.Tensor) -> None:
                nonlocal mb_count
                mb_count += 1
                rolling_id.update("|".join(sids).encode("utf-8"))
                rolling_img.update(b_img.detach().cpu().numpy().tobytes())
                rolling_msk.update(b_msk.detach().cpu().numpy().tobytes())
                if st == 569:  # end of each epoch (includes final 4-image microbatch)
                    checkpoints_fp[f"epoch_{ep}"] = {
                        "microbatches": mb_count,
                        "ids_sha256": rolling_id.hexdigest(),
                        "imgs_sha256": rolling_img.hexdigest(),
                        "masks_sha256": rolling_msk.hexdigest(),
                    }

            res = run_stage2_training(
                manifest_path=runtime_manifest,
                dataset_root=AD2_ROOT,
                output_dir=run_dir,
                cfg=cfg,
                resume_from=resume_ckpt,
                matched_ref_state=ref_sd,
                record_witness=True,
                on_microbatch_fn=_on_mb,
            )
            elapsed = time.perf_counter() - t0
            assert int(res["successful_updates"]) == EXPECTED_UPDATES
            bn_diff = _check_frozen_backbone_invariance(ref_sd, last_pt)
            fp_out = {
                "arch_name": arch,
                "seed": seed,
                "total_microbatches": mb_count,
                "final_ids_sha256": rolling_id.hexdigest(),
                "final_imgs_sha256": rolling_img.hexdigest(),
                "final_masks_sha256": rolling_msk.hexdigest(),
                "epoch_checkpoints": checkpoints_fp,
            }
            _atomic_write_json(run_dir / "input_fingerprints.json", fp_out)
            done_rec = {
                "arch_name": arch,
                "seed": seed,
                "resumed": resume_ckpt is not None,
                "successful_updates": int(res["successful_updates"]),
                "amp_skipped_steps": int(res.get("amp_skipped_steps", 0)),
                "best_val_dice": float(res.get("best_val_dice", 0.0)),
                "elapsed_sec": round(elapsed, 2),
                "frozen_backbone_bn_max_diff": bn_diff,
                "witness_head_sha256": res.get("witness_head_sha256"),
                "init_checksums": res.get("init_checksums", {}),
                "status": "completed",
            }
            _atomic_write_json(done_path, done_rec)
            print(f"<<< Completed AD2 {arch} seed={seed} in {elapsed:.1f}s | updates={res['successful_updates']} | ids={fp_out['final_ids_sha256'][:12]}")

        # Verify paired input fingerprints match identically between A3 and A0 before next seed
        fp_a3 = json.loads((runs_root / f"A3_FIXED_FUSION_seed{seed}" / "input_fingerprints.json").read_text(encoding="utf-8"))
        fp_a0 = json.loads((runs_root / f"A0_CNN_ONLY_seed{seed}" / "input_fingerprints.json").read_text(encoding="utf-8"))
        for k in ("total_microbatches", "final_ids_sha256", "final_imgs_sha256", "final_masks_sha256", "epoch_checkpoints"):
            assert fp_a3[k] == fp_a0[k], f"Paired input mismatch on seed={seed} key={k}!"
        print(f"[PAIRED-VERIFIED] seed={seed}: all {fp_a3['total_microbatches']} microbatches (IDs, inputs, masks) matched 100% between A3 and A0!")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    args = p.parse_args()
    run_ad2_matrix(args.seeds)

