"""Phase 3D Task 3D.2 & 3D.3: Official Stage 2 test_final inference and lossless prediction preservation."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from model.data.samplers import ManifestDataset, collate_multi_category
from model.data.split_manager import SplitManager
from model.stage2 import build_stage2_variant

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
ARCHES = ["A0_CNN_ONLY", "A3_FIXED_FUSION", "A4_ADAPTIVE_FUSION", "A6_FILM"]
SEEDS = [42, 123, 456]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def main() -> None:
    lock = json.loads((ROOT_DIR / "docs/phase3d/evaluation_lock.json").read_text(encoding="utf-8"))
    calib_all = json.loads((ROOT_DIR / "docs/phase3d/calibration_artifacts.json").read_text(encoding="utf-8"))
    spec = yaml.safe_load((ROOT_DIR / "docs/phase3c2/phase3c2_matrix.yaml").read_text(encoding="utf-8"))
    manifest = SplitManager.load_manifest(ROOT_DIR / spec["manifest_path"])
    assert manifest["manifest_hash"] == lock["manifest_hash"]

    ds_root = ROOT_DIR / spec["dataset_root"]
    cat_id_map = {s["category"]: int(s["category_id"]) for s in manifest["samples"]}

    test_ds = ManifestDataset(
        manifest=manifest,
        dataset_root=ds_root,
        split="test_final",
        task="stage2",
        profile="test",
        image_size=224,
    )
    assert len(test_ds) == 1725, f"Expected 1725 test_final samples, got {len(test_ds)}"
    sample_ids_check = [s["sample_id"] for s in test_ds.samples]
    assert len(set(sample_ids_check)) == 1725, "Duplicate sample_ids in test_final!"
    for s in test_ds.samples:
        assert s["official_split"] == "test"
        assert s["status"] in ("normal", "anomalous")

    dl = DataLoader(
        test_ds,
        batch_size=8,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_multi_category,
    )

    pred_dir = ROOT_DIR / "runs/phase3d/predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    gt_path = ROOT_DIR / "runs/phase3d/test_final_gt.npz"

    # Extract GT metadata & masks once (independent of model predictions)
    if not gt_path.exists():
        gt_sample_ids: List[str] = []
        gt_cats: List[str] = []
        gt_defects: List[str] = []
        gt_labels: List[int] = []
        gt_orig_h: List[int] = []
        gt_orig_w: List[int] = []
        gt_masks: List[np.ndarray] = []
        for batch in dl:
            gt_sample_ids.extend(batch["sample_id"])
            gt_cats.extend(batch["category"])
            gt_defects.extend(batch["defect_type"])
            gt_labels.extend(batch["label"].tolist())
            for tm in batch["transform_meta"]:
                gt_orig_h.append(int(tm["orig_height"]))
                gt_orig_w.append(int(tm["orig_width"]))
            gt_masks.append((batch["mask"].squeeze(1).numpy() > 0.5).astype(np.uint8))
        np.savez_compressed(
            gt_path,
            sample_id=np.asarray(gt_sample_ids),
            category=np.asarray(gt_cats),
            defect_type=np.asarray(gt_defects),
            label=np.asarray(gt_labels, dtype=np.int32),
            orig_h=np.asarray(gt_orig_h, dtype=np.int32),
            orig_w=np.asarray(gt_orig_w, dtype=np.int32),
            gt_masks=np.concatenate(gt_masks, axis=0),
        )
        print(f"Saved test_final GT archive: {gt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inventory_runs: List[Dict[str, Any]] = []

    for arch in ARCHES:
        for seed in SEEDS:
            run_key = f"{arch}_seed{seed}"
            npz_path = pred_dir / f"{run_key}.npz"
            done_path = pred_dir / f"{run_key}.done.json"

            ckpt_path = ROOT_DIR / spec["output_root"] / run_key / "checkpoints" / "last.pt"
            ckpt_sha = _sha256_file(ckpt_path)
            assert ckpt_sha == lock["checkpoint_hashes"][run_key]
            cal = calib_all["runs"][run_key]
            img_thr = float(cal["global_image_threshold"])
            pix_thr = float(cal["global_pixel_threshold"])

            if done_path.exists() and npz_path.exists():
                d = json.loads(done_path.read_text(encoding="utf-8"))
                if d.get("num_records") == 1725 and d.get("checkpoint_sha256") == ckpt_sha and _sha256_file(npz_path) == d.get("npz_sha256"):
                    print(f"[SKIP] {run_key} already verified (1725 records)")
                    inventory_runs.append(d)
                    continue

            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model = build_stage2_variant(arch, category_id_map=cat_id_map, emb_dim=32, pretrained_backbones=True).to(device)
            model.load_state_dict(ckpt["model_state_dict"], strict=True)
            model.eval()

            sids: List[str] = []
            scores: List[float] = []
            maps: List[np.ndarray] = []
            with torch.no_grad():
                for batch in dl:
                    imgs = batch["image"].to(device)
                    cids = batch["category_id"].to(device)
                    out = model(imgs, category_ids=cids)
                    sids.extend(batch["sample_id"])
                    scores.extend(out["anomaly_score"].detach().cpu().numpy().astype(np.float32).tolist())
                    maps.append(out["anomaly_map"].squeeze(1).detach().cpu().numpy().astype(np.float32))

            assert sids == sample_ids_check, f"Sample ID order mismatch for {run_key}"
            scores_arr = np.asarray(scores, dtype=np.float32)
            maps_arr = np.concatenate(maps, axis=0)  # (1725, 224, 224) float32
            decisions = (scores_arr >= img_thr).astype(np.uint8)
            mask_05 = (maps_arr >= 0.5).astype(np.uint8)
            mask_cal = (maps_arr >= pix_thr).astype(np.uint8)

            tmp_npz = pred_dir / f"{run_key}.tmp.npz"
            np.savez_compressed(
                tmp_npz,
                sample_id=np.asarray(sids),
                anomaly_score=scores_arr,
                calibrated_decision=decisions,
                anomaly_map=maps_arr,
                pred_mask_0_5=mask_05,
                pred_mask_calib=mask_cal,
            )
            os.replace(tmp_npz, npz_path)
            npz_sha = _sha256_file(npz_path)

            done_rec = {
                "run_key": run_key,
                "arch": arch,
                "seed": seed,
                "num_records": len(sids),
                "checkpoint_sha256": ckpt_sha,
                "calibration_sha256": cal["artifact_sha256"],
                "global_image_threshold": img_thr,
                "global_pixel_threshold": pix_thr,
                "npz_path": str(npz_path.relative_to(ROOT_DIR)),
                "npz_sha256": npz_sha,
                "npz_size_mb": round(npz_path.stat().st_size / (1024 * 1024), 2),
            }
            _atomic_write_json(done_path, done_rec)
            inventory_runs.append(done_rec)
            print(f"[DONE] {run_key}: 1725 records, size={done_rec['npz_size_mb']} MB, mean_score={float(scores_arr.mean()):.4f}")

    total_records = sum(r["num_records"] for r in inventory_runs)
    assert total_records == 20700, f"Expected 20700 records, got {total_records}"
    inv_out = {
        "total_trajectories": len(inventory_runs),
        "total_prediction_records": total_records,
        "gt_archive_path": str(gt_path.relative_to(ROOT_DIR)),
        "gt_archive_sha256": _sha256_file(gt_path),
        "runs": inventory_runs,
    }
    _atomic_write_json(ROOT_DIR / "docs/phase3d/final_prediction_inventory.json", inv_out)
    print(f"Phase 3D official inference complete: {total_records} records preserved.")


if __name__ == "__main__":
    main()
