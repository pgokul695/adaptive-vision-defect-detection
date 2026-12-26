"""Phase 3F.2B Section 3a: Build and hash all 8 MVTec AD2 P0_PATCH_NN banks from ad2_train_fit only."""
from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import torch

from model.stage2.patch_nn import PatchNNDetector, build_category_bank, save_category_bank
from model.stage2.phase3f2_prepare import assert_ad2_normal_only_manifest

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
AD2_ROOT = ROOT_DIR / "mvtec_ad_2"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    docs_dir = ROOT_DIR / "docs/phase3f2b"
    banks_dir = ROOT_DIR / "runs/phase3f2b/banks"
    docs_dir.mkdir(parents=True, exist_ok=True)
    banks_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((ROOT_DIR / "docs/phase3f2a/ad2_normal_manifest.json").read_text(encoding="utf-8"))
    assert_ad2_normal_only_manifest(manifest)

    fit_by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    cat_id_map: Dict[str, int] = {}
    for s in manifest["samples"]:
        cat_id_map[s["category"]] = int(s["category_id"])
        if s["experimental_split"] == "ad2_train_fit":
            # Map experimental_split to 'train_nominal' in-memory only for build_category_bank guard
            fit_by_cat[s["category"]].append({**s, "experimental_split": "train_nominal"})

    categories = sorted(cat_id_map.keys())
    assert len(categories) == 8
    assert sum(len(v) for v in fit_by_cat.values()) == 2276

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector = PatchNNDetector(pretrained=True).to(device)
    detector.eval()

    inventory = []
    total_bytes = 0
    t_all = time.perf_counter()

    for cat in categories:
        b_path = banks_dir / f"{cat}_bank.pt"
        tb0 = time.perf_counter()
        b_dict = build_category_bank(
            detector, cat, cat_id_map[cat], fit_by_cat[cat], AD2_ROOT, device, sample_fraction=0.10, batch_size=16
        )
        save_category_bank(b_dict, b_path)
        dt = time.perf_counter() - tb0
        fbytes = b_path.stat().st_size
        total_bytes += fbytes
        inventory.append({
            "category": cat,
            "category_id": cat_id_map[cat],
            "num_fit_images": b_dict["num_train_images"],
            "total_patches": b_dict["total_patches"],
            "bank_patches": b_dict["bank_patches"],
            "bank_sha256": b_dict["bank_sha256"],
            "file_sha256": _sha256_file(b_path),
            "file_mb": round(fbytes / (1024 * 1024), 2),
            "build_sec": round(dt, 2),
        })
        print(f"[AD2-BANK] {cat:12s}: imgs={b_dict['num_train_images']:3d} patches={b_dict['bank_patches']:5d} size={fbytes/(1024*1024):.1f}MB time={dt:.1f}s")

    out = {
        "model": "P0_PATCH_NN",
        "dataset": "mvtec_ad_2",
        "fit_split": "ad2_train_fit",
        "total_fit_images": 2276,
        "total_bank_mb": round(total_bytes / (1024 * 1024), 2),
        "total_build_sec": round(time.perf_counter() - t_all, 2),
        "banks": inventory,
    }
    (docs_dir / "p0_bank_inventory.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"All 8 AD2 banks built in {out['total_build_sec']}s ({out['total_bank_mb']} MB)")


if __name__ == "__main__":
    main()

