"""Phase 3F.2A: Strictly normal-only MVTec AD2 inventory and deterministic split manifest."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
AD2_ROOT = ROOT_DIR / "mvtec_ad_2"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    docs_dir = ROOT_DIR / "docs/phase3f2a"
    docs_dir.mkdir(parents=True, exist_ok=True)
    assert AD2_ROOT.is_dir(), f"Missing {AD2_ROOT}"

    categories = sorted(
        p.name for p in AD2_ROOT.iterdir()
        if p.is_dir() and (p / "train" / "good").is_dir() and (p / "validation" / "good").is_dir()
    )
    assert len(categories) == 8, f"Expected 8 AD2 categories, got {categories}"

    samples: List[Dict[str, Any]] = []
    inv_rows: List[Dict[str, Any]] = []
    all_hashes: Dict[str, List[str]] = defaultdict(list)

    for cat_idx, cat in enumerate(categories):
        cat_id = 100 + cat_idx  # Disjoint from AD1 0..14
        dims_counter = Counter()
        aspect_ratios = set()
        channels_set = set()
        train_recs = []
        val_recs = []

        for split_name, subdir, target_list in [
            ("train", AD2_ROOT / cat / "train" / "good", train_recs),
            ("validation", AD2_ROOT / cat / "validation" / "good", val_recs),
        ]:
            for p in sorted(subdir.rglob("*")):
                if not (p.is_file() and p.suffix.lower() in IMAGE_EXTS):
                    continue
                rel = p.relative_to(AD2_ROOT).as_posix()
                # Strict guard: never touch any test_* directory
                if "test" in rel.lower():
                    raise RuntimeError(f"Forbidden test path accessed in normal-only inventory: {rel}")

                with Image.open(p) as im:
                    w, h = im.size
                    mode = im.mode
                sha = _sha256_file(p)
                sid = f"mvtec_ad2:{cat}:{rel.split('/', 1)[1]}"
                dims_counter[(w, h)] += 1
                aspect_ratios.add(round(w / h, 4))
                channels_set.add(mode)
                all_hashes[sha].append(sid)

                rec = {
                    "sample_id": sid,
                    "source_image_id": sha,
                    "dataset_id": "mvtec_ad2",
                    "category": cat,
                    "category_id": cat_id,
                    "official_split": split_name,
                    "image_path": rel,
                    "status": "normal",
                    "width": w,
                    "height": h,
                    "mode": mode,
                    "image_sha256": sha,
                }
                target_list.append(rec)

        # Deterministic 90/10 split of train/good grouped by image_sha256
        unique_groups = sorted({r["image_sha256"] for r in train_recs})
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([42, cat_id])))
        perm = rng.permutation(len(unique_groups))
        n_dev = max(1, int(round(0.10 * len(unique_groups))))
        dev_groups = {unique_groups[i] for i in perm[:n_dev]}

        n_fit = n_dev_imgs = 0
        for r in train_recs:
            r["experimental_split"] = "ad2_dev_val" if r["image_sha256"] in dev_groups else "ad2_train_fit"
            if r["experimental_split"] == "ad2_train_fit":
                n_fit += 1
            else:
                n_dev_imgs += 1
            samples.append(r)

        for r in val_recs:
            r["experimental_split"] = "ad2_calib_nominal"
            samples.append(r)

        inv_rows.append({
            "category": cat,
            "category_id": cat_id,
            "official_train_good": len(train_recs),
            "ad2_train_fit": n_fit,
            "ad2_dev_val": n_dev_imgs,
            "ad2_calib_nominal": len(val_recs),
            "calib_min_fpr_granularity": round(1.0 / max(1, len(val_recs)), 4),
            "unique_dims": str(dict(dims_counter)),
            "aspect_ratios": str(sorted(aspect_ratios)),
            "modes": str(sorted(channels_set)),
        })
        print(f"[AD2-NORM] {cat:12s}: fit={n_fit:3d} dev={n_dev_imgs:2d} calib={len(val_recs):2d} dims={dict(dims_counter)}")

    # Check exact duplicates across train & validation
    cross_dups = []
    exact_dups = {k: v for k, v in all_hashes.items() if len(v) > 1}
    for sha, sids in exact_dups.items():
        splits = {s.split(":")[2].split("/")[0] for s in sids}
        if len(splits) > 1:
            cross_dups.append({"sha256": sha, "sample_ids": sids})

    manifest = {
        "protocol": "PHASE3F2A_AD2_NORMAL_ONLY",
        "dataset_id": "mvtec_ad2",
        "seed": 42,
        "categories": categories,
        "counts": {
            "ad2_train_fit": sum(1 for s in samples if s["experimental_split"] == "ad2_train_fit"),
            "ad2_dev_val": sum(1 for s in samples if s["experimental_split"] == "ad2_dev_val"),
            "ad2_calib_nominal": sum(1 for s in samples if s["experimental_split"] == "ad2_calib_nominal"),
            "total_normal_samples": len(samples),
        },
        "exact_duplicate_groups": len(exact_dups),
        "cross_train_val_duplicates": cross_dups,
        "samples": samples,
    }
    m_bytes = json.dumps(manifest, indent=2).encode("utf-8")
    manifest["manifest_hash"] = hashlib.sha256(m_bytes).hexdigest()
    (docs_dir / "ad2_normal_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    with (docs_dir / "ad2_normal_inventory.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(inv_rows[0].keys()))
        w.writeheader()
        w.writerows(inv_rows)

    print(f"AD2 Normal Manifest saved: {manifest['counts']}, hash={manifest['manifest_hash'][:12]}, cross_dups={len(cross_dups)}")


if __name__ == "__main__":
    main()

