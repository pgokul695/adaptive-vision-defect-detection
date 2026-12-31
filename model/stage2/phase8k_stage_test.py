"""Phase 8K Step B1 Isolated Test-Image Staging Worker.

Extracts ONLY the 2,162 official VisA test images into label-neutral paths
with opaque IDs (visa_test_0000..visa_test_2161). Does NOT extract or decode
any masks. Keeps the private ID/label/mask key separate from prediction.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import tarfile
from pathlib import Path
from typing import Any

import numpy as np


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def stage_test_images(
    tar_path: Path,
    csv_path: Path,
    staged_dir: Path,
    private_dir: Path,
    seed: int = 9991,
) -> dict[str, Any]:
    rows: list[dict[str, str]] = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            r = {k.strip(): (v.strip() if v is not None else "") for k, v in row.items()}
            if r["split"] == "test":
                rows.append(r)

    rows = sorted(rows, key=lambda r: (r["object"], r["image"]))
    rng = np.random.Generator(np.random.PCG64(seed))
    perm = rng.permutation(len(rows))
    opaque_by_idx = {int(orig_i): f"visa_test_{new_i:04d}" for new_i, orig_i in enumerate(perm)}

    allow_map: dict[str, dict[str, Any]] = {}
    for idx, r in enumerate(rows):
        rel = r["image"].lstrip("./")
        allow_map[rel] = {
            "opaque_id": opaque_by_idx[idx],
            "category": r["object"],
            "original_sample_id": f"visa:{r['object']}:{r['image']}",
            "label": r["label"],
            "image_relpath": r["image"],
            "mask_relpath": r["mask"],
        }

    staged_dir.mkdir(parents=True, exist_ok=True)
    private_dir.mkdir(parents=True, exist_ok=True)

    public_records: list[dict[str, Any]] = []
    private_records: list[dict[str, Any]] = []

    with tarfile.open(tar_path, "r:*") as tf:
        for member in tf:
            if not member.isfile():
                continue
            name = member.name.lstrip("./")
            matched_key = None
            if name in allow_map:
                matched_key = name
            else:
                parts = name.split("/", 1)
                if len(parts) == 2 and parts[1] in allow_map:
                    matched_key = parts[1]
            if matched_key is None:
                continue

            meta = allow_map[matched_key]
            ext = Path(matched_key).suffix or ".JPG"
            cat_dir = staged_dir / meta["category"]
            cat_dir.mkdir(parents=True, exist_ok=True)
            dest = cat_dir / f"{meta['opaque_id']}{ext}"
            fobj = tf.extractfile(member)
            if fobj is None:
                raise RuntimeError(f"Failed to read tar member {member.name}")
            data = fobj.read()
            dest.write_bytes(data)

            public_records.append({
                "opaque_id": meta["opaque_id"],
                "category": meta["category"],
                "staged_image_path": str(dest),
                "image_sha256": _sha256_bytes(data),
            })
            private_records.append({
                **meta,
                "staged_image_path": str(dest),
                "image_sha256": _sha256_bytes(data),
            })

    if len(public_records) != len(allow_map):
        raise RuntimeError(f"Staged {len(public_records)} test images, expected {len(allow_map)}")

    public_records.sort(key=lambda r: (r["category"], r["opaque_id"]))
    private_records.sort(key=lambda r: (r["category"], r["opaque_id"]))

    pub_path = staged_dir / "staged_test_manifest.json"
    pub_path.write_text(
        json.dumps({"total_images": len(public_records), "records": public_records}, indent=2) + "\n",
        encoding="utf-8",
    )
    priv_path = private_dir / "private_test_key.json"
    priv_path.write_text(
        json.dumps({"total_images": len(private_records), "records": private_records}, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "staged_count": len(public_records),
        "masks_extracted": 0,
        "public_manifest_path": str(pub_path),
        "public_manifest_sha256": _sha256_bytes(pub_path.read_bytes()),
        "private_key_path": str(priv_path),
        "private_key_sha256": _sha256_bytes(priv_path.read_bytes()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8K Step B1 isolated test-image stager")
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    root = args.root.resolve()
    res = stage_test_images(
        tar_path=root / "runs" / "phase8k" / "raw" / "VisA_20220922.tar",
        csv_path=root / "runs" / "phase8k" / "raw" / "1cls.csv",
        staged_dir=root / "runs" / "phase8k" / "step_b_staged",
        private_dir=root / "runs" / "phase8k" / "step_b_private",
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

