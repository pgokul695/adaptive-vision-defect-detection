"""Phase 8K Step A Acquisition & Isolation Module.

Downloads and hashes VisA_20220922.tar and pinned split_csv/1cls.csv,
verifies category counts and exact integer 90/5 targets, and extracts ONLY
allowlisted `train` normal images into runs/phase8k/train_normals/.

Zero test images or masks are extracted, decoded, or passed to fitting.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import tarfile
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

PINNED_COMMIT = "2a692ab575001cbde74d402d897a7286086c6199"
SPLIT_CSV_URL = (
    f"https://raw.githubusercontent.com/amazon-science/spot-diff/{PINNED_COMMIT}/split_csv/1cls.csv"
)
ARCHIVE_HTTPS_URL = "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar"
EXPECTED_CATEGORIES = [
    "pcb1", "pcb2", "pcb3", "pcb4",
    "capsules", "candle", "macaroni1", "macaroni2",
    "cashew", "chewinggum", "fryum", "pipe_fryum",
]
MIN_FREE_DISK_BYTES = 15 * (1024 ** 3)
CALIB_PER_CATEGORY = 59


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def check_free_disk(path: Path, min_bytes: int = MIN_FREE_DISK_BYTES) -> int:
    usage = shutil.disk_usage(path)
    if usage.free < min_bytes:
        raise RuntimeError(
            f"Insufficient free disk space at {path}: {usage.free} bytes < {min_bytes} bytes"
        )
    return usage.free


def download_file(url: str, dest: Path, expected_bytes: int | None = None) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and expected_bytes is not None and dest.stat().st_size == expected_bytes:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "phase8k-acquire/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
        shutil.copyfileobj(resp, out, length=1 << 20)
    if expected_bytes is not None and tmp.stat().st_size != expected_bytes:
        raise RuntimeError(
            f"Downloaded size mismatch for {url}: got {tmp.stat().st_size}, expected {expected_bytes}"
        )
    os.replace(tmp, dest)
    return dest


def parse_1cls_csv(csv_path: Path) -> dict[str, Any]:
    rows: list[dict[str, str]] = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({k.strip(): (v.strip() if v is not None else "") for k, v in row.items()})

    counts: dict[str, dict[str, int]] = defaultdict(lambda: {"train_normal": 0, "train_anomaly": 0, "test_normal": 0, "test_anomaly": 0})
    train_normals: list[dict[str, str]] = []
    train_paths: set[str] = set()
    test_paths: set[str] = set()

    for r in rows:
        cat = r["object"]
        split = r["split"]
        label = r["label"]
        img = r["image"]
        if split == "train":
            if label != "normal":
                counts[cat]["train_anomaly"] += 1
                raise ValueError(f"Unexpected non-normal row in train split: {r}")
            counts[cat]["train_normal"] += 1
            if img in train_paths:
                raise ValueError(f"Duplicate train image path in 1cls.csv: {img}")
            train_paths.add(img)
            train_normals.append({"category": cat, "image_relpath": img, "sample_id": f"visa:{cat}:{img}"})
        elif split == "test":
            if label == "normal":
                counts[cat]["test_normal"] += 1
            else:
                counts[cat]["test_anomaly"] += 1
            test_paths.add(img)
        else:
            raise ValueError(f"Unknown split {split!r} in 1cls.csv")

    overlap = train_paths & test_paths
    if overlap:
        raise ValueError(f"Train/test image path overlap detected: {sorted(overlap)[:5]}")

    targets: dict[str, dict[str, int]] = {}
    total_test_norm = 0
    total_test_anom = 0
    total_train_norm = 0
    for cat in sorted(counts):
        c = counts[cat]
        total_train_norm += c["train_normal"]
        total_test_norm += c["test_normal"]
        total_test_anom += c["test_anomaly"]
        targets[cat] = {
            "train_normal": c["train_normal"],
            "test_normal": c["test_normal"],
            "test_anomaly": c["test_anomaly"],
            "min_tp_90pct": math.ceil(0.90 * c["test_anomaly"]),
            "max_fp_5pct": math.floor(0.05 * c["test_normal"]),
        }

    return {
        "categories": sorted(counts),
        "per_category": targets,
        "totals": {
            "train_normal": total_train_norm,
            "test_normal": total_test_norm,
            "test_anomaly": total_test_anom,
            "pooled_min_tp_90pct": math.ceil(0.90 * total_test_anom),
            "pooled_max_fp_5pct": math.floor(0.05 * total_test_norm),
        },
        "train_normals": train_normals,
    }


def assign_calib_split(train_normals: list[dict[str, str]], calib_per_cat: int = CALIB_PER_CATEGORY) -> list[dict[str, str]]:
    by_cat: dict[str, list[dict[str, str]]] = defaultdict(list)
    for rec in train_normals:
        by_cat[rec["category"]].append(rec)

    manifest: list[dict[str, str]] = []
    for cat in sorted(by_cat):
        recs = sorted(by_cat[cat], key=lambda r: (sha256_str(r["sample_id"]), r["sample_id"]))
        if len(recs) <= calib_per_cat:
            raise ValueError(f"Category {cat} has only {len(recs)} train normals, need > {calib_per_cat}")
        for idx, rec in enumerate(recs):
            item = dict(rec)
            item["split_role"] = "calib_nominal" if idx < calib_per_cat else "rebuilt_fit"
            item["sample_id_sha256"] = sha256_str(rec["sample_id"])
            manifest.append(item)
    return manifest


def extract_allowlisted_train_normals(
    tar_path: Path,
    manifest_records: list[dict[str, str]],
    out_dir: Path,
) -> list[dict[str, str]]:
    """Extract ONLY allowlisted train normal files from tar_path.

    Handles optional leading archive folder prefix (e.g. 'VisA_20220922/' or './')
    and never extracts or decodes any test image, mask, or other member.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    allow_map = {rec["image_relpath"].lstrip("./"): dict(rec) for rec in manifest_records}
    extracted: dict[str, dict[str, str]] = {}

    with tarfile.open(tar_path, "r:*") as tf:
        for member in tf:
            if not member.isfile():
                continue
            name = member.name.lstrip("./")
            # Match exact relpath or suffix after a single top-level directory
            matched_key = None
            if name in allow_map:
                matched_key = name
            else:
                parts = name.split("/", 1)
                if len(parts) == 2 and parts[1] in allow_map:
                    matched_key = parts[1]
            if matched_key is None:
                continue

            rec = allow_map[matched_key]
            dest = out_dir / rec["category"] / Path(matched_key).name
            dest.parent.mkdir(parents=True, exist_ok=True)
            fobj = tf.extractfile(member)
            if fobj is None:
                raise RuntimeError(f"Failed to read tar member {member.name}")
            data = fobj.read()
            with open(dest, "wb") as out_f:
                out_f.write(data)
            rec["image_path"] = str(dest)
            rec["image_sha256"] = hashlib.sha256(data).hexdigest()
            rec["size_bytes"] = len(data)
            extracted[matched_key] = rec

    missing = sorted(set(allow_map) - set(extracted))
    if missing:
        raise RuntimeError(f"Missing {len(missing)} allowlisted train normals in {tar_path}: {missing[:5]}")

    return [extracted[r["image_relpath"].lstrip("./")] for r in manifest_records]


def run_acquire(root: Path, calib_per_cat: int = CALIB_PER_CATEGORY) -> dict[str, Any]:
    check_free_disk(root)
    raw_dir = root / "runs" / "phase8k" / "raw"
    docs_dir = root / "docs" / "phase8k"
    docs_dir.mkdir(parents=True, exist_ok=True)

    csv_path = raw_dir / "1cls.csv"
    download_file(SPLIT_CSV_URL, csv_path)
    csv_sha = sha256_file(csv_path)

    parsed = parse_1cls_csv(csv_path)
    if sorted(parsed["categories"]) != sorted(EXPECTED_CATEGORIES):
        raise RuntimeError(f"Category mismatch: {parsed['categories']}")

    tar_path = raw_dir / "VisA_20220922.tar"
    download_file(ARCHIVE_HTTPS_URL, tar_path, expected_bytes=1929840640)
    tar_sha = sha256_file(tar_path)

    manifest_raw = assign_calib_split(parsed["train_normals"], calib_per_cat=calib_per_cat)
    train_dir = root / "runs" / "phase8k" / "train_normals"
    manifest = extract_allowlisted_train_normals(tar_path, manifest_raw, train_dir)

    # Check exact image-content duplicates within extracted train normals
    by_img_hash: dict[str, list[str]] = defaultdict(list)
    for rec in manifest:
        by_img_hash[rec["image_sha256"]].append(rec["sample_id"])
    dup_groups = {h: sids for h, sids in by_img_hash.items() if len(sids) > 1}

    manifest_path = root / "runs" / "phase8k" / "train_normals_manifest.json"
    manifest_payload = {
        "dataset": "VisA_1cls",
        "license": "CC BY 4.0",
        "pinned_commit": PINNED_COMMIT,
        "split_csv_sha256": csv_sha,
        "calib_per_category": calib_per_cat,
        "total_train_normals": len(manifest),
        "records": manifest,
    }
    manifest_path.write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")
    manifest_sha = sha256_file(manifest_path)

    audit = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "license": "CC BY 4.0",
        "pinned_commit": PINNED_COMMIT,
        "split_csv_url": SPLIT_CSV_URL,
        "split_csv_sha256": csv_sha,
        "archive_url": ARCHIVE_HTTPS_URL,
        "archive_bytes": tar_path.stat().st_size,
        "archive_sha256": tar_sha,
        "train_normals_manifest_path": str(manifest_path),
        "train_normals_manifest_sha256": manifest_sha,
        "categories": parsed["categories"],
        "per_category": parsed["per_category"],
        "totals": parsed["totals"],
        "duplicate_train_image_sha256_groups": len(dup_groups),
        "duplicate_train_examples": dict(list(dup_groups.items())[:10]),
        "test_images_extracted": 0,
        "test_masks_extracted": 0,
        "test_images_decoded": 0,
    }
    audit_path = docs_dir / "visa_acquisition_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8K Step A VisA acquisition & train-normal isolation")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--calib-per-cat", type=int, default=CALIB_PER_CATEGORY)
    args = parser.parse_args()
    audit = run_acquire(args.root.resolve(), calib_per_cat=args.calib_per_cat)
    print(json.dumps({k: v for k, v in audit.items() if k != "duplicate_train_examples"}, indent=2))


if __name__ == "__main__":
    main()

