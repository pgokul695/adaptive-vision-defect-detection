"""Dataset inventory validation, mask verification, and duplicate detection."""

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from model.data.schema import DatasetSampleMetadata, ValidationReport


def compute_dhash(image_path: Path, hash_size: int = 8) -> int:
    """Compute a 64-bit difference hash (dHash) for near-duplicate detection."""
    with Image.open(image_path) as img:
        gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
        arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(bool(b))
    return bits


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def load_binary_mask(mask_path: Path, expected_size: Optional[Tuple[int, int]] = None) -> np.ndarray:
    """Load mask as binary uint8 array {0, 1} and optionally verify (width, height)."""
    with Image.open(mask_path) as m:
        if expected_size is not None and m.size != expected_size:
            raise ValueError(f"Mask size {m.size} != image size {expected_size} for {mask_path}")
        arr = np.asarray(m.convert("L"))
    return (arr > 127).astype(np.uint8)


def validate_dataset_inventory(
    records: List[DatasetSampleMetadata],
    root_dir: Path,
    corrupt_reports: Optional[List[Dict[str, str]]] = None,
    require_masks_for_anomalies: bool = True,
    check_near_duplicates: bool = True,
    near_dup_max_hamming: int = 4,
) -> ValidationReport:
    """Run full integrity validation across scanned DatasetSampleMetadata records."""
    root_dir = Path(root_dir).expanduser().resolve()
    dataset_id = records[0].dataset_id if records else "unknown"

    missing_masks: List[str] = []
    mask_dim_mismatches: List[Dict[str, Any]] = []
    hash_groups: Dict[str, List[str]] = defaultdict(list)
    cat_stats: Dict[str, Dict[str, Any]] = {}
    dhashes_by_cat: Dict[str, List[Tuple[str, int]]] = defaultdict(list)

    for rec in records:
        cs = cat_stats.setdefault(
            rec.category,
            {
                "total": 0,
                "normal": 0,
                "anomalous": 0,
                "unknown": 0,
                "official_splits": defaultdict(int),
                "defect_types": defaultdict(int),
                "masks_available": 0,
                "resolutions": defaultdict(int),
                "channels": defaultdict(int),
            },
        )
        cs["total"] += 1
        cs[rec.status] = cs.get(rec.status, 0) + 1
        cs["official_splits"][rec.official_split] += 1
        cs["defect_types"][rec.defect_type] += 1
        cs["resolutions"][f"{rec.width}x{rec.height}"] += 1
        cs["channels"][str(rec.channels)] += 1
        if rec.has_mask:
            cs["masks_available"] += 1

        if rec.image_sha256:
            hash_groups[rec.image_sha256].append(rec.sample_id)

        # Mask checks for known anomalous samples (never require masks for unknown/private)
        if rec.status == "anomalous":
            if not rec.has_mask or not rec.mask_path:
                if require_masks_for_anomalies:
                    missing_masks.append(rec.sample_id)
            else:
                m_abs = root_dir / rec.mask_path
                try:
                    _ = load_binary_mask(m_abs, expected_size=(rec.width, rec.height))
                except Exception as exc:
                    mask_dim_mismatches.append({"sample_id": rec.sample_id, "error": str(exc)})

        if check_near_duplicates:
            try:
                dh = compute_dhash(root_dir / rec.image_path)
                dhashes_by_cat[rec.category].append((rec.sample_id, dh))
            except Exception:
                pass

    # Exact duplicates
    exact_duplicates = [
        {"sha256": h, "sample_ids": sids}
        for h, sids in hash_groups.items()
        if len(sids) > 1
    ]

    # Near duplicates within each category (excluding exact duplicates)
    near_duplicates: List[Dict[str, Any]] = []
    if check_near_duplicates:
        sha_map = {r.sample_id: r.image_sha256 for r in records}
        for cat, items in dhashes_by_cat.items():
            n = len(items)
            for i in range(n):
                sid_a, dh_a = items[i]
                for j in range(i + 1, n):
                    sid_b, dh_b = items[j]
                    if sha_map.get(sid_a) == sha_map.get(sid_b) and sha_map.get(sid_a):
                        continue
                    dist = hamming_distance(dh_a, dh_b)
                    if dist <= near_dup_max_hamming:
                        near_duplicates.append({
                            "category": cat,
                            "sample_a": sid_a,
                            "sample_b": sid_b,
                            "hamming_distance": dist,
                        })

    # Convert nested defaultdicts to plain dicts
    clean_stats: Dict[str, Dict[str, Any]] = {}
    for cat, st in sorted(cat_stats.items()):
        clean_stats[cat] = {
            "total": st["total"],
            "normal": st["normal"],
            "anomalous": st["anomalous"],
            "unknown": st["unknown"],
            "official_splits": dict(st["official_splits"]),
            "defect_types": dict(st["defect_types"]),
            "masks_available": st["masks_available"],
            "resolutions": dict(st["resolutions"]),
            "channels": dict(st["channels"]),
        }

    corrupt_list = corrupt_reports or []
    passed = (len(corrupt_list) == 0) and (len(missing_masks) == 0) and (len(mask_dim_mismatches) == 0)

    return ValidationReport(
        dataset_id=dataset_id,
        total_images=len(records),
        corrupt_images=corrupt_list,
        missing_masks=missing_masks,
        mask_dimension_mismatches=mask_dim_mismatches,
        exact_duplicates=exact_duplicates,
        near_duplicates=near_duplicates,
        category_stats=clean_stats,
        passed=passed,
    )

