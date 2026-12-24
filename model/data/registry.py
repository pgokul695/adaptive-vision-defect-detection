"""Stable dataset, category, and defect-label registries."""

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple


MVTEC_AD1_CATEGORIES: Tuple[str, ...] = (
    "bottle",
    "cable",
    "capsule",
    "carpet",
    "grid",
    "hazelnut",
    "leather",
    "metal_nut",
    "pill",
    "screw",
    "tile",
    "toothbrush",
    "transistor",
    "wood",
    "zipper",
)

MVTEC_AD2_CATEGORIES: Tuple[str, ...] = (
    "can",
    "fabric",
    "fruit_jelly",
    "rice",
    "sheet_metal",
    "vial",
    "wallplugs",
    "walnuts",
)


@dataclass(frozen=True)
class DatasetLicenseInfo:
    """Licensing and commercial-use metadata for a dataset."""

    dataset_id: str
    license_name: str
    commercial_allowed: bool
    share_alike: bool
    source_url: str
    notes: str


DATASET_LICENSES: Dict[str, DatasetLicenseInfo] = {
    "mvtec_ad1": DatasetLicenseInfo(
        dataset_id="mvtec_ad1",
        license_name="CC BY-NC-SA 4.0",
        commercial_allowed=False,
        share_alike=True,
        source_url="https://www.mvtec.com/company/research/datasets/mvtec-ad",
        notes="Non-commercial research use only without separate MVTec commercial license.",
    ),
    "mvtec_ad2": DatasetLicenseInfo(
        dataset_id="mvtec_ad2",
        license_name="CC BY-NC-SA 4.0 (MVTec AD 2 Terms)",
        commercial_allowed=False,
        share_alike=True,
        source_url="https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2",
        notes="Non-commercial research use only; private test labels withheld.",
    ),
    "custom": DatasetLicenseInfo(
        dataset_id="custom",
        license_name="User-Defined",
        commercial_allowed=True,
        share_alike=False,
        source_url="",
        notes="Custom industrial dataset provided by operator.",
    ),
    "sku": DatasetLicenseInfo(
        dataset_id="sku",
        license_name="User-Defined SKU",
        commercial_allowed=True,
        share_alike=False,
        source_url="",
        notes="User-created few-shot SKU onboarding dataset.",
    ),
}


def _stable_hash_int(key: str, mod: int = 2**31 - 1) -> int:
    """Compute a deterministic positive integer ID from a namespaced string."""
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return (int.from_bytes(digest[:4], "big") % (mod - 1000)) + 1000


class CategoryRegistry:
    """Deterministic, machine-independent category registry.

    Fixed IDs 0..14 are assigned to MVTec AD1 categories and 100..107 to MVTec AD2
    categories so IDs never shift when directories are added or reordered.
    Custom/SKU categories receive deterministic SHA-256 derived IDs >= 1000.
    """

    def __init__(self) -> None:
        self._name_to_id: Dict[str, int] = {}
        self._id_to_name: Dict[int, str] = {}

        for idx, cat in enumerate(MVTEC_AD1_CATEGORIES):
            ns = f"mvtec_ad1:{cat}"
            self._name_to_id[ns] = idx
            self._id_to_name[idx] = ns

        for idx, cat in enumerate(MVTEC_AD2_CATEGORIES, start=100):
            ns = f"mvtec_ad2:{cat}"
            self._name_to_id[ns] = idx
            self._id_to_name[idx] = ns

    def get_id(self, dataset_id: str, category: str) -> int:
        ns = f"{dataset_id}:{category}"
        if ns not in self._name_to_id:
            cid = _stable_hash_int(ns)
            while cid in self._id_to_name and self._id_to_name[cid] != ns:
                cid += 1
            self._name_to_id[ns] = cid
            self._id_to_name[cid] = ns
        return self._name_to_id[ns]

    def get_name(self, category_id: int) -> Optional[str]:
        return self._id_to_name.get(category_id)

    def to_dict(self) -> Dict[str, object]:
        return {
            "version": "1.0",
            "categories": {
                ns: {
                    "category_id": cid,
                    "dataset_id": ns.split(":", 1)[0],
                    "category": ns.split(":", 1)[1],
                }
                for ns, cid in sorted(self._name_to_id.items(), key=lambda x: x[1])
            },
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


class DefectRegistry:
    """Namespaced defect-label registry per (dataset_id, category).

    Label 0 is always 'good' (normal), -1 is always 'unknown', and known
    defect types are assigned deterministic 1-indexed IDs in sorted order.
    """

    def __init__(self) -> None:
        self._registry: Dict[str, Dict[str, int]] = {}

    def register_category_defects(
        self, dataset_id: str, category: str, defect_types: List[str]
    ) -> Dict[str, int]:
        ns = f"{dataset_id}:{category}"
        mapping: Dict[str, int] = {"good": 0, "unknown": -1}
        known = sorted(d for d in set(defect_types) if d not in ("good", "unknown"))
        for idx, d in enumerate(known, start=1):
            mapping[d] = idx
        self._registry[ns] = mapping
        return mapping

    def get_label_id(self, dataset_id: str, category: str, defect_type: str) -> int:
        ns = f"{dataset_id}:{category}"
        if defect_type == "good":
            return 0
        if defect_type == "unknown":
            return -1
        cat_map = self._registry.setdefault(ns, {"good": 0, "unknown": -1})
        if defect_type not in cat_map:
            next_id = max([v for v in cat_map.values() if v >= 0] + [0]) + 1
            cat_map[defect_type] = next_id
        return cat_map[defect_type]

    def to_dict(self) -> Dict[str, object]:
        return {
            "version": "1.0",
            "defects": {
                ns: {
                    "namespaced_labels": {f"{ns}:{d}": lid for d, lid in sorted(m.items(), key=lambda x: x[1])},
                    "raw_labels": m,
                }
                for ns, m in sorted(self._registry.items())
            },
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


def get_license_info(dataset_id: str) -> DatasetLicenseInfo:
    return DATASET_LICENSES.get(dataset_id, DATASET_LICENSES["custom"])

