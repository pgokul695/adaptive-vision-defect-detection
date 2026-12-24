"""Common metadata schemas for unified multi-dataset anomaly detection."""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class DatasetSampleMetadata:
    """Normalized metadata record for a single image sample across any dataset."""

    sample_id: str
    source_image_id: str
    dataset_id: str
    dataset_version: str
    category: str
    category_id: int
    official_split: str
    experimental_split: str
    image_path: str  # Relative to dataset root
    mask_path: Optional[str]  # Relative to dataset root, or None
    status: str  # "normal" | "anomalous" | "unknown"
    defect_type: str  # "good", specific defect name, or "unknown"
    defect_label_id: int  # 0 for normal, >=1 for known defect, -1 for unknown
    width: int
    height: int
    channels: int
    group_id: str
    image_sha256: str
    mask_sha256: Optional[str]
    provenance: str
    has_mask: bool
    license: str
    condition: Optional[str] = None  # e.g. AD2 lighting/acquisition condition

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DatasetSampleMetadata":
        return cls(**data)


@dataclass
class ValidationReport:
    """Validation and quality audit summary for a dataset inventory."""

    dataset_id: str
    total_images: int
    corrupt_images: List[Dict[str, str]] = field(default_factory=list)
    missing_masks: List[str] = field(default_factory=list)
    mask_dimension_mismatches: List[Dict[str, Any]] = field(default_factory=list)
    exact_duplicates: List[Dict[str, Any]] = field(default_factory=list)
    near_duplicates: List[Dict[str, Any]] = field(default_factory=list)
    category_stats: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    passed: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class LeakageAuditReport:
    """Result of programmatic data-leakage verification on a manifest."""

    protocol: str
    manifest_hash: str
    passed: bool
    checks: Dict[str, bool] = field(default_factory=dict)
    violations: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

