"""Experimental protocol definitions and programmatic rules (P0..P4)."""

from dataclasses import dataclass
from enum import Enum
from typing import FrozenSet, Tuple


class ProtocolID(str, Enum):
    P0_LEGACY = "P0_LEGACY"
    P1_ONE_CLASS = "P1_ONE_CLASS"
    P2_FEW_SHOT = "P2_FEW_SHOT"
    P3_SUBCLASSIFICATION = "P3_SUBCLASSIFICATION"
    P4_CROSS_CATEGORY = "P4_CROSS_CATEGORY"


@dataclass(frozen=True)
class ProtocolSpec:
    """Formal specification of allowed roles and leakage constraints per protocol."""

    protocol_id: ProtocolID
    version: str
    description: str
    allow_real_anomalies_in_train: bool
    allow_official_test_in_train_or_val: bool
    allow_official_test_in_calibration: bool
    allow_test_good_in_finetune: bool
    require_group_isolation: bool
    require_category_disjoint_eval: bool
    valid_splits: FrozenSet[str]


PROTOCOL_SPECS = {
    ProtocolID.P0_LEGACY: ProtocolSpec(
        protocol_id=ProtocolID.P0_LEGACY,
        version="1.0",
        description="Legacy bottle pilot (preserved for historical comparison only; known contamination).",
        allow_real_anomalies_in_train=True,
        allow_official_test_in_train_or_val=True,
        allow_official_test_in_calibration=True,
        allow_test_good_in_finetune=True,
        require_group_isolation=False,
        require_category_disjoint_eval=False,
        valid_splits=frozenset({"train_pool", "val_pool", "finetune", "subclassifier", "benchmark"}),
    ),
    ProtocolID.P1_ONE_CLASS: ProtocolSpec(
        protocol_id=ProtocolID.P1_ONE_CLASS,
        version="1.0",
        description="Strict one-class anomaly detection: official normal train/val only; full official test preserved.",
        allow_real_anomalies_in_train=False,
        allow_official_test_in_train_or_val=False,
        allow_official_test_in_calibration=False,
        allow_test_good_in_finetune=False,
        require_group_isolation=True,
        require_category_disjoint_eval=False,
        valid_splits=frozenset({"train_nominal", "val_nominal", "calib_nominal", "test_final"}),
    ),
    ProtocolID.P2_FEW_SHOT: ProtocolSpec(
        protocol_id=ProtocolID.P2_FEW_SHOT,
        version="1.0",
        description="Custom few-shot supervised anomaly detection with disjoint adapt/val/calib/test splits.",
        allow_real_anomalies_in_train=True,
        allow_official_test_in_train_or_val=True,  # partitioned from test anomalies, never overlapping test_final
        allow_official_test_in_calibration=True,   # partitioned calib_anomaly only, never test_final
        allow_test_good_in_finetune=False,
        require_group_isolation=True,
        require_category_disjoint_eval=False,
        valid_splits=frozenset({
            "train_nominal", "val_nominal", "calib_nominal",
            "adapt_anomaly", "val_anomaly", "calib_anomaly", "test_final",
        }),
    ),
    ProtocolID.P3_SUBCLASSIFICATION: ProtocolSpec(
        protocol_id=ProtocolID.P3_SUBCLASSIFICATION,
        version="1.0",
        description="Supervised defect-type subclassification with stratified group-aware CV / disjoint test.",
        allow_real_anomalies_in_train=True,
        allow_official_test_in_train_or_val=True,
        allow_official_test_in_calibration=True,
        allow_test_good_in_finetune=False,
        require_group_isolation=True,
        require_category_disjoint_eval=False,
        valid_splits=frozenset({"train_defect", "val_defect", "test_final"}),
    ),
    ProtocolID.P4_CROSS_CATEGORY: ProtocolSpec(
        protocol_id=ProtocolID.P4_CROSS_CATEGORY,
        version="1.0",
        description="Cross-category generalization & few-shot SKU adaptation with strict category isolation.",
        allow_real_anomalies_in_train=False,
        allow_official_test_in_train_or_val=False,
        allow_official_test_in_calibration=False,
        allow_test_good_in_finetune=False,
        require_group_isolation=True,
        require_category_disjoint_eval=True,
        valid_splits=frozenset({
            "seen_train", "seen_val", "dev_support", "dev_query",
            "eval_support", "eval_query", "open_set_dev_unknown", "open_set_eval_unknown",
        }),
    ),
}


def get_protocol_spec(protocol: str | ProtocolID) -> ProtocolSpec:
    pid = ProtocolID(protocol) if not isinstance(protocol, ProtocolID) else protocol
    return PROTOCOL_SPECS[pid]

