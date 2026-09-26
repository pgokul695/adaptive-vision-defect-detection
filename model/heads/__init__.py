"""Prediction heads for anomaly localization and defect subclassification."""

from model.heads.localization_head import LocalizationHead
from model.heads.subclassifier_head import SubClassifierHead, SubClassifierModel

__all__ = ["LocalizationHead", "SubClassifierHead", "SubClassifierModel"]
