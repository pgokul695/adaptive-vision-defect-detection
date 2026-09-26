"""Backbone feature extractors."""

from model.backbones.cnn_backbone import CNNBackbone
from model.backbones.vit_backbone import ViTBackbone

__all__ = ["CNNBackbone", "ViTBackbone"]
