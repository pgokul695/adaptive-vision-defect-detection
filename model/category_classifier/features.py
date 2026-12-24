"""Frozen pretrained feature extractors for Stage 1 product category identification.

Strictly uses independently ImageNet-pretrained backbones (never legacy anomaly-finetuned
checkpoints) and deterministic ImageNet preprocessing.
"""

import hashlib
import json
from typing import Any, Dict, List, Optional, Tuple

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.backbones.cnn_backbone import CNNBackbone
from model.backbones.vit_backbone import ViTBackbone
from model.data.datasets import IMAGENET_MEAN, IMAGENET_STD


BACKBONE_SPECS: Dict[str, Dict[str, Any]] = {
    "resnet50": {
        "timm_name": "resnet50",
        "pretrained_id": "timm:resnet50.a1_in1k",
        "kind": "cnn",
    },
    "swin_tiny": {
        "timm_name": "swin_tiny_patch4_window7_224",
        "pretrained_id": "timm:swin_tiny_patch4_window7_224.ms_in1k",
        "kind": "vit",
    },
    "mobilenetv3_small": {
        "timm_name": "mobilenetv3_small_100",
        "pretrained_id": "timm:mobilenetv3_small_100.lamb_in1k",
        "kind": "lightweight",
    },
    "cnn_swin_combined": {
        "timm_name": "resnet50+swin_tiny_patch4_window7_224",
        "pretrained_id": "timm:resnet50.a1_in1k+swin_tiny_patch4_window7_224.ms_in1k",
        "kind": "combined",
    },
}


def get_preprocessing_hash(image_size: int = 224) -> str:
    payload = {
        "image_size": image_size,
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "interpolation": "bilinear",
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


class Stage1FeatureExtractor(nn.Module):
    """Frozen feature extractor supporting final-layer GAP and multi-scale pooled embeddings."""

    def __init__(
        self,
        backbone_key: str = "resnet50",
        feature_mode: str = "final_gap",  # "final_gap" or "multiscale_gap"
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        if backbone_key not in BACKBONE_SPECS:
            raise ValueError(f"Unknown backbone_key '{backbone_key}'. Expected one of {list(BACKBONE_SPECS.keys())}")
        if feature_mode not in ("final_gap", "multiscale_gap"):
            raise ValueError(f"Unknown feature_mode '{feature_mode}'. Expected 'final_gap' or 'multiscale_gap'.")

        self.backbone_key = backbone_key
        self.feature_mode = feature_mode
        self.spec = BACKBONE_SPECS[backbone_key]

        self.cnn: Optional[CNNBackbone] = None
        self.vit: Optional[ViTBackbone] = None
        self.light: Optional[nn.Module] = None

        if backbone_key == "resnet50":
            self.cnn = CNNBackbone(model_name="resnet50", pretrained=pretrained, out_indices=(1, 2, 3, 4))
            self.embedding_dim = sum(self.cnn.out_channels) if feature_mode == "multiscale_gap" else self.cnn.out_channels[-1]
        elif backbone_key == "swin_tiny":
            self.vit = ViTBackbone(model_name="swin_tiny_patch4_window7_224", pretrained=pretrained, out_indices=(0, 1, 2, 3))
            self.embedding_dim = sum(self.vit.out_channels) if feature_mode == "multiscale_gap" else self.vit.out_channels[-1]
        elif backbone_key == "mobilenetv3_small":
            if feature_mode == "multiscale_gap":
                self.light = timm.create_model("mobilenetv3_small_100", pretrained=pretrained, features_only=True, out_indices=(1, 2, 3, 4))
                self.embedding_dim = sum(self.light.feature_info.channels())
            else:
                self.light = timm.create_model("mobilenetv3_small_100", pretrained=pretrained, num_classes=0)
                with torch.no_grad():
                    self.embedding_dim = int(self.light(torch.zeros(1, 3, 224, 224)).shape[-1])
        elif backbone_key == "cnn_swin_combined":
            self.cnn = CNNBackbone(model_name="resnet50", pretrained=pretrained, out_indices=(1, 2, 3, 4))
            self.vit = ViTBackbone(model_name="swin_tiny_patch4_window7_224", pretrained=pretrained, out_indices=(0, 1, 2, 3))
            if feature_mode == "multiscale_gap":
                self.embedding_dim = sum(self.cnn.out_channels) + sum(self.vit.out_channels)
            else:
                self.embedding_dim = self.cnn.out_channels[-1] + self.vit.out_channels[-1]

        # Strictly freeze all parameters and set eval mode
        for p in self.parameters():
            p.requires_grad = False
        self.eval()

    def train(self, mode: bool = True) -> "Stage1FeatureExtractor":
        # Keep frozen backbones permanently in eval mode
        return super().train(False)

    @property
    def num_backbone_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def get_config_hash(self) -> str:
        payload = {
            "backbone_key": self.backbone_key,
            "feature_mode": self.feature_mode,
            "pretrained_id": self.spec["pretrained_id"],
            "embedding_dim": self.embedding_dim,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    @staticmethod
    def _pool_maps(maps: List[torch.Tensor], multiscale: bool) -> torch.Tensor:
        if multiscale:
            pooled = [F.adaptive_avg_pool2d(m, (1, 1)).flatten(1) for m in maps]
            return torch.cat(pooled, dim=1)
        return F.adaptive_avg_pool2d(maps[-1], (1, 1)).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            ms = self.feature_mode == "multiscale_gap"
            if self.backbone_key == "resnet50" and self.cnn is not None:
                return self._pool_maps(self.cnn(x), ms)
            elif self.backbone_key == "swin_tiny" and self.vit is not None:
                return self._pool_maps(self.vit(x), ms)
            elif self.backbone_key == "mobilenetv3_small" and self.light is not None:
                if ms:
                    return self._pool_maps(list(self.light(x)), True)
                return self.light(x)
            elif self.backbone_key == "cnn_swin_combined" and self.cnn is not None and self.vit is not None:
                c_emb = self._pool_maps(self.cnn(x), ms)
                v_emb = self._pool_maps(self.vit(x), ms)
                return torch.cat([c_emb, v_emb], dim=1)
            raise RuntimeError("Invalid Stage1FeatureExtractor state.")
