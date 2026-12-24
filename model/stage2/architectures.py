"""Configurable 9-variant Stage 2 architecture registry and UniversalStage2Model."""

from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.backbones.cnn_backbone import CNNBackbone
from model.backbones.vit_backbone import ViTBackbone
from model.fusion.adaptive_fusion import AdaptiveGate, FPNMerge, ScaleProjection
from model.heads.localization_head import LocalizationHead
from model.stage2.conditioning import (
    CategoryEmbeddingModule,
    CategoryResidualAdapter,
    FiLMBlock,
)


ARCHITECTURE_REGISTRY: Dict[str, Dict[str, Any]] = {
    "A0_CNN_ONLY": {
        "uses_cnn": True,
        "uses_vit": False,
        "fusion_type": "cnn_only",
        "category_conditioned": False,
        "description": "ResNet-50 features + projections + FPN + localization head.",
    },
    "A1_SWIN_ONLY": {
        "uses_cnn": False,
        "uses_vit": True,
        "fusion_type": "vit_only",
        "category_conditioned": False,
        "description": "Swin-Tiny features + projections + FPN + localization head.",
    },
    "A2_STATIC_CONCAT": {
        "uses_cnn": True,
        "uses_vit": True,
        "fusion_type": "static_concat",
        "category_conditioned": False,
        "description": "Concatenate projected CNN+Swin per scale + 1x1 conv reduction + FPN.",
    },
    "A3_FIXED_FUSION": {
        "uses_cnn": True,
        "uses_vit": True,
        "fusion_type": "fixed_equal",
        "category_conditioned": False,
        "description": "Fixed 0.5*CNN + 0.5*Swin per scale + FPN.",
    },
    "A4_ADAPTIVE_FUSION": {
        "uses_cnn": True,
        "uses_vit": True,
        "fusion_type": "adaptive_gate",
        "category_conditioned": False,
        "description": "Existing learned per-scale AdaptiveGate + FPN (legacy-compatible).",
    },
    "A5_CATEGORY_GATE": {
        "uses_cnn": True,
        "uses_vit": True,
        "fusion_type": "category_gate",
        "category_conditioned": True,
        "description": "AdaptiveGate extended with trainable category embedding.",
    },
    "A6_FILM": {
        "uses_cnn": True,
        "uses_vit": True,
        "fusion_type": "film",
        "category_conditioned": True,
        "description": "AdaptiveGate + FPN + category-conditioned FiLM modulation on P1..P4.",
    },
    "A7_CATEGORY_ADAPTER": {
        "uses_cnn": True,
        "uses_vit": True,
        "fusion_type": "adapter",
        "category_conditioned": True,
        "description": "AdaptiveGate + FPN + category-conditioned bottleneck residual adapters on P1..P4.",
    },
    "A8_CATEGORY_HEAD": {
        "uses_cnn": True,
        "uses_vit": True,
        "fusion_type": "category_head",
        "category_conditioned": True,
        "description": "Shared AdaptiveGate + FPN + category-specific localization heads.",
    },
}


class CategoryConditionedGate(nn.Module):
    """Extends AdaptiveGate with category embedding; initialized near ordinary AdaptiveGate."""

    def __init__(self, fusion_dim: int = 256, hidden_dim: int = 128, emb_dim: int = 32) -> None:
        super().__init__()
        self.base_gate = AdaptiveGate(fusion_dim=fusion_dim, hidden_dim=hidden_dim)
        self.cat_proj = nn.Linear(emb_dim, hidden_dim)
        nn.init.zeros_(self.cat_proj.weight)
        nn.init.zeros_(self.cat_proj.bias)

    def forward(
        self, cnn_proj: torch.Tensor, vit_proj: torch.Tensor, cat_emb: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        gap_cnn = F.adaptive_avg_pool2d(cnn_proj, (1, 1)).flatten(1)
        gap_vit = F.adaptive_avg_pool2d(vit_proj, (1, 1)).flatten(1)
        cat = torch.cat([gap_cnn, gap_vit], dim=1)
        # First linear + category shift -> ReLU -> second linear -> Sigmoid
        h = self.base_gate.mlp[0](cat) + self.cat_proj(cat_emb)
        h = self.base_gate.mlp[1](h)
        h = self.base_gate.mlp[2](h)
        alpha = self.base_gate.mlp[3](h)
        alpha_exp = alpha.unsqueeze(-1).unsqueeze(-1)
        fused = alpha_exp * cnn_proj + (1.0 - alpha_exp) * vit_proj
        return fused, alpha


class UniversalStage2Model(nn.Module):
    """Unified Stage 2 model supporting all 9 architecture variants and training modes."""

    def __init__(
        self,
        arch_name: str = "A4_ADAPTIVE_FUSION",
        category_id_map: Optional[Dict[str, int]] = None,
        fusion_dim: int = 256,
        gate_hidden_dim: int = 128,
        emb_dim: int = 32,
        image_size: int = 224,
        topk_score_ratio: float = 0.01,
        pretrained_backbones: bool = True,
        adapter_bottleneck_dim: int = 32,
    ) -> None:
        super().__init__()
        if arch_name not in ARCHITECTURE_REGISTRY:
            raise ValueError(f"Unknown arch_name '{arch_name}'. Valid: {list(ARCHITECTURE_REGISTRY.keys())}")

        self.arch_name = arch_name
        self.spec = ARCHITECTURE_REGISTRY[arch_name]
        self.fusion_dim = fusion_dim
        self.image_size = image_size
        self.training_mode = "F"

        # 1. Backbones (only instantiate what the variant uses)
        self.cnn_backbone: Optional[CNNBackbone] = None
        self.vit_backbone: Optional[ViTBackbone] = None
        self.cnn_projections: Optional[nn.ModuleList] = None
        self.vit_projections: Optional[nn.ModuleList] = None

        if self.spec["uses_cnn"]:
            self.cnn_backbone = CNNBackbone("resnet50", pretrained=pretrained_backbones, out_indices=(1, 2, 3, 4))
            self.cnn_projections = nn.ModuleList([
                ScaleProjection(c, fusion_dim) for c in self.cnn_backbone.out_channels
            ])
        if self.spec["uses_vit"]:
            self.vit_backbone = ViTBackbone("swin_tiny_patch4_window7_224", pretrained=pretrained_backbones, out_indices=(0, 1, 2, 3))
            self.vit_projections = nn.ModuleList([
                ScaleProjection(c, fusion_dim) for c in self.vit_backbone.out_channels
            ])

        # 2. Category conditioning modules
        self.cat_embedding: Optional[CategoryEmbeddingModule] = None
        if self.spec["category_conditioned"]:
            if not category_id_map:
                raise ValueError(f"Architecture {arch_name} requires category_id_map.")
            self.cat_embedding = CategoryEmbeddingModule(category_id_map=category_id_map, embedding_dim=emb_dim)

        # 3. Fusion modules
        ftype = self.spec["fusion_type"]
        self.concat_reducers: Optional[nn.ModuleList] = None
        self.gates: Optional[nn.ModuleList] = None
        self.cat_gates: Optional[nn.ModuleList] = None
        self.film_blocks: Optional[nn.ModuleList] = None
        self.adapters: Optional[nn.ModuleList] = None

        if ftype == "static_concat":
            self.concat_reducers = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(2 * fusion_dim, fusion_dim, kernel_size=1, bias=False),
                    nn.BatchNorm2d(fusion_dim),
                    nn.ReLU(inplace=True),
                )
                for _ in range(4)
            ])
        elif ftype in ("adaptive_gate", "film", "adapter", "category_head"):
            self.gates = nn.ModuleList([AdaptiveGate(fusion_dim, gate_hidden_dim) for _ in range(4)])
        elif ftype == "category_gate":
            self.cat_gates = nn.ModuleList([CategoryConditionedGate(fusion_dim, gate_hidden_dim, emb_dim) for _ in range(4)])

        if ftype == "film":
            self.film_blocks = nn.ModuleList([FiLMBlock(fusion_dim, emb_dim) for _ in range(4)])
        elif ftype == "adapter":
            self.adapters = nn.ModuleList([CategoryResidualAdapter(fusion_dim, emb_dim, adapter_bottleneck_dim) for _ in range(4)])

        # 4. Top-down FPN merge
        self.fpn_merge = FPNMerge(fusion_dim=fusion_dim)

        # 5. Localization head(s)
        self.head: Optional[LocalizationHead] = None
        self.category_heads: Optional[nn.ModuleDict] = None
        if ftype == "category_head":
            assert self.cat_embedding is not None
            self.category_heads = nn.ModuleDict({
                str(reg_id): LocalizationHead(fusion_dim=fusion_dim, image_size=image_size, topk_score_ratio=topk_score_ratio)
                for reg_id in self.cat_embedding.registry_id_to_idx.keys()
            })
        else:
            self.head = LocalizationHead(fusion_dim=fusion_dim, image_size=image_size, topk_score_ratio=topk_score_ratio)

    def set_training_mode(self, mode: str) -> None:
        """Set training mode: 'F' (frozen backbones), 'P' (partial), or 'E' (end-to-end)."""
        if mode not in ("F", "P", "E"):
            raise ValueError(f"Unknown training mode: {mode}")
        self.training_mode = mode
        for b in (self.cnn_backbone, self.vit_backbone):
            if b is None:
                continue
            for p in b.parameters():
                p.requires_grad = (mode == "E")
            if mode == "P":
                if b is self.cnn_backbone:
                    for name, p in b.named_parameters():
                        if "layer4" in name:
                            p.requires_grad = True
                elif b is self.vit_backbone:
                    for name, p in b.named_parameters():
                        if "layers_3" in name or "norm3" in name:
                            p.requires_grad = True

    def train(self, mode: bool = True) -> "UniversalStage2Model":
        super().train(mode)
        if self.training_mode == "F":
            if self.cnn_backbone is not None:
                self.cnn_backbone.eval()
            if self.vit_backbone is not None:
                self.vit_backbone.eval()
        return self

    def get_param_groups(self, backbone_lr: float = 1e-5, head_lr: float = 1e-4, weight_decay: float = 1e-4) -> List[Dict[str, Any]]:
        bb_params, head_params = [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if "cnn_backbone" in name or "vit_backbone" in name:
                bb_params.append(p)
            else:
                head_params.append(p)
        groups = [{"params": head_params, "lr": head_lr, "weight_decay": weight_decay}]
        if bb_params:
            groups.append({"params": bb_params, "lr": backbone_lr, "weight_decay": weight_decay})
        return groups

    def extract_features(self, images: torch.Tensor) -> Dict[str, List[torch.Tensor]]:
        cnn_feats = self.cnn_backbone(images) if self.cnn_backbone is not None else []
        vit_feats = self.vit_backbone(images) if self.vit_backbone is not None else []
        return {"cnn_features": cnn_feats, "vit_features": vit_feats}

    def fuse_features(
        self, features: Dict[str, List[torch.Tensor]], category_ids: Optional[torch.Tensor] = None
    ) -> Dict[str, Any]:
        cnn_feats = features["cnn_features"]
        vit_feats = features["vit_features"]

        cat_emb: Optional[torch.Tensor] = None
        if self.cat_embedding is not None:
            if category_ids is None:
                raise ValueError(f"{self.arch_name} requires category_ids.")
            cat_emb = self.cat_embedding(category_ids)

        ftype = self.spec["fusion_type"]
        fused_maps: List[torch.Tensor] = []
        gate_weights: List[torch.Tensor] = []

        for i in range(4):
            if ftype == "cnn_only":
                fused_maps.append(self.cnn_projections[i](cnn_feats[i]))
            elif ftype == "vit_only":
                fused_maps.append(self.vit_projections[i](vit_feats[i]))
            else:
                c_p = self.cnn_projections[i](cnn_feats[i])
                v_p = self.vit_projections[i](vit_feats[i])
                if ftype == "static_concat":
                    fused_maps.append(self.concat_reducers[i](torch.cat([c_p, v_p], dim=1)))
                elif ftype == "fixed_equal":
                    fused_maps.append(0.5 * c_p + 0.5 * v_p)
                    gate_weights.append(torch.full((c_p.size(0), self.fusion_dim), 0.5, device=c_p.device))
                elif ftype == "category_gate":
                    f_i, a_i = self.cat_gates[i](c_p, v_p, cat_emb)
                    fused_maps.append(f_i)
                    gate_weights.append(a_i)
                else:
                    f_i, a_i = self.gates[i](c_p, v_p)
                    fused_maps.append(f_i)
                    gate_weights.append(a_i)

        pyramid = self.fpn_merge(fused_maps)
        conditioned_pyramid = pyramid
        if ftype == "film" and self.film_blocks is not None and cat_emb is not None:
            conditioned_pyramid = [self.film_blocks[i](pyramid[i], cat_emb) for i in range(4)]
        elif ftype == "adapter" and self.adapters is not None and cat_emb is not None:
            conditioned_pyramid = [self.adapters[i](pyramid[i], cat_emb) for i in range(4)]

        return {
            "pyramid": conditioned_pyramid,
            "raw_pyramid": pyramid,
            "gate_weights": gate_weights,
            "cat_emb": cat_emb,
        }

    def localize(
        self, fused_features: Dict[str, Any], category_ids: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        pyramid = fused_features["pyramid"]
        if self.spec["fusion_type"] == "category_head":
            assert self.category_heads is not None and self.cat_embedding is not None
            if category_ids is None:
                raise ValueError("A8_CATEGORY_HEAD requires category_ids.")
            _ = self.cat_embedding.map_ids(category_ids)  # validates all IDs
            B = pyramid[0].size(0)
            maps_out = []
            scores_out = []
            logits_out = []
            # Per-sample routing across mixed-category batches
            for b in range(B):
                cid_key = str(int(category_ids[b].item()))
                sample_pyr = [p[b : b + 1] for p in pyramid]
                h_mod = self.category_heads[cid_key]
                m_b, s_b = h_mod(sample_pyr)
                maps_out.append(m_b)
                scores_out.append(s_b)
                logits_out.append(getattr(h_mod, "_last_logits", None))
            self._last_logits = torch.cat(logits_out, dim=0) if all(l is not None for l in logits_out) else None
            return torch.cat(maps_out, dim=0), torch.cat(scores_out, dim=0)
        assert self.head is not None
        m_out, s_out = self.head(pyramid)
        self._last_logits = getattr(self.head, "_last_logits", None)
        return m_out, s_out

    def forward(self, images: torch.Tensor, category_ids: Optional[torch.Tensor] = None) -> Dict[str, Any]:
        feats = self.extract_features(images)
        fused = self.fuse_features(feats, category_ids=category_ids)
        anom_map, anom_score = self.localize(fused, category_ids=category_ids)
        return {
            "anomaly_map": anom_map,
            "anomaly_logits": getattr(self, "_last_logits", None),
            "anomaly_score": anom_score,
            "gate_weights": fused["gate_weights"],
            "cnn_features": feats["cnn_features"],
            "vit_features": feats["vit_features"],
            "pyramid": fused["pyramid"],
            "cat_emb": fused["cat_emb"],
        }


def build_stage2_variant(
    arch_name: str,
    category_id_map: Optional[Dict[str, int]] = None,
    **kwargs,
) -> UniversalStage2Model:
    return UniversalStage2Model(arch_name=arch_name, category_id_map=category_id_map, **kwargs)

