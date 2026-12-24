"""Category embedding and conditioning modules (FiLM & bottleneck adapters)."""

from typing import Any, Dict, List, Optional, Sequence
import torch
import torch.nn as nn


class UnknownCategoryError(ValueError):
    """Raised when an unknown or unregistered category_id is passed to CategoryEmbeddingModule."""


class CategoryEmbeddingModule(nn.Module):
    """Trainable category embedding with stable non-contiguous registry ID mapping.

    Maps arbitrary integer registry category IDs (e.g., [0, 5, 102]) to contiguous
    embedding table indices [0..N-1]. Explicitly rejects unknown category IDs by default.
    """

    def __init__(
        self,
        category_id_map: Dict[str, int],
        embedding_dim: int = 32,
        unknown_policy: str = "reject",  # "reject" or "null_embedding"
    ) -> None:
        super().__init__()
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive.")
        if unknown_policy not in ("reject", "null_embedding"):
            raise ValueError(f"Unknown unknown_policy: {unknown_policy}")

        self.embedding_dim = int(embedding_dim)
        self.unknown_policy = unknown_policy

        # Deterministic ordering by registry ID
        sorted_items = sorted(category_id_map.items(), key=lambda kv: int(kv[1]))
        self.category_id_map: Dict[str, int] = {str(k): int(v) for k, v in sorted_items}
        self.registry_id_to_idx: Dict[int, int] = {
            int(reg_id): idx for idx, (_, reg_id) in enumerate(sorted_items)
        }
        self.idx_to_registry_id: Dict[int, int] = {v: k for k, v in self.registry_id_to_idx.items()}

        num_cats = max(1, len(sorted_items))
        self.embedding = nn.Embedding(num_cats, self.embedding_dim)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
        self.register_buffer("null_vec", torch.zeros(self.embedding_dim))

    def map_ids(self, category_ids: torch.Tensor) -> torch.Tensor:
        """Map registry category IDs [B] to contiguous indices [B], or raise UnknownCategoryError."""
        device = category_ids.device
        mapped = []
        for cid in category_ids.detach().cpu().tolist():
            cid_int = int(cid)
            if cid_int not in self.registry_id_to_idx:
                if self.unknown_policy == "reject":
                    raise UnknownCategoryError(
                        f"Category ID {cid_int} is not registered in CategoryEmbeddingModule "
                        f"(known: {sorted(self.registry_id_to_idx.keys())})."
                    )
                mapped.append(-1)
            else:
                mapped.append(self.registry_id_to_idx[cid_int])
        return torch.tensor(mapped, dtype=torch.long, device=device)

    def forward(self, category_ids: torch.Tensor) -> torch.Tensor:
        """Return category embeddings [B, embedding_dim] for mixed-category batch."""
        indices = self.map_ids(category_ids)
        if self.unknown_policy == "null_embedding" and (indices < 0).any():
            safe_idx = torch.clamp(indices, min=0)
            emb = self.embedding(safe_idx)
            mask = (indices >= 0).unsqueeze(-1)
            return torch.where(mask, emb, self.null_vec.unsqueeze(0).expand_as(emb))
        return self.embedding(indices)

    def register_new_category(self, name: str, registry_id: int) -> int:
        """Expand embedding table for future SKU onboarding while preserving existing weights."""
        if registry_id in self.registry_id_to_idx:
            return self.registry_id_to_idx[registry_id]
        new_idx = len(self.registry_id_to_idx)
        old_weight = self.embedding.weight.data
        new_emb = nn.Embedding(new_idx + 1, self.embedding_dim, device=old_weight.device, dtype=old_weight.dtype)
        new_emb.weight.data[:new_idx] = old_weight
        nn.init.normal_(new_emb.weight.data[new_idx:], mean=0.0, std=0.02)
        self.embedding = new_emb
        self.category_id_map[name] = int(registry_id)
        self.registry_id_to_idx[int(registry_id)] = new_idx
        self.idx_to_registry_id[new_idx] = int(registry_id)
        return new_idx

    def get_mapping_state(self) -> Dict[str, Any]:
        return {
            "embedding_dim": self.embedding_dim,
            "unknown_policy": self.unknown_policy,
            "category_id_map": self.category_id_map,
        }


class FiLMBlock(nn.Module):
    """Feature-wise Linear Modulation (gamma * x + beta) with near-identity initialization."""

    def __init__(self, channels: int, emb_dim: int) -> None:
        super().__init__()
        self.gamma_proj = nn.Linear(emb_dim, channels)
        self.beta_proj = nn.Linear(emb_dim, channels)
        nn.init.zeros_(self.gamma_proj.weight)
        nn.init.zeros_(self.gamma_proj.bias)
        nn.init.zeros_(self.beta_proj.weight)
        nn.init.zeros_(self.beta_proj.bias)

    def forward(self, x: torch.Tensor, cat_emb: torch.Tensor) -> torch.Tensor:
        # gamma starts at 1.0, beta starts at 0.0 -> identity at init
        gamma = 1.0 + self.gamma_proj(cat_emb).unsqueeze(-1).unsqueeze(-1)
        beta = self.beta_proj(cat_emb).unsqueeze(-1).unsqueeze(-1)
        return gamma * x + beta


class CategoryResidualAdapter(nn.Module):
    """Parameter-efficient bottleneck residual adapter conditioned on category embedding."""

    def __init__(self, channels: int, emb_dim: int, bottleneck_dim: int = 32) -> None:
        super().__init__()
        self.down = nn.Conv2d(channels, bottleneck_dim, kernel_size=1, bias=False)
        self.act = nn.ReLU(inplace=True)
        self.cond_scale = nn.Linear(emb_dim, bottleneck_dim)
        self.up = nn.Conv2d(bottleneck_dim, channels, kernel_size=1, bias=False)
        # Zero-init up projection so residual starts at 0 (identity)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.cond_scale.weight)
        nn.init.zeros_(self.cond_scale.bias)

    def forward(self, x: torch.Tensor, cat_emb: torch.Tensor) -> torch.Tensor:
        h = self.act(self.down(x))
        mod = 1.0 + self.cond_scale(cat_emb).unsqueeze(-1).unsqueeze(-1)
        h = h * mod
        return x + self.up(h)

