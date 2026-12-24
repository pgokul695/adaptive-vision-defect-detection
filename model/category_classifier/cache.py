"""Deterministic, resumable embedding extraction and caching for Stage 1."""

import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from model.category_classifier.features import Stage1FeatureExtractor, get_preprocessing_hash
from model.data.samplers import ManifestDataset, collate_multi_category


class EmbeddingCache:
    """Manages deterministic .npz + .meta.json embedding caches with automatic invalidation."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _paths(self, backbone_key: str, feature_mode: str, split: str, manifest_hash: str) -> Tuple[Path, Path]:
        stem = f"{backbone_key}_{feature_mode}_{split}_{manifest_hash[:12]}"
        return self.cache_dir / f"{stem}.npz", self.cache_dir / f"{stem}.meta.json"

    def is_valid(
        self,
        backbone_key: str,
        feature_mode: str,
        split: str,
        manifest_hash: str,
        config_hash: str,
        preproc_hash: str,
        expected_sample_ids: List[str],
    ) -> bool:
        npz_path, meta_path = self._paths(backbone_key, feature_mode, split, manifest_hash)
        if not npz_path.is_file() or not meta_path.is_file():
            return False
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            return False
        if (
            meta.get("backbone_key") != backbone_key
            or meta.get("feature_mode") != feature_mode
            or meta.get("manifest_hash") != manifest_hash
            or meta.get("config_hash") != config_hash
            or meta.get("preprocessing_hash") != preproc_hash
            or meta.get("sample_ids") != expected_sample_ids
        ):
            return False
        return True

    def load(
        self,
        backbone_key: str,
        feature_mode: str,
        split: str,
        manifest_hash: str,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        npz_path, meta_path = self._paths(backbone_key, feature_mode, split, manifest_hash)
        data = np.load(npz_path, allow_pickle=False)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return data["embeddings"], meta

    def get_or_extract(
        self,
        extractor: Stage1FeatureExtractor,
        manifest: Dict[str, Any],
        dataset_root: Path,
        split: str,
        device: torch.device,
        batch_size: int = 16,
        image_size: int = 224,
        chunk_save_every: int = 10,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        manifest_hash = manifest["manifest_hash"]
        config_hash = extractor.get_config_hash()
        preproc_hash = get_preprocessing_hash(image_size=image_size)

        ds = ManifestDataset(
            manifest=manifest,
            dataset_root=dataset_root,
            split=split,
            task="stage1",
            profile="test",  # strictly deterministic preprocessing
            image_size=image_size,
        )
        sample_ids = [s["sample_id"] for s in ds.samples]

        if self.is_valid(
            extractor.backbone_key,
            extractor.feature_mode,
            split,
            manifest_hash,
            config_hash,
            preproc_hash,
            sample_ids,
        ):
            return self.load(extractor.backbone_key, extractor.feature_mode, split, manifest_hash)

        npz_path, meta_path = self._paths(extractor.backbone_key, extractor.feature_mode, split, manifest_hash)
        partial_path = npz_path.with_suffix(".partial.npz")

        start_idx = 0
        collected: List[np.ndarray] = []
        if partial_path.is_file():
            try:
                part = np.load(partial_path, allow_pickle=False)
                if str(part.get("config_hash", "")) == config_hash and str(part.get("manifest_hash", "")) == manifest_hash:
                    prev = part["embeddings"]
                    if prev.shape[0] < len(sample_ids):
                        collected.append(prev)
                        start_idx = int(prev.shape[0])
            except Exception:
                start_idx = 0
                collected = []

        extractor = extractor.to(device)
        extractor.eval()

        if torch.cuda.is_available() and device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        dl = DataLoader(
            torch.utils.data.Subset(ds, list(range(start_idx, len(ds)))),
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_multi_category,
            num_workers=0,
        )

        t0 = time.perf_counter()
        with torch.no_grad():
            for step, batch in enumerate(dl, start=1):
                imgs = batch["image"].to(device)
                emb = extractor(imgs).detach().cpu().numpy().astype(np.float32)
                collected.append(emb)
                if step % chunk_save_every == 0:
                    partial_arr = np.concatenate(collected, axis=0)
                    np.savez(
                        partial_path,
                        embeddings=partial_arr,
                        config_hash=np.array(config_hash),
                        manifest_hash=np.array(manifest_hash),
                    )

        elapsed_s = time.perf_counter() - t0
        peak_vram_mb = (
            torch.cuda.max_memory_allocated(device) / (1024**2)
            if (torch.cuda.is_available() and device.type == "cuda")
            else 0.0
        )

        embeddings = np.concatenate(collected, axis=0) if collected else np.zeros((0, extractor.embedding_dim), dtype=np.float32)
        assert embeddings.shape == (len(sample_ids), extractor.embedding_dim)

        np.savez(npz_path, embeddings=embeddings)
        if partial_path.is_file():
            partial_path.unlink()

        meta = {
            "backbone_key": extractor.backbone_key,
            "pretrained_id": extractor.spec["pretrained_id"],
            "feature_mode": extractor.feature_mode,
            "config_hash": config_hash,
            "preprocessing_hash": preproc_hash,
            "manifest_hash": manifest_hash,
            "split": split,
            "sample_ids": sample_ids,
            "categories": [s["category"] for s in ds.samples],
            "category_ids": [int(s["category_id"]) for s in ds.samples],
            "statuses": [s["status"] for s in ds.samples],
            "defect_types": [s["defect_type"] for s in ds.samples],
            "embedding_shape": list(embeddings.shape),
            "dtype": str(embeddings.dtype),
            "backbone_params": extractor.num_backbone_params,
            "extraction_seconds": round(elapsed_s, 3),
            "peak_vram_mb": round(peak_vram_mb, 2),
            "cache_bytes": int(npz_path.stat().st_size),
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return embeddings, meta

