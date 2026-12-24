"""Stage 1 Product Category Classifier with Open-Set Unknown Rejection."""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import joblib
import numpy as np
from PIL import Image
import torch

from model.category_classifier.features import Stage1FeatureExtractor, get_preprocessing_hash
from model.data.transforms import PairedTransform, TransformProfile


@dataclass
class CategoryPrediction:
    """Structured output from Stage 1 CategoryClassifier."""

    category_id: Optional[int]
    category_name: Optional[str]
    best_candidate_category: str
    classification_score: float
    calibrated_confidence: Optional[float]
    novelty_score: float
    score_direction: str
    rejection_threshold: Optional[float]
    is_known: bool
    status: str  # "known" or "unknown"
    alternatives: List[Dict[str, Any]]
    router_version: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class CategoryClassifier:
    """Functional Stage 1 product category classifier supporting closed-set & open-set routing."""

    def __init__(
        self,
        artifact: Dict[str, Any],
        extractor: Optional[Stage1FeatureExtractor] = None,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        self._validate_artifact(artifact)
        self.artifact = artifact
        self.device = torch.device(device) if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.backbone_key: str = artifact["backbone_key"]
        self.feature_mode: str = artifact.get("feature_mode", "final_gap")
        self.l2_norm: bool = bool(artifact.get("l2_norm", True))
        self.classifier = artifact["classifier"]
        self.scaler = artifact.get("scaler")
        self.temperature_scaler = artifact.get("temperature_scaler")
        self.openset_scorer = artifact.get("openset_scorer")
        self.novelty_method: Optional[str] = artifact.get("novelty_method")
        self.score_direction: str = artifact.get("score_direction", "higher_is_known")
        self.rejection_threshold: Optional[float] = artifact.get("rejection_threshold")
        self.class_names: List[str] = list(artifact["class_names"])
        self.category_id_map: Dict[str, int] = dict(artifact["category_id_map"])
        self.router_version: str = f"{artifact.get('protocol', 'R')}-v{artifact.get('artifact_version', '1.0')}"

        self._preproc = PairedTransform(profile=TransformProfile.INFERENCE, image_size=224, normalize=True)

        if extractor is not None:
            self.extractor = extractor.to(self.device)
            self.extractor.eval()
        else:
            self.extractor = None

    @staticmethod
    def _validate_artifact(artifact: Dict[str, Any]) -> None:
        required = ("backbone_key", "classifier", "class_names", "category_id_map")
        for k in required:
            if k not in artifact:
                raise ValueError(f"Invalid CategoryClassifier artifact: missing key '{k}'.")
        if len(artifact["class_names"]) == 0:
            raise ValueError("Invalid artifact: empty class_names.")
        for cname in artifact["class_names"]:
            if cname not in artifact["category_id_map"]:
                raise ValueError(f"Category '{cname}' missing from category_id_map.")

    @classmethod
    def load(
        cls,
        artifact_path: Union[str, Path],
        device: Optional[Union[str, torch.device]] = None,
        load_backbone: bool = True,
        pretrained_backbone: bool = True,
    ) -> "CategoryClassifier":
        path = Path(artifact_path)
        if not path.is_file():
            raise FileNotFoundError(f"CategoryClassifier artifact not found: {path}")
        artifact = joblib.load(path)
        cls._validate_artifact(artifact)
        expected_preproc = get_preprocessing_hash(224)
        if artifact.get("preprocessing_hash") and artifact["preprocessing_hash"] != expected_preproc:
            raise ValueError("Preprocessing hash mismatch between artifact and runtime.")

        extractor = None
        if load_backbone:
            extractor = Stage1FeatureExtractor(
                backbone_key=artifact["backbone_key"],
                feature_mode=artifact.get("feature_mode", "final_gap"),
                pretrained=pretrained_backbone,
            )
        return cls(artifact=artifact, extractor=extractor, device=device)

    def get_metadata(self) -> Dict[str, Any]:
        return {
            "router_version": self.router_version,
            "protocol": self.artifact.get("protocol"),
            "backbone_key": self.backbone_key,
            "pretrained_id": self.artifact.get("pretrained_id"),
            "feature_mode": self.feature_mode,
            "head_type": self.artifact.get("head_type"),
            "novelty_method": self.novelty_method,
            "rejection_threshold": self.rejection_threshold,
            "num_categories": len(self.class_names),
            "category_id_map": self.category_id_map,
            "training_manifest_hash": self.artifact.get("training_manifest_hash"),
        }

    def _preprocess_single(self, image: Union[Image.Image, torch.Tensor]) -> torch.Tensor:
        if isinstance(image, Image.Image):
            t, _, _ = self._preproc(image, None)
            return t
        if isinstance(image, torch.Tensor):
            if image.ndim == 3:
                return image
            raise ValueError(f"Expected 3D tensor [C, H, W], got {tuple(image.shape)}")
        raise TypeError(f"Unsupported image type: {type(image)}")

    def extract_features(self, images: Sequence[Union[Image.Image, torch.Tensor]]) -> np.ndarray:
        if self.extractor is None:
            raise RuntimeError("Backbone extractor not loaded. Initialize with load_backbone=True or pass precomputed features.")
        tensors = torch.stack([self._preprocess_single(im) for im in images]).to(self.device)
        with torch.no_grad():
            emb = self.extractor(tensors).detach().cpu().numpy().astype(np.float32)
        return emb

    def predict_from_features(self, features: np.ndarray) -> List[CategoryPrediction]:
        if features.ndim == 1:
            features = features[None, :]

        if self.l2_norm:
            Xp = features / (np.linalg.norm(features, axis=1, keepdims=True) + 1e-12)
        elif self.scaler is not None:
            Xp = self.scaler.transform(features)
        else:
            Xp = features

        preds_idx = self.classifier.predict(Xp)
        logits = self.classifier.decision_function(Xp) if hasattr(self.classifier, "decision_function") else None

        if self.temperature_scaler is not None and logits is not None:
            probs = self.temperature_scaler.predict_proba(logits)
        elif hasattr(self.classifier, "predict_proba"):
            probs = self.classifier.predict_proba(Xp)
        else:
            probs = None

        if self.openset_scorer is not None and self.novelty_method is not None:
            temp = self.temperature_scaler.temperature if self.temperature_scaler is not None else 1.0
            nov_scores, s_dir = self.openset_scorer.score(
                self.novelty_method, Xp, probs=probs, logits=logits, temperature=temp
            )
        else:
            # Closed-set fallback novelty score = max probability
            if probs is not None:
                nov_scores = np.max(probs, axis=1)
                s_dir = "higher_is_known"
            else:
                nov_scores = np.max(logits, axis=1) if logits is not None else np.zeros(len(Xp))
                s_dir = "higher_is_known"

        results: List[CategoryPrediction] = []
        for i in range(len(Xp)):
            c_idx = int(preds_idx[i])
            best_name = self.class_names[c_idx]
            cal_conf = float(probs[i, c_idx]) if probs is not None else None
            cls_score = cal_conf if cal_conf is not None else float(logits[i, c_idx] if logits is not None else 1.0)
            nov = float(nov_scores[i])

            is_known = True
            if self.rejection_threshold is not None:
                if s_dir == "higher_is_known":
                    is_known = nov >= self.rejection_threshold
                else:
                    is_known = nov <= self.rejection_threshold

            alts: List[Dict[str, Any]] = []
            if probs is not None:
                top_order = np.argsort(probs[i])[::-1][:3]
                for idx_alt in top_order:
                    cname = self.class_names[int(idx_alt)]
                    alts.append({
                        "category_name": cname,
                        "category_id": self.category_id_map[cname],
                        "score": round(float(probs[i, idx_alt]), 4),
                    })

            results.append(
                CategoryPrediction(
                    category_id=self.category_id_map[best_name] if is_known else None,
                    category_name=best_name if is_known else None,
                    best_candidate_category=best_name,
                    classification_score=round(cls_score, 4),
                    calibrated_confidence=round(cal_conf, 4) if cal_conf is not None else None,
                    novelty_score=round(nov, 6),
                    score_direction=s_dir,
                    rejection_threshold=self.rejection_threshold,
                    is_known=is_known,
                    status="known" if is_known else "unknown",
                    alternatives=alts,
                    router_version=self.router_version,
                )
            )
        return results

    def predict(self, image: Union[Image.Image, torch.Tensor]) -> CategoryPrediction:
        feats = self.extract_features([image])
        return self.predict_from_features(feats)[0]

    def predict_batch(self, images: Sequence[Union[Image.Image, torch.Tensor]]) -> List[CategoryPrediction]:
        if len(images) == 0:
            return []
        feats = self.extract_features(images)
        return self.predict_from_features(feats)
