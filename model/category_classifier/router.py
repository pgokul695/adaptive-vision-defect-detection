"""Stage 1 Routing Interface for multi-product inspection (isolated from legacy bottle prod path)."""

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Union

from PIL import Image
import torch

from model.category_classifier.classifier import CategoryClassifier, CategoryPrediction


@dataclass
class RoutingDecision:
    """Routing decision passed downstream to Stage 2."""

    routed_category: Optional[str]
    routed_category_id: Optional[int]
    mode: str  # "auto" or "explicit"
    accepted: bool
    rejection_reason: Optional[str]
    router_version: str
    prediction: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class Stage1Router:
    """Routes incoming images via automatic identification or explicit category selection."""

    def __init__(self, classifier: Optional[CategoryClassifier] = None) -> None:
        self.classifier = classifier

    def route(
        self,
        image: Optional[Union[Image.Image, torch.Tensor]] = None,
        explicit_category: Optional[str] = None,
    ) -> RoutingDecision:
        if explicit_category is not None:
            if self.classifier is not None:
                if explicit_category not in self.classifier.category_id_map:
                    return RoutingDecision(
                        routed_category=None,
                        routed_category_id=None,
                        mode="explicit",
                        accepted=False,
                        rejection_reason=f"Unsupported category '{explicit_category}'.",
                        router_version=self.classifier.router_version,
                    )
                return RoutingDecision(
                    routed_category=explicit_category,
                    routed_category_id=self.classifier.category_id_map[explicit_category],
                    mode="explicit",
                    accepted=True,
                    rejection_reason=None,
                    router_version=self.classifier.router_version,
                )
            return RoutingDecision(
                routed_category=explicit_category,
                routed_category_id=None,
                mode="explicit",
                accepted=True,
                rejection_reason=None,
                router_version="explicit-only",
            )

        if self.classifier is None:
            raise RuntimeError("Automatic routing requires a loaded CategoryClassifier.")
        if image is None:
            raise ValueError("Automatic routing requires an input image.")

        pred: CategoryPrediction = self.classifier.predict(image)
        if not pred.is_known:
            # Never silently fall back to 'bottle' on unknown categories
            return RoutingDecision(
                routed_category=None,
                routed_category_id=None,
                mode="auto",
                accepted=False,
                rejection_reason=f"Unknown category rejected (best_candidate={pred.best_candidate_category}, novelty={pred.novelty_score}).",
                router_version=pred.router_version,
                prediction=pred.to_dict(),
            )

        return RoutingDecision(
            routed_category=pred.category_name,
            routed_category_id=pred.category_id,
            mode="auto",
            accepted=True,
            rejection_reason=None,
            router_version=pred.router_version,
            prediction=pred.to_dict(),
        )

