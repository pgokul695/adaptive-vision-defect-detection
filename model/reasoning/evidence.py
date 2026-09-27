"""Evidence extraction and packaging for multimodal reasoning.

Assembles telemetry from Stage 2 (anomaly localization), Stage 3 (defect sub-classification),
Grad-CAM (CNN local texture), and Fusion Importance (dynamic gating) into a structured package,
and renders a semi-transparent anomaly overlay image for visual grounding in Gemini.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image
import torch

from model.data.datasets import IMAGENET_MEAN, IMAGENET_STD


@dataclass
class EvidencePackage:
    """Structured container encapsulating all pipeline findings for diagnostic reasoning."""

    category: str
    anomaly_score: float
    decision: str  # "anomalous" or "normal"
    defect_type: Optional[str]
    confidence: Optional[float]
    region: str
    fusion_summary: Dict[str, Any]
    gradcam_summary: Optional[Dict[str, Any]] = None
    threshold: float = 0.50

    def to_prompt_text(self) -> str:
        """Serialize evidence package into a clear, structured prompt summary for Gemini."""
        lines = [
            "=== INDUSTRIAL INSPECTION TELEMETRY ===",
            f"- Product Category: {self.category}",
            f"- Anomaly Score: {self.anomaly_score:.4f} (Decision Threshold: {self.threshold:.2f})",
            f"- Pipeline Verdict: {self.decision.upper()}",
        ]

        if self.decision == "anomalous":
            def_str = self.defect_type or "unspecified anomaly"
            conf_str = f"{self.confidence * 100:.1f}%" if self.confidence is not None else "N/A"
            lines.append(f"- Sub-Classification Defect Type (Stage 3): {def_str} (Confidence: {conf_str})")
            lines.append(f"- Detected Defect Region: {self.region}")
        else:
            lines.append("- Sub-Classification: Not triggered (Anomaly score is below defect threshold)")
            lines.append(f"- Surface Status: {self.region}")

        # Multiscale Fusion Analysis
        lines.append("- Multiscale Adaptive Fusion Gate Contributions:")
        cnn_w = self.fusion_summary.get("cnn_weights", [])
        vit_w = self.fusion_summary.get("vit_weights", [])
        scale_names = self.fusion_summary.get(
            "scale_names",
            ["Scale 1 (56x56)", "Scale 2 (28x28)", "Scale 3 (14x14)", "Scale 4 (7x7)"],
        )
        for i, (name, c_val, v_val) in enumerate(zip(scale_names, cnn_w, vit_w), start=1):
            lines.append(f"  * {name}: CNN (Local Texture) {c_val * 100:.1f}%, ViT (Global Context) {v_val * 100:.1f}%")

        dom_branch = self.fusion_summary.get("dominant_branch")
        if dom_branch:
            lines.append(f"  * Architectural Finding: {dom_branch}")

        if self.gradcam_summary:
            top_stages = self.gradcam_summary.get("top_active_stages")
            if top_stages:
                lines.append(f"- Grad-CAM Local Texture Focus: Highest gradient response at {', '.join(top_stages)}")

        return "\n".join(lines)


def compute_region_phrase(anomaly_map: np.ndarray, threshold: float = 0.50) -> str:
    """Compute an intuitive, prose-friendly spatial region phrase from the thresholded centroid.

    Avoids raw pixel coordinates and outputs human-readable terms like 'upper-right quadrant',
    'center region', or 'lower flank'.
    """
    if anomaly_map is None:
        return "unspecified region"

    map_2d = anomaly_map.squeeze()
    if map_2d.ndim != 2:
        return "unspecified region"

    H, W = map_2d.shape

    # Binary mask of significant anomaly pixels
    binary = map_2d >= threshold
    if not np.any(binary):
        if map_2d.max() > 0.20:
            binary = map_2d >= (map_2d.max() * 0.70)
        else:
            return "nominal surface (no defect detected)"

    ys, xs = np.where(binary)
    if len(ys) == 0:
        return "nominal surface (no defect detected)"

    cy = float(np.mean(ys)) / float(H)
    cx = float(np.mean(xs)) / float(W)

    # Near-center bounding box [0.38, 0.62]
    if 0.38 <= cy <= 0.62 and 0.38 <= cx <= 0.62:
        return "center region"

    # Vertical band: upper (<0.40), middle (0.40..0.60), lower (>0.60)
    v = "upper" if cy < 0.40 else ("lower" if cy > 0.60 else "middle")
    # Horizontal band: left (<0.40), center (0.40..0.60), right (>0.60)
    h = "left" if cx < 0.40 else ("right" if cx > 0.60 else "center")

    if v == "middle" and h == "center":
        return "center region"
    elif v == "middle":
        return f"{h} flank"
    elif h == "center":
        return f"{v}-center area"
    else:
        return f"{v}-{h} quadrant"


def render_overlay_image(
    original_image: Union[Image.Image, np.ndarray, torch.Tensor],
    anomaly_map: Union[np.ndarray, torch.Tensor],
    alpha: float = 0.45,
    colormap: int = cv2.COLORMAP_JET,
) -> Image.Image:
    """Draw the predicted anomaly_map as a semi-transparent heatmap overlay on the original image.

    Args:
        original_image: PIL Image, uint8 numpy array [H, W, 3], or normalized tensor [3, H, W].
        anomaly_map: Float array or tensor of shape [H, W] in [0, 1].
        alpha: Heatmap blend weight (0.0 = original image only, 1.0 = heatmap only).
        colormap: OpenCV colormap constant (default: cv2.COLORMAP_JET).

    Returns:
        PIL.Image.Image with heatmap blended over the inspection image.
    """
    # 1. Convert original_image to uint8 RGB numpy array
    if isinstance(original_image, torch.Tensor):
        t = original_image.detach().cpu()
        if t.ndim == 4:
            t = t.squeeze(0)
        mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(3, 1, 1)
        std = np.array(IMAGENET_STD, dtype=np.float32).reshape(3, 1, 1)
        arr = t.numpy() * std + mean
        rgb_np = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
        rgb_np = np.transpose(rgb_np, (1, 2, 0))  # [H, W, 3]
    elif isinstance(original_image, Image.Image):
        rgb_np = np.array(original_image.convert("RGB"))
    elif isinstance(original_image, np.ndarray):
        if original_image.dtype != np.uint8:
            rgb_np = np.clip(original_image * 255.0, 0.0, 255.0).astype(np.uint8)
        else:
            rgb_np = original_image.copy()
    else:
        raise TypeError(f"Unsupported original_image type: {type(original_image)}")

    H, W = rgb_np.shape[:2]

    # 2. Process anomaly map
    if isinstance(anomaly_map, torch.Tensor):
        map_np = anomaly_map.detach().cpu().squeeze().numpy()
    else:
        map_np = np.array(anomaly_map).squeeze()

    # Resize map if dimensions don't match image
    if map_np.shape != (H, W):
        map_np = cv2.resize(map_np, (W, H), interpolation=cv2.INTER_LINEAR)

    map_norm = np.clip(map_np, 0.0, 1.0)
    map_uint8 = (map_norm * 255.0).astype(np.uint8)

    # 3. Apply color map and blend
    heatmap_bgr = cv2.applyColorMap(map_uint8, colormap)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    blended = cv2.addWeighted(rgb_np, 1.0 - alpha, heatmap_rgb, alpha, 0)
    return Image.fromarray(blended)


def build_evidence(
    stage2_output: Dict[str, Any],
    stage3_output: Optional[Dict[str, Any]] = None,
    gradcam_result: Optional[Dict[str, Any]] = None,
    fusion_importance_result: Optional[Dict[str, Any]] = None,
    config: Optional[dict] = None,
) -> EvidencePackage:
    """Assemble telemetry from all pipeline stages into a structured EvidencePackage.

    Args:
        stage2_output: Dict from Stage2Model containing 'anomaly_score' and 'anomaly_map'.
        stage3_output: Optional Dict from SubClassifier containing 'defect_type' and 'confidence'.
        gradcam_result: Optional Dict from compute_gradcam containing 'combined_cam' and 'stage_cams'.
        fusion_importance_result: Optional Dict from compute_fusion_importance containing 'cnn_weights', 'vit_weights'.
        config: Optional configuration dictionary.

    Returns:
        EvidencePackage populated with all diagnostic evidence fields.
    """
    config = config or {}
    category = config.get("product", {}).get("category", "bottle")
    threshold = float(config.get("evaluation", {}).get("threshold", 0.50))

    # Anomaly score and map
    score_raw = stage2_output.get("anomaly_score", 0.0)
    if isinstance(score_raw, torch.Tensor):
        anomaly_score = float(score_raw.squeeze().item())
    else:
        anomaly_score = float(score_raw)

    map_raw = stage2_output.get("anomaly_map")
    if isinstance(map_raw, torch.Tensor):
        anom_map_np = map_raw.detach().cpu().squeeze().numpy()
    elif isinstance(map_raw, np.ndarray):
        anom_map_np = map_raw.squeeze()
    else:
        anom_map_np = None

    decision = "anomalous" if anomaly_score >= threshold else "normal"

    # Stage 3 Defect Classification
    defect_type = None
    confidence = None
    if decision == "anomalous" and stage3_output:
        defect_type = stage3_output.get("defect_type") or stage3_output.get("predicted_defect")
        confidence = stage3_output.get("confidence")
        if confidence is not None:
            confidence = float(confidence)

    # Compute region phrase
    if decision == "anomalous" and anom_map_np is not None:
        region = compute_region_phrase(anom_map_np, threshold=threshold)
    else:
        region = "nominal surface (no defect detected)"

    # Fusion summary
    fusion_summary: Dict[str, Any] = {}
    if fusion_importance_result:
        cnn_w = [float(w) for w in fusion_importance_result.get("cnn_weights", [])]
        vit_w = [float(w) for w in fusion_importance_result.get("vit_weights", [])]
        fusion_summary["cnn_weights"] = cnn_w
        fusion_summary["vit_weights"] = vit_w
        fusion_summary["scale_names"] = fusion_importance_result.get("scale_names", [])

        # Identify dominant branch trend
        if cnn_w and vit_w:
            mean_cnn = float(np.mean(cnn_w))
            mean_vit = float(np.mean(vit_w))
            if mean_cnn > mean_vit:
                dom = f"Local texture (CNN) leads overall with {mean_cnn * 100:.1f}% mean weight across scales."
            else:
                dom = f"Global context (ViT) leads overall with {mean_vit * 100:.1f}% mean weight across scales."
            fusion_summary["dominant_branch"] = dom
    else:
        fusion_summary["cnn_weights"] = [0.5, 0.5, 0.5, 0.5]
        fusion_summary["vit_weights"] = [0.5, 0.5, 0.5, 0.5]

    # Grad-CAM summary
    gradcam_summary: Optional[Dict[str, Any]] = None
    if gradcam_result and "stage_cams" in gradcam_result:
        active_stages = []
        for i, sc in enumerate(gradcam_result["stage_cams"], start=1):
            if isinstance(sc, torch.Tensor):
                sc_np = sc.detach().cpu().squeeze().numpy()
            else:
                sc_np = np.array(sc).squeeze()
            if sc_np.max() > 0.40:
                active_stages.append(f"Stage {i}")
        gradcam_summary = {"top_active_stages": active_stages}

    return EvidencePackage(
        category=category,
        anomaly_score=anomaly_score,
        decision=decision,
        defect_type=defect_type,
        confidence=confidence,
        region=region,
        fusion_summary=fusion_summary,
        gradcam_summary=gradcam_summary,
        threshold=threshold,
    )
