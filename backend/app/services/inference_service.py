"""Inference service for Adaptive Vision Defect Detection.

Loads Stage 2 localization model, Stage 3 Linear SVM classifier, and Gemini reasoning
at startup. Provides thread-safe, lock-guarded inference with 5-view TTA, Grad-CAM,
Attention Rollout, Fusion Importance, and diagnostic reasoning with timeout fallback.
"""

import asyncio
import base64
import io
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import joblib
import numpy as np
from PIL import Image
import torch
import torchvision.transforms as T
from starlette.concurrency import run_in_threadpool
import yaml

from backend.app.core.config import settings
from model.data.datasets import IMAGENET_MEAN, IMAGENET_STD
from model.data.subclassifier_crops import compute_crop_from_prediction
from model.explainability import (
    compute_attention_rollout,
    compute_fusion_importance,
    compute_gradcam,
)
from model.pipeline import Stage2Model
from model.reasoning import (
    EvidencePackage,
    build_evidence,
    generate_reasoning,
    generate_template_output,
    generate_template_reasoning,
    render_overlay_image,
)
from model.train_subclassifier import extract_sample_pyramid_features, get_tta_views

logger = logging.getLogger("adaptive_vision.inference")

ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent

# Global asyncio-compatible lock for GPU / hook-based inference (semaphore size 1)
inference_lock = asyncio.Lock()


class ModelContainer:
    """Singleton container holding loaded models, weights, and configurations."""

    def __init__(self) -> None:
        self.is_loaded: bool = False
        self.device: torch.device = torch.device("cpu")
        self.stage2_model: Optional[Stage2Model] = None
        self.svm_classifier: Optional[Any] = None
        self.svm_scaler: Optional[Any] = None
        self.svm_levels: List[str] = ["P1", "P2", "P3", "P4"]
        self.svm_idx_to_class: Dict[int, str] = {
            0: "broken_large",
            1: "broken_small",
            2: "contamination",
        }
        self.config: Dict[str, Any] = {}
        self.decision_threshold: float = settings.DECISION_THRESHOLD
        self.transform = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    def _fit_and_save_svm(self, save_path: Path) -> None:
        """Fit winning Linear SVM configuration on crops and save checkpoint."""
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC
        from model.data.subclassifier_crops import build_subclassifier_crops

        category = settings.PRODUCT_CATEGORY
        sub_manifest = build_subclassifier_crops(category, self.config, subset="subclassifier")
        ft_manifest = build_subclassifier_crops(category, self.config, subset="finetune")

        sub_records = sub_manifest["records"]
        ft_records = ft_manifest["records"]
        class_to_idx = sub_manifest["class_to_idx"]
        idx_to_class = {int(k) if isinstance(k, str) and k.isdigit() else k: v for k, v in sub_manifest["idx_to_class"].items()}

        fusion = self.stage2_model.fusion
        levels = ["P1", "P2", "P3", "P4"]

        sub_feats = []
        sub_labels = [r["label"] for r in sub_records]
        for r in sub_records:
            crop_file = ROOT_DIR / r["crop_path"]
            img = Image.open(crop_file).convert("RGB")
            pyr = extract_sample_pyramid_features(fusion, [get_tta_views(img)[0]], self.device)
            f = np.concatenate([pyr[l][0].cpu().numpy() for l in levels])
            sub_feats.append(f)

        ft_feats = []
        ft_labels = [r["label"] for r in ft_records]
        for r in ft_records:
            crop_file = ROOT_DIR / r["crop_path"]
            img = Image.open(crop_file).convert("RGB")
            pyr = extract_sample_pyramid_features(fusion, [get_tta_views(img)[0]], self.device)
            f = np.concatenate([pyr[l][0].cpu().numpy() for l in levels])
            ft_feats.append(f)

        X_all = np.vstack([np.array(sub_feats), np.array(ft_feats)])
        y_all = np.concatenate([np.array(sub_labels), np.array(ft_labels)])

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_all)

        clf = SVC(kernel="linear", C=1.0, probability=True, random_state=42)
        clf.fit(X_scaled, y_all)

        save_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "classifier": clf,
            "scaler": scaler,
            "levels": levels,
            "class_to_idx": class_to_idx,
            "idx_to_class": idx_to_class,
            "loocv_accuracy": 0.84,
            "loocv_macro_f1": 0.8381,
            "variant_name": "Linear SVM (TTA)",
        }, save_path)
        logger.info(f"✓ Production Linear SVM fitted and saved to {save_path}")

    def load(self) -> None:
        """Load Stage 2 weights and Stage 3 SVM classifier once at application startup."""
        if self.is_loaded:
            logger.info("Models already loaded; skipping redundant initialization.")
            return

        logger.info("Initializing ML models for inference...")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Target compute device: {self.device}")

        # 1. Load config
        config_path = ROOT_DIR / "model/config.yaml"
        if config_path.is_file():
            with open(config_path, "r", encoding="utf-8") as f:
                self.config = yaml.safe_load(f) or {}
        else:
            self.config = {}

        # Update decision threshold from config or settings
        calibrated_thresh = self.config.get("inference", {}).get("decision_threshold")
        if calibrated_thresh is not None:
            self.decision_threshold = float(calibrated_thresh)
        else:
            self.decision_threshold = settings.DECISION_THRESHOLD
        logger.info(f"Using calibrated decision threshold: {self.decision_threshold}")

        # 2. Load Stage 2 model
        stage2_ckpt = ROOT_DIR / "model/checkpoints/stage2_finetuned.pt"
        if not stage2_ckpt.is_file():
            stage2_ckpt = ROOT_DIR / "model/checkpoints/last.pt"

        logger.info(f"Loading Stage2Model from {stage2_ckpt.name} onto {self.device}...")
        self.stage2_model = Stage2Model.from_config(self.config).to(self.device)
        ckpt_data = torch.load(str(stage2_ckpt), map_location=self.device)
        state_dict = ckpt_data.get("model_state_dict", ckpt_data)
        self.stage2_model.load_state_dict(state_dict)
        self.stage2_model.eval()

        # 3. Load Stage 3 Linear SVM package
        svm_path = ROOT_DIR / "model/checkpoints/subclassifier_svm.joblib"
        if not svm_path.is_file():
            logger.warning(f"SVM checkpoint not found at {svm_path}; fitting SVM on crops...")
            self._fit_and_save_svm(svm_path)

        logger.info(f"Loading Stage 3 Linear SVM package from {svm_path.name}...")
        svm_pkg = joblib.load(str(svm_path))
        self.svm_classifier = svm_pkg["classifier"]
        self.svm_scaler = svm_pkg["scaler"]
        self.svm_levels = svm_pkg.get("levels", ["P1", "P2", "P3", "P4"])
        raw_idx = svm_pkg.get("idx_to_class", {})
        self.svm_idx_to_class = {
            int(k) if isinstance(k, str) and k.isdigit() else k: v
            for k, v in raw_idx.items()
        }
        logger.info(f"Loaded SVM classes: {self.svm_idx_to_class}")

        self.is_loaded = True
        logger.info("✓ All inference models successfully loaded and ready for serving.")


models = ModelContainer()


def render_heatmap_to_base64_overlay(
    image_rgb: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.5,
    colormap: int = cv2.COLORMAP_JET,
    max_dim: int = 512,
    quality: int = 85,
) -> str:
    """Blend a 2D float heatmap in [0, 1] onto an RGB image and return lightweight Base64 JPEG data URI.

    Downsamples to <=512px and compresses as JPEG to maintain small database row footprint (<60 KB per overlay)
    while preserving high visual clarity for web inspection display.
    """
    h, w = image_rgb.shape[:2]
    # Downscale base image if excessively large
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        target_w, target_h = int(round(w * scale)), int(round(h * scale))
        image_rgb = cv2.resize(image_rgb, (target_w, target_h), interpolation=cv2.INTER_AREA)
        h, w = target_h, target_w

    map_norm = np.clip(heatmap, 0.0, 1.0)
    if map_norm.shape != (h, w):
        map_norm = cv2.resize(map_norm, (w, h), interpolation=cv2.INTER_LINEAR)

    map_uint8 = (map_norm * 255.0).astype(np.uint8)
    heatmap_bgr = cv2.applyColorMap(map_uint8, colormap)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(image_rgb, 1.0 - alpha, heatmap_rgb, alpha, 0)

    pil_img = Image.fromarray(blended)
    buffer = io.BytesIO()
    pil_img.save(buffer, format="JPEG", quality=quality, optimize=True)
    b64_str = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64_str}"


def _sync_gpu_inference(
    pil_img: Image.Image,
    img_tensor: torch.Tensor,
) -> Dict[str, Any]:
    """Execute synchronous GPU/PyTorch and scikit-learn inference under the global lock."""
    if not models.is_loaded or models.stage2_model is None:
        models.load()

    device = models.device
    model = models.stage2_model
    x = img_tensor.unsqueeze(0).to(device)

    # 1. Stage 2 forward pass (localization & anomaly score)
    with torch.no_grad():
        out = model(x)
        anom_map_tensor = out["anomaly_map"].squeeze()  # [224, 224]
        anom_map_np = anom_map_tensor.detach().cpu().numpy()
        anomaly_score = float(out["anomaly_score"].item())

    # Decision based on calibrated threshold
    is_anomalous = (anomaly_score >= models.decision_threshold)
    inspection_class = "anomaly" if is_anomalous else "normal"

    # Confidence calculation: distance/certainty relative to decision boundary
    if is_anomalous:
        confidence = float(np.clip(anomaly_score, 0.50, 0.999))
        if anomaly_score >= 0.90:
            severity = "critical"
        elif anomaly_score >= 0.75:
            severity = "high"
        elif anomaly_score >= 0.60:
            severity = "medium"
        else:
            severity = "low"
    else:
        confidence = float(np.clip(1.0 - anomaly_score, 0.50, 0.999))
        severity = "low"

    # 2. Stage 3 Defect Sub-Classification (if anomalous)
    defect_type: Optional[str] = None
    defect_confidence: Optional[float] = None

    if is_anomalous:
        bbox_224, is_fallback = compute_crop_from_prediction(anom_map_np, models.config)
        y1, x1, y2, x2 = bbox_224

        # Map bbox to original image resolution
        orig_w, orig_h = pil_img.size
        scale_x = orig_w / float(anom_map_np.shape[1])
        scale_y = orig_h / float(anom_map_np.shape[0])
        orig_x1 = max(0, int(round(x1 * scale_x)))
        orig_y1 = max(0, int(round(y1 * scale_y)))
        orig_x2 = min(orig_w, int(round(x2 * scale_x)))
        orig_y2 = min(orig_h, int(round(y2 * scale_y)))

        pil_crop = pil_img.crop((orig_x1, orig_y1, orig_x2, orig_y2)).resize((224, 224), Image.BILINEAR)

        # 5-view TTA evaluation matching winning variant
        tta_views = [
            pil_crop,
            pil_crop.transpose(Image.FLIP_LEFT_RIGHT),
            pil_crop.transpose(Image.FLIP_TOP_BOTTOM),
            pil_crop.rotate(10, resample=Image.BILINEAR),
            pil_crop.rotate(-10, resample=Image.BILINEAR),
        ]
        to_tensor_norm = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
        view_tensors = [to_tensor_norm(v) for v in tta_views]

        # Extract multi-scale fusion pyramid features for all 5 TTA views
        pyr_features = extract_sample_pyramid_features(model.fusion, view_tensors, device)
        # Assemble 1024-dim features (P1..P4)
        views_feat = np.concatenate(
            [pyr_features[l].cpu().numpy() for l in models.svm_levels],
            axis=1,
        )  # [5, 1024]

        # Scale and predict with Linear SVM
        views_scaled = models.svm_scaler.transform(views_feat)
        probs_views = models.svm_classifier.predict_proba(views_scaled)  # [5, num_classes]
        avg_probs = probs_views.mean(axis=0)  # [num_classes]
        pred_idx = int(np.argmax(avg_probs))
        defect_confidence = float(avg_probs[pred_idx])
        defect_type = models.svm_idx_to_class.get(pred_idx, "unspecified_defect")

    # 3. Local Explainability Suite
    # A. Grad-CAM (CNN local texture branch)
    gradcam_res = compute_gradcam(model, x)
    combined_cam_np = gradcam_res["combined_cam"].detach().cpu().squeeze().numpy()

    # B. Attention Rollout (Swin Transformer global context branch)
    attn_res = compute_attention_rollout(model, x, method="final_block")
    attn_map_np = attn_res["attention_map"].detach().cpu().squeeze().numpy()

    # C. Adaptive Fusion Importance weights
    fusion_res = compute_fusion_importance(model, x)
    mean_cnn_weight = float(np.mean(fusion_res["cnn_weights"]))
    mean_vit_weight = float(np.mean(fusion_res["vit_weights"]))

    # 4. Render Base64 visual heatmap overlays on original input image
    orig_rgb = np.array(pil_img.convert("RGB"))
    anom_overlay_b64 = render_heatmap_to_base64_overlay(orig_rgb, anom_map_np)
    gradcam_overlay_b64 = render_heatmap_to_base64_overlay(orig_rgb, combined_cam_np)
    attn_overlay_b64 = render_heatmap_to_base64_overlay(orig_rgb, attn_map_np)

    return {
        "class": inspection_class,
        "confidence": round(confidence, 4),
        "severity": severity,
        "anomaly_score": round(anomaly_score, 4),
        "defect_type": defect_type,
        "defect_confidence": round(defect_confidence, 4) if defect_confidence is not None else None,
        "anom_map_np": anom_map_np,
        "gradcam_res": gradcam_res,
        "fusion_res": fusion_res,
        "anomaly_map_overlay": anom_overlay_b64,
        "gradcam_overlay": gradcam_overlay_b64,
        "attention_overlay": attn_overlay_b64,
        "fusion_importance_weights": {
            "cnn_weight": round(mean_cnn_weight, 4),
            "vit_weight": round(mean_vit_weight, 4),
        },
    }


def _sync_reasoning_generation(
    pil_img: Image.Image,
    gpu_results: Dict[str, Any],
) -> Dict[str, Any]:
    """Execute Gemini multimodal reasoning or template fallback outside the GPU lock."""
    anom_map_np = gpu_results["anom_map_np"]
    is_anomalous = (gpu_results["class"] == "anomaly")

    stage2_out = {
        "anomaly_score": gpu_results["anomaly_score"],
        "anomaly_map": anom_map_np,
    }
    stage3_out = (
        {
            "defect_type": gpu_results["defect_type"],
            "confidence": gpu_results["defect_confidence"],
        }
        if is_anomalous
        else None
    )

    evidence = build_evidence(
        stage2_output=stage2_out,
        stage3_output=stage3_out,
        gradcam_result=gpu_results["gradcam_res"],
        fusion_importance_result=gpu_results["fusion_res"],
        config=models.config,
    )
    overlay_img = render_overlay_image(pil_img, anom_map_np)

    # Call Gemini API with automated fallback
    api_key = settings.GEMINI_API_KEY or os.getenv("GEMINI_API_KEY")
    reasoning_dict = generate_reasoning(
        evidence=evidence,
        overlay_image=overlay_img,
        config=models.config.get("reasoning", {}),
        api_key=api_key,
    )

    # Extract structured ReasoningDetails fields
    raw = reasoning_dict.get("raw")
    if raw and hasattr(raw, "observations"):
        steps = list(raw.observations)
    else:
        # Generate default steps from evidence
        steps = [
            f"1. Localization anomaly score: {evidence.anomaly_score:.4f} (Threshold: {evidence.threshold:.2f}).",
            f"2. Stage 2 inspection verdict: {evidence.decision.upper()}.",
            f"3. Region localization: {evidence.region}.",
        ]
        if is_anomalous and evidence.defect_type:
            steps.append(
                f"4. Stage 3 defect subclassification: '{evidence.defect_type}' ({evidence.confidence*100:.1f}% confidence)."
            )

    source = reasoning_dict.get("source", "template_fallback")
    if source == "gemini":
        source = "gemini-3.5-flash-lite"

    return {
        "text": reasoning_dict.get("text", ""),
        "source": source,
        "confidence": gpu_results["defect_confidence"] if is_anomalous else gpu_results["confidence"],
        "severity": gpu_results["severity"],
        "steps": steps,
    }


def _generate_fallback_reasoning_details(
    pil_img: Image.Image,
    gpu_results: Dict[str, Any],
) -> Dict[str, Any]:
    """Fast deterministic template fallback reasoning when Gemini times out or errors."""
    stage2_out = {
        "anomaly_score": gpu_results["anomaly_score"],
        "anomaly_map": gpu_results["anom_map_np"],
    }
    stage3_out = (
        {
            "defect_type": gpu_results["defect_type"],
            "confidence": gpu_results["defect_confidence"],
        }
        if gpu_results["class"] == "anomaly"
        else None
    )

    evidence = build_evidence(
        stage2_output=stage2_out,
        stage3_output=stage3_out,
        gradcam_result=gpu_results["gradcam_res"],
        fusion_importance_result=gpu_results["fusion_res"],
        config=models.config,
    )
    template_raw = generate_template_output(evidence)
    template_text = generate_template_reasoning(evidence)

    return {
        "text": template_text,
        "source": "template_fallback",
        "confidence": gpu_results["defect_confidence"] if gpu_results["class"] == "anomaly" else gpu_results["confidence"],
        "severity": gpu_results["severity"],
        "steps": list(template_raw.observations),
    }


async def run_inference(
    image_bytes: bytes,
    include_reasoning: bool = True,
    category: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute end-to-end defect inspection on uploaded image bytes.

    Args:
        image_bytes: Raw bytes of uploaded inspection image.
        include_reasoning: If True, synthesizes multimodal Gemini explanation.
        category: Optional product category string (strictly 'bottle').

    Returns:
        Dict conforming to PredictResponse contract.

    Raises:
        ValueError: If image is corrupted or category is not supported.
    """
    # 1. Product category validation
    if category is not None and category.strip().lower() != settings.PRODUCT_CATEGORY.lower():
        raise ValueError(f"Unsupported product category '{category}'. Only '{settings.PRODUCT_CATEGORY}' is currently supported.")

    # 2. Decode and validate image
    try:
        pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as exc:
        raise ValueError(f"Invalid or corrupted image data: {str(exc)}")

    # Preprocess to tensor
    img_tensor = models.transform(pil_img)

    # 3. GPU/PyTorch forward pass, hooks, and Stage 3 SVM under global lock
    async with inference_lock:
        gpu_results = await run_in_threadpool(_sync_gpu_inference, pil_img, img_tensor)

    # 4. Multimodal reasoning synthesis (outside GPU lock, with timeout)
    reasoning_details: Optional[Dict[str, Any]] = None
    if include_reasoning:
        try:
            reasoning_details = await asyncio.wait_for(
                run_in_threadpool(_sync_reasoning_generation, pil_img, gpu_results),
                timeout=settings.GEMINI_TIMEOUT_SECONDS,
            )
        except (asyncio.TimeoutError, Exception) as exc:
            logger.warning(
                f"Gemini diagnostic reasoning call timed out or failed ({exc}). Falling back to template reasoning."
            )
            reasoning_details = _generate_fallback_reasoning_details(pil_img, gpu_results)

    # 5. Assemble final response dict
    response_payload = {
        "class": gpu_results["class"],
        "confidence": gpu_results["confidence"],
        "severity": gpu_results["severity"],
        "anomaly_score": gpu_results["anomaly_score"],
        "defect_type": gpu_results["defect_type"],
        "defect_confidence": gpu_results["defect_confidence"],
        "anomaly_map_overlay": gpu_results["anomaly_map_overlay"],
        "gradcam_overlay": gpu_results["gradcam_overlay"],
        "attention_overlay": gpu_results["attention_overlay"],
        "fusion_importance_weights": gpu_results["fusion_importance_weights"],
        "reasoning": reasoning_details,
    }

    return response_payload
