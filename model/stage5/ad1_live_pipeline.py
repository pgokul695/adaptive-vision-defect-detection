"""Shared live AD1 inference pipeline used by offline parity CLI and POST /v2/predict."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import joblib
import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image

from model.category_classifier.classifier import CategoryClassifier
from model.data.transforms import PairedTransform
from model.stage2.patch_nn import PatchNNDetector

ROOT_DIR = Path(__file__).resolve().parent.parent.parent


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def render_display_overlay_jpeg(
    image_rgb: np.ndarray,
    raw_map_224: np.ndarray,
    alpha: float = 0.5,
    max_dim: int = 512,
    quality: int = 85,
) -> str:
    """Resize raw 224x224 localization map to image geometry, normalize for display only, and encode JPEG URI."""
    h, w = image_rgb.shape[:2]
    map_orig = cv2.resize(raw_map_224.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    m_min = float(map_orig.min())
    m_max = float(map_orig.max())
    map_disp = np.clip((map_orig - m_min) / max(m_max - m_min, 1e-8), 0.0, 1.0)

    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        tw, th = int(round(w * scale)), int(round(h * scale))
        image_rgb = cv2.resize(image_rgb, (tw, th), interpolation=cv2.INTER_AREA)
        map_disp = cv2.resize(map_disp, (tw, th), interpolation=cv2.INTER_LINEAR)

    map_uint8 = (map_disp * 255.0).astype(np.uint8)
    heatmap_bgr = cv2.applyColorMap(map_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(image_rgb, 1.0 - alpha, heatmap_rgb, alpha, 0)

    buf = io.BytesIO()
    Image.fromarray(blended).save(buf, format="JPEG", quality=quality, optimize=True)
    b64_str = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64_str}"


class AD1LivePipeline:
    """Thread-safe, bounded-bank live AD1 pipeline (Stage 1 R-CLOSED -> P0 -> Stage 3)."""

    def __init__(
        self,
        router_path: Path = ROOT_DIR / "runs/phase2/artifacts/closed_set_router.joblib",
        banks_dir: Path = ROOT_DIR / "runs/phase3f1/banks",
        cal_lock_path: Path = ROOT_DIR / "docs/phase4a/p0_per_category_calibration_lock.json",
        classifier_bundle_path: Optional[Path] = ROOT_DIR / "runs/phase5b/ad1_demo_defect_classifiers.joblib",
        max_resident_banks: int = 4,
        device: Optional[torch.device] = None,
    ) -> None:
        self.router_path = Path(router_path)
        self.banks_dir = Path(banks_dir)
        self.cal_lock_path = Path(cal_lock_path)
        self.classifier_bundle_path = Path(classifier_bundle_path) if classifier_bundle_path is not None else None
        self.max_resident_banks = max(1, int(max_resident_banks))
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._lock = threading.RLock()

        if not self.router_path.exists():
            raise FileNotFoundError(f"Missing Stage 1 router artifact: {self.router_path}")
        if not self.cal_lock_path.exists():
            raise FileNotFoundError(f"Missing Stage 2 calibration lock: {self.cal_lock_path}")

        # Shared Stage 1 CategoryClassifier (exact preprocessing, backbone, L2-norm, and calibration)
        self.s1_router = CategoryClassifier.load(self.router_path, device=self.device, load_backbone=True)
        self.router_art = {"class_names": self.s1_router.class_names}
        self.class_names = list(self.s1_router.class_names)
        self.cal_thresholds: Dict[str, float] = {
            cat: float(info["threshold_95pct"])
            for cat, info in json.loads(self.cal_lock_path.read_text(encoding="utf-8"))["per_category"].items()
        }

        # Verify all 15 bank files exist upfront
        for cat in self.class_names:
            bp = self.banks_dir / f"{cat}_bank.pt"
            if not bp.exists():
                raise FileNotFoundError(f"Missing AD1 P0 bank for category '{cat}': {bp}")
            if cat not in self.cal_thresholds:
                raise KeyError(f"Missing calibration threshold for category '{cat}'")

        self.p0_detector = PatchNNDetector(pretrained=True).to(self.device)
        self.p0_detector.eval()
        self.p0_tf = PairedTransform(profile="test", image_size=224)

        self.s3_backbone = timm.create_model("resnet50", pretrained=True, num_classes=0).to(self.device)
        self.s3_backbone.eval()
        self.s3_tf = PairedTransform(profile="test", image_size=224)

        # LRU-bounded category bank cache
        self._bank_cache: OrderedDict[str, torch.Tensor] = OrderedDict()

        # Defect classifiers (demo bundle or injected fold models for offline parity)
        self.classifier_bundle: Optional[Dict[str, Any]] = None
        if self.classifier_bundle_path is not None and self.classifier_bundle_path.exists():
            self.classifier_bundle = joblib.load(self.classifier_bundle_path)

        self.model_versions = {
            "stage1_router": "r_closed_mobilenetv3_small_logreg",
            "stage1_sha256": _sha256_file(self.router_path)[:16],
            "stage2_detector": "p0_patch_nn_resnet50_layer2_3",
            "stage3_classifier": (
                self.classifier_bundle.get("bundle_version", "phase5b_demo_full_image_logreg")
                if self.classifier_bundle is not None
                else "offline_fold_models_or_unloaded"
            ),
        }

    def _get_bank(self, category: str) -> torch.Tensor:
        if category in self._bank_cache:
            self._bank_cache.move_to_end(category)
            return self._bank_cache[category]
        bp = self.banks_dir / f"{category}_bank.pt"
        if not bp.exists():
            raise FileNotFoundError(f"Missing AD1 P0 bank for category '{category}': {bp}")
        bk = torch.load(bp, map_location=self.device, weights_only=False)
        tensor = bk["bank_tensor"].to(self.device)
        self._bank_cache[category] = tensor
        self._bank_cache.move_to_end(category)
        while len(self._bank_cache) > self.max_resident_banks:
            self._bank_cache.popitem(last=False)
        return tensor

    def resident_bank_categories(self) -> Tuple[str, ...]:
        with self._lock:
            return tuple(self._bank_cache.keys())

    @torch.no_grad()
    def predict(
        self,
        image_input: bytes | Image.Image,
        classifier_override: Optional[Dict[str, Dict[str, Any]]] = None,
        include_overlay: bool = True,
        return_raw_map: bool = False,
    ) -> Dict[str, Any]:
        """Run end-to-end closed-set AD1 inspection without any ground-truth metadata."""
        t0 = time.perf_counter()
        if isinstance(image_input, (bytes, bytearray)):
            try:
                pil_img = Image.open(io.BytesIO(image_input)).convert("RGB")
            except Exception as exc:
                raise ValueError(f"Invalid image bytes: {exc}") from exc
        elif isinstance(image_input, Image.Image):
            pil_img = image_input.convert("RGB")
        else:
            raise TypeError(f"Expected bytes or PIL.Image.Image, got {type(image_input)}")

        with self._lock:
            # Stage 1: Closed-set 15-category product routing via CategoryClassifier
            ts1 = time.perf_counter()
            s1_pred = self.s1_router.predict(pil_img)
            pred_cat = str(s1_pred.best_candidate_category)
            routing_conf = float(s1_pred.calibrated_confidence if s1_pred.calibrated_confidence is not None else s1_pred.classification_score)
            s1_ms = (time.perf_counter() - ts1) * 1000.0

            # Stage 2: Predicted-category P0 bank + frozen per-category diagnostic threshold
            ts2 = time.perf_counter()
            x_p0, _, _ = self.p0_tf(pil_img, None)
            bank = self._get_bank(pred_cat)
            p0_out = self.p0_detector.predict_with_bank(x_p0.unsqueeze(0).to(self.device), bank)
            det_score = float(p0_out["anomaly_score"].item())
            raw_map = p0_out["anomaly_map"].squeeze().cpu().numpy().astype(np.float32)
            thr = float(self.cal_thresholds[pred_cat])
            is_anom = bool(det_score >= thr)
            decision = "anomaly" if is_anom else "normal"
            s2_ms = (time.perf_counter() - ts2) * 1000.0

            # Stage 3: Defect-type classification (only if anomalous and supported)
            ts3 = time.perf_counter()
            typing_available = pred_cat != "toothbrush"
            defect_type: Optional[str] = None
            defect_conf: Optional[float] = None
            if is_anom and typing_available:
                cat_models = (
                    classifier_override
                    if classifier_override is not None
                    else (self.classifier_bundle["models"] if self.classifier_bundle is not None else None)
                )
                if cat_models is None or pred_cat not in cat_models:
                    raise RuntimeError(f"Defect classifier unavailable for supported category '{pred_cat}'")
                x_s3, _, _ = self.s3_tf(pil_img, None)
                emb_s3 = self.s3_backbone(x_s3.unsqueeze(0).to(self.device)).cpu().numpy().astype(np.float32)
                c_art = cat_models[pred_cat]
                x_scaled = c_art["scaler"].transform(emb_s3)
                d_clf = c_art["classifier"]
                d_idx = int(d_clf.predict(x_scaled)[0])
                d_probs = d_clf.predict_proba(x_scaled)[0]
                defect_type = str(c_art["classes"][d_idx])
                defect_conf = float(d_probs[d_idx])
            s3_ms = (time.perf_counter() - ts3) * 1000.0

            # Overlay rendering (display normalization only)
            tov = time.perf_counter()
            overlay_b64 = ""
            if include_overlay:
                overlay_b64 = render_display_overlay_jpeg(np.asarray(pil_img, dtype=np.uint8), raw_map)
            ov_ms = (time.perf_counter() - tov) * 1000.0

        total_ms = (time.perf_counter() - t0) * 1000.0
        res: Dict[str, Any] = {
            "predicted_product": pred_cat,
            "routing_mode": "closed_set_15",
            "routing_confidence": round(routing_conf, 6),
            "detector_score": det_score,
            "detector_threshold": thr,
            "decision": decision,
            "typing_available": typing_available,
            "defect_type": defect_type,
            "defect_confidence": round(defect_conf, 6) if defect_conf is not None else None,
            "overlay_mime": "image/jpeg" if include_overlay else None,
            "anomaly_map_overlay": overlay_b64,
            "heatmap_semantics": "raw_p0_distance_display_normalized_localization_evidence_not_probability",
            "model_versions": dict(self.model_versions),
            "stage_timings_ms": {
                "stage1_ms": round(s1_ms, 3),
                "stage2_ms": round(s2_ms, 3),
                "stage3_ms": round(s3_ms, 3),
                "overlay_ms": round(ov_ms, 3),
                "total_ms": round(total_ms, 3),
            },
        }
        if return_raw_map:
            res["raw_anomaly_map"] = raw_map
        return res

