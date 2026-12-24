"""Category-aware normal-only calibration under P1_ONE_CLASS."""

from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from model.data.leakage import LeakageAuditor
from model.data.samplers import ManifestDataset, make_dataloader
from model.stage2.architectures import UniversalStage2Model


class Stage2Calibrator:
    """Computes global and per-category thresholds strictly from P1 calib_nominal."""

    @staticmethod
    def calibrate(
        model: UniversalStage2Model,
        manifest: Dict[str, Any],
        dataset_root: Path,
        device: torch.device,
        target_fpr: float = 0.05,
        image_size: int = 224,
        categories: Optional[List[str]] = None,
        out_path: Optional[Path] = None,
    ) -> Dict[str, Any]:
        LeakageAuditor.assert_clean(manifest, expected_protocol="P1_ONE_CLASS")
        calib_ds = ManifestDataset(
            manifest=manifest,
            dataset_root=dataset_root,
            split="calib_nominal",
            task="stage2",
            profile="calibration",
            image_size=image_size,
            categories=categories,
        )
        # Verify strictly normal samples
        for s in calib_ds.samples:
            if s["status"] != "normal" or s["official_split"] not in ("train", "validation"):
                raise RuntimeError(f"Calibration leakage detected on sample {s['sample_id']}")

        dl = make_dataloader(calib_ds, batch_size=8, sampling="deterministic")
        model.eval()

        img_scores_all: List[float] = []
        pix_p99_all: List[float] = []
        by_cat_img: Dict[str, List[float]] = defaultdict(list)
        by_cat_pix: Dict[str, List[float]] = defaultdict(list)

        with torch.no_grad():
            for batch in dl:
                imgs = batch["image"].to(device)
                cat_ids = batch["category_id"].to(device)
                out = model(imgs, category_ids=cat_ids)
                scores = out["anomaly_score"].detach().cpu().numpy()
                maps = out["anomaly_map"].detach().cpu().numpy()
                for i, cat in enumerate(batch["category"]):
                    sc = float(scores[i])
                    px = float(np.quantile(maps[i], 0.99))
                    img_scores_all.append(sc)
                    pix_p99_all.append(px)
                    by_cat_img[cat].append(sc)
                    by_cat_pix[cat].append(px)

        arr_img = np.array(img_scores_all, dtype=np.float64)
        arr_pix = np.array(pix_p99_all, dtype=np.float64)
        global_img_th = float(np.quantile(arr_img, 1.0 - target_fpr))
        global_pix_th = float(np.quantile(arr_pix, 1.0 - target_fpr))
        min_needed = int(math.ceil(1.0 / max(target_fpr, 1e-6)))

        per_cat = {}
        for cat in sorted(by_cat_img.keys()):
            c_arr = np.array(by_cat_img[cat], dtype=np.float64)
            p_arr = np.array(by_cat_pix[cat], dtype=np.float64)
            c_th = float(np.quantile(c_arr, 1.0 - target_fpr))
            p_th = float(np.quantile(p_arr, 1.0 - target_fpr))
            empirical_fpr = float((c_arr > c_th).mean())
            per_cat[cat] = {
                "num_samples": int(len(c_arr)),
                "sufficient_for_target_fpr": len(c_arr) >= min_needed,
                "min_samples_needed": min_needed,
                "mean_score": round(float(c_arr.mean()), 6),
                "max_score": round(float(c_arr.max()), 6),
                "image_threshold": round(c_th, 6),
                "pixel_threshold": round(p_th, 6),
                "empirical_calib_fpr": round(empirical_fpr, 4),
            }

        report = {
            "protocol": "P1_ONE_CLASS",
            "manifest_hash": manifest["manifest_hash"],
            "calibration_method": f"normal_quantile_fpr_{target_fpr}",
            "target_fpr": target_fpr,
            "num_calib_total": int(len(arr_img)),
            "global_image_threshold": round(global_img_th, 6),
            "global_pixel_threshold": round(global_pix_th, 6),
            "global_empirical_calib_fpr": round(float((arr_img > global_img_th).mean()), 4),
            "per_category": per_cat,
        }
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

