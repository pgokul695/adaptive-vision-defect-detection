"""Standalone S0_58 CNN-Transformer Inference Adapter & Parity CLI.

Supports the 14 eligible MVTec AD1 products under the frozen S0_58 recipe:
  - ResNet-50 (resnet50.a1_in1k, s0 112x112) + DINOv2 ViT-S/14 (blocks [6,11,9])
  - PairedTransform(448x448), FP32 16,384-patch banks, LOSO N2, S1 (k=2008)
  - Locked rank-58-of-59 thresholds with strict > comparison
  - toothbrush is explicitly disabled and rejected.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import hashlib
import io
import json
import resource
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch

from model.backbones.cnn_backbone import CNNBackbone
from model.data.transforms import PairedTransform
from model.stage2.phase6e_density_study import chunked_min_sq_dist
from model.stage2.phase8g_extract import MultiBlockDINOv2, _align_norm
from model.stage2.phase8m_run import topk_mean_score

ROOT = Path(__file__).resolve().parents[2]
DEV_5 = ("screw", "cable", "grid", "capsule", "wood")
REMAINING_9 = ("bottle", "carpet", "hazelnut", "leather", "metal_nut", "pill", "tile", "transistor", "zipper")
ELIGIBLE_14 = DEV_5 + REMAINING_9
SCALE_SPECS = (
    ("s0_cnn", (112, 112), 256, None),
    ("s1_b6", (56, 56), 384, 6),
    ("s2_b11", (28, 28), 384, 11),
    ("s3_b9", (14, 14), 384, 9),
)
EXPECTED_RESNET_SHA256 = "773525d5821de224f8f30c33377b7a795d7863e08522698200d3217d3f2a41bb"
EXPECTED_DINO_SHA256 = "04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _n2_apply(arr: np.ndarray, sorted_tr: np.ndarray, n2_scale: float) -> np.ndarray:
    flat = arr.ravel()
    n_tot = len(sorted_tr)
    idx_ge = np.searchsorted(sorted_tr, flat, side="left")
    ev = -np.log((1.0 + (n_tot - idx_ge)) / (n_tot + 1.0)) / n2_scale
    return ev.reshape(arr.shape).astype(np.float32)


class S058Adapter:
    """Standalone frozen S0_58 detector with bounded LRU bank cache."""

    def __init__(
        self,
        root: Path = ROOT,
        max_resident_products: int = 2,
        device: torch.device | None = None,
        verify_weights: bool = True,
        load_backbones: bool = True,
    ) -> None:
        self.root = Path(root).resolve()
        self.max_resident_products = max(1, int(max_resident_products))
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.detector_id = "S0_58_A448_G3"

        if verify_weights:
            self._verify_cached_backbones()

        self.thresholds = self._load_locked_thresholds()
        self.tf448 = PairedTransform(profile="test", image_size=448)
        self._bank_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()

        self.dino: MultiBlockDINOv2 | None = None
        self.cnn_s0: CNNBackbone | None = None
        if load_backbones:
            t0 = time.perf_counter()
            self.dino = MultiBlockDINOv2().to(self.device)
            self.cnn_s0 = CNNBackbone("resnet50", pretrained=True, out_indices=(1,)).to(self.device)
            self.cnn_s0.eval()
            self.cold_start_sec = round(time.perf_counter() - t0, 4)
        else:
            self.cold_start_sec = 0.0

    def _verify_cached_backbones(self) -> None:
        res_p = Path.home() / ".cache/huggingface/hub/models--timm--resnet50.a1_in1k/snapshots/767268603ca0cb0bfe326fa87277f19c419566ef/model.safetensors"
        dino_p = Path.home() / ".cache/huggingface/hub/models--timm--vit_small_patch14_dinov2.lvd142m/snapshots/4610ca143709d58a633b6397a74412c2c3842454/model.safetensors"
        if not res_p.exists() or _sha256_file(res_p) != EXPECTED_RESNET_SHA256:
            raise FileNotFoundError(f"ResNet-50 weight missing or hash mismatch: {res_p}")
        if not dino_p.exists() or _sha256_file(dino_p) != EXPECTED_DINO_SHA256:
            raise FileNotFoundError(f"DINOv2 weight missing or hash mismatch: {dino_p}")

    def _load_locked_thresholds(self) -> dict[str, float]:
        out: dict[str, float] = {}
        t8_lock = json.loads((self.root / "docs/phase8t/calibration_thresholds_lock.json").read_text(encoding="utf-8"))
        t8_path = self.root / t8_lock["file"]
        if _sha256_file(t8_path) != t8_lock["sha256"]:
            raise ValueError("Phase 8T calibration_thresholds.json hash mismatch")
        t8_data = json.loads(t8_path.read_text(encoding="utf-8"))["thresholds"]["S0_58"]
        for c in DEV_5:
            out[c] = float(t8_data[c]["tau"])

        v8_lock = json.loads((self.root / "docs/phase8v/calibration_thresholds_lock.json").read_text(encoding="utf-8"))
        v8_path = self.root / v8_lock["file"]
        if _sha256_file(v8_path) != v8_lock["sha256"]:
            raise ValueError("Phase 8V calibration_thresholds.json hash mismatch")
        v8_data = json.loads(v8_path.read_text(encoding="utf-8"))["thresholds"]
        for c in REMAINING_9:
            out[c] = float(v8_data[c]["tau"])
        return out

    def bank_path_for(self, product: str) -> Path:
        if product == "toothbrush":
            raise ValueError("toothbrush is disabled in Phase 9A (separate S0_TOOTHBRUSH_ALT_29_25 recipe)")
        if product not in ELIGIBLE_14:
            raise ValueError(f"Unknown or unsupported product: {product!r}")
        if product in REMAINING_9:
            return self.root / "runs/phase8v/banks" / product / "g3_banks_n2_cal.npz"
        return self.root / "runs/phase9a1/banks" / product / "g3_banks_n2_cal.npz"

    def _load_product_bank(self, product: str) -> dict[str, Any]:
        if product in self._bank_cache:
            self._bank_cache.move_to_end(product)
            return self._bank_cache[product]

        bp = self.bank_path_for(product)
        if not bp.exists():
            raise FileNotFoundError(f"Missing S0_58 FP32 bank/N2 artifact for {product!r}: {bp}")

        loaded: dict[str, Any] = {"bank_path": str(bp), "bank_sha256": _sha256_file(bp)}
        with np.load(bp, allow_pickle=False) as z:
            for sname, _, dim, _ in SCALE_SPECS:
                bk = z[f"{sname}_bank"]
                if bk.dtype != np.float32:
                    raise ValueError(f"{product}/{sname}: expected float32 bank, got {bk.dtype}")
                if bk.ndim != 2 or bk.shape != (16384, dim):
                    raise ValueError(f"{product}/{sname}: incompatible bank shape {bk.shape}, expected (16384, {dim})")
                loaded[f"{sname}_bank"] = torch.from_numpy(bk).to(self.device)
                loaded[f"{sname}_norm_v"] = float(z[f"{sname}_norm_v"])
                loaded[f"{sname}_sorted_tr"] = z[f"{sname}_sorted_tr"].astype(np.float32)
                loaded[f"{sname}_n2_sc"] = float(z[f"{sname}_n2_sc"])

        self._bank_cache[product] = loaded
        self._bank_cache.move_to_end(product)
        while len(self._bank_cache) > self.max_resident_products:
            evicted_k, evicted_v = self._bank_cache.popitem(last=False)
            for sname, _, _, _ in SCALE_SPECS:
                del evicted_v[f"{sname}_bank"]
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        return loaded

    @staticmethod
    def decode_image(image_input: bytes | Path | Image.Image) -> Image.Image:
        if isinstance(image_input, Path):
            if not image_input.is_file():
                raise FileNotFoundError(f"Image file not found: {image_input}")
            with Image.open(image_input) as im:
                return im.convert("RGB")
        if isinstance(image_input, (bytes, bytearray)):
            if not image_input:
                raise ValueError("Empty image bytes")
            with Image.open(io.BytesIO(image_input)) as im:
                return im.convert("RGB")
        if isinstance(image_input, Image.Image):
            return image_input.convert("RGB")
        raise TypeError(f"Unsupported image_input type: {type(image_input)}")

    @torch.no_grad()
    def predict(self, product: str, image_input: bytes | Path | Image.Image) -> dict[str, Any]:
        if product not in ELIGIBLE_14:
            raise ValueError(f"Product {product!r} is not an enabled S0_58 product")
        if self.dino is None or self.cnn_s0 is None:
            raise RuntimeError("Backbones not loaded")

        pil_img = self.decode_image(image_input)
        orig_w, orig_h = pil_img.size

        tb0 = time.perf_counter()
        bank_data = self._load_product_bank(product)
        bank_load_ms = (time.perf_counter() - tb0) * 1000.0

        tf0 = time.perf_counter()
        img_t = self.tf448(pil_img, None)[0].unsqueeze(0).to(self.device)
        c0 = self.cnn_s0(img_t)[0][0].permute(1, 2, 0).reshape(112 * 112, 256).contiguous().half().float()
        raw_blks = self.dino.forward_blocks(img_t)
        blks = {b: raw_blks[b][0:1].contiguous().half().float() for b in (6, 11, 9)}
        backbone_ms = (time.perf_counter() - tf0) * 1000.0

        tn0 = time.perf_counter()
        map_448 = np.zeros((448, 448), dtype=np.float32)
        for sname, grid, dim, blk in SCALE_SPECS:
            hs, ws = grid
            p = hs * ws
            q = c0 if blk is None else _align_norm(blks[blk], grid)[0].permute(1, 2, 0).reshape(p, dim)
            d_n = (chunked_min_sq_dist(q, bank_data[f"{sname}_bank"]) / bank_data[f"{sname}_norm_v"]).view(hs, ws).cpu().numpy()
            d_n2 = _n2_apply(d_n, bank_data[f"{sname}_sorted_tr"], bank_data[f"{sname}_n2_sc"])
            map_448 += 0.25 * cv2.resize(d_n2, (448, 448), interpolation=cv2.INTER_LINEAR)
        nn_and_map_ms = (time.perf_counter() - tn0) * 1000.0

        score = topk_mean_score(map_448, 2008)
        tau = self.thresholds[product]
        decision = "anomaly" if score > tau else "normal"
        native_map = cv2.resize(map_448, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR).astype(np.float32)

        return {
            "product": product,
            "detector_id": self.detector_id,
            "score": float(score),
            "threshold": float(tau),
            "decision": decision,
            "map_448": map_448,
            "native_map": native_map,
            "native_shape": (orig_h, orig_w),
            "provenance": {
                "bank_path": bank_data["bank_path"],
                "bank_sha256": bank_data["bank_sha256"],
                "resnet_sha256": EXPECTED_RESNET_SHA256,
                "dino_sha256": EXPECTED_DINO_SHA256,
            },
            "timings_ms": {
                "bank_load": round(bank_load_ms, 2),
                "backbone": round(backbone_ms, 2),
                "nn_and_map": round(nn_and_map_ms, 2),
            },
        }


def run_phase9a_calibration_and_profile(root: Path) -> dict[str, Any]:
    docs_9a = root / "docs/phase9a"
    docs_9a.mkdir(parents=True, exist_ok=True)
    ad1_dir = root / "mvtec_anomaly_detection"
    p1 = json.loads((root / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    by_sid = {str(s["sample_id"]): s for s in p1["samples"]}

    adapter = S058Adapter(root=root, max_resident_products=2)
    calib_replay: dict[str, Any] = {}
    blocked_products: list[str] = []

    for cat in ELIGIBLE_14:
        try:
            bp = adapter.bank_path_for(cat)
            if not bp.exists():
                raise FileNotFoundError(f"Missing FP32 bank/N2 artifact: {bp}")
            with np.load(bp, allow_pickle=False) as z:
                exp_sids = [str(x) for x in z["exp_sids"]]
                hist_sc = z["exp_sc"].astype(np.float64)
            tau = adapter.thresholds[cat]
            diffs = []
            mismatches = 0
            for sid, hsc in zip(exp_sids, hist_sc):
                res = adapter.predict(cat, ad1_dir / by_sid[sid]["image_path"])
                diffs.append(abs(res["score"] - float(hsc)))
                if (res["decision"] == "anomaly") != (float(hsc) > tau):
                    mismatches += 1
            max_diff = float(max(diffs))
            calib_replay[cat] = {
                "status": "PASS" if (mismatches == 0 and max_diff <= 1e-5) else "FAIL",
                "n_calib": len(exp_sids),
                "max_abs_score_diff": max_diff,
                "decision_mismatches": mismatches,
            }
        except FileNotFoundError as exc:
            blocked_products.append(cat)
            calib_replay[cat] = {"status": "BLOCKED_MISSING_ARTIFACT", "reason": str(exc)}

    # Profile bottle (cold/warm/switch) using training normals only
    bottle_sids = json.loads((root / "docs/phase8v/calibration_splits.json").read_text(encoding="utf-8"))["bottle"]["exp_sids"][:15]
    carpet_sid = json.loads((root / "docs/phase8v/calibration_splits.json").read_text(encoding="utf-8"))["carpet"]["exp_sids"][0]
    adapter._bank_cache.clear()
    t_first0 = time.perf_counter()
    _ = adapter.predict("bottle", ad1_dir / by_sid[bottle_sids[0]]["image_path"])
    first_pred_ms = (time.perf_counter() - t_first0) * 1000.0

    warm_totals, warm_bb, warm_nn = [], [], []
    for sid in bottle_sids[1:]:
        tw0 = time.perf_counter()
        out = adapter.predict("bottle", ad1_dir / by_sid[sid]["image_path"])
        warm_totals.append((time.perf_counter() - tw0) * 1000.0)
        warm_bb.append(out["timings_ms"]["backbone"])
        warm_nn.append(out["timings_ms"]["nn_and_map"])

    tsw0 = time.perf_counter()
    sw_out = adapter.predict("carpet", ad1_dir / by_sid[carpet_sid]["image_path"])
    switch_ms = (time.perf_counter() - tsw0) * 1000.0

    profile = {
        "cold_start_backbone_sec": adapter.cold_start_sec,
        "first_prediction_bottle_ms": round(first_pred_ms, 2),
        "warmed_bottle_p50_ms": round(float(np.percentile(warm_totals, 50)), 2),
        "warmed_bottle_p95_ms": round(float(np.percentile(warm_totals, 95)), 2),
        "warmed_backbone_p50_ms": round(float(np.percentile(warm_bb, 50)), 2),
        "warmed_nn_and_map_p50_ms": round(float(np.percentile(warm_nn, 50)), 2),
        "product_switch_carpet_ms": round(switch_ms, 2),
        "product_switch_bank_load_ms": sw_out["timings_ms"]["bank_load"],
        "peak_vram_mb": round(torch.cuda.max_memory_allocated(adapter.device) / (1024 ** 2) if adapter.device.type == "cuda" else 0.0, 2),
        "peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2), 3),
    }

    (docs_9a / "calibration_replay.json").write_text(json.dumps(calib_replay, indent=2) + "\n", encoding="utf-8")
    (docs_9a / "latency_profile.json").write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    return {"calib_replay": calib_replay, "blocked_products": blocked_products, "profile": profile}


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 9A standalone S0_58 CLI & parity")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--calib-replay-and-profile", action="store_true")
    parser.add_argument("--product", type=str)
    parser.add_argument("--image", type=Path)
    args = parser.parse_args()
    if args.calib_replay_and_profile:
        print(json.dumps(run_phase9a_calibration_and_profile(args.root.resolve()), indent=2))
    elif args.product and args.image:
        adapter = S058Adapter(root=args.root.resolve())
        res = adapter.predict(args.product, args.image)
        res.pop("map_448"); res.pop("native_map")
        print(json.dumps(res, indent=2))
    else:
        raise SystemExit("Specify --calib-replay-and-profile or --product & --image")


if __name__ == "__main__":
    main()

