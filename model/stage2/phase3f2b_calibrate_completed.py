"""Phase 3F.2B Section 4: Calibrate completed AD2 runs (P0, A3_s42, A0_s42) on 302 calib_nominal only."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from PIL import Image

from model.data.transforms import PairedTransform
from model.stage2 import build_stage2_variant
from model.stage2.patch_nn import PatchNNDetector, load_category_bank
from model.stage2.phase3f2_prepare import assert_ad2_normal_only_manifest

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
AD2_ROOT = ROOT_DIR / "mvtec_ad_2"


def main() -> None:
    docs_dir = ROOT_DIR / "docs/phase3f2b"
    docs_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT_DIR / "docs/phase3f2a/ad2_normal_manifest.json").read_text(encoding="utf-8"))
    assert_ad2_normal_only_manifest(manifest)

    cal_by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    cat_id_map: Dict[str, int] = {}
    for s in manifest["samples"]:
        cat_id_map[s["category"]] = int(s["category_id"])
        if s["experimental_split"] == "ad2_calib_nominal":
            cal_by_cat[s["category"]].append(s)
    categories = sorted(cat_id_map.keys())
    assert sum(len(v) for v in cal_by_cat.values()) == 302

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tf = PairedTransform(profile="test", image_size=224)

    all_scores: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    summary_rows: List[Dict[str, Any]] = []

    # 1. P0_PATCH_NN
    det = PatchNNDetector(pretrained=True).to(device)
    det.eval()
    p0_scores: Dict[str, List[Dict[str, Any]]] = {}
    for cat in categories:
        bank = load_category_bank(ROOT_DIR / f"runs/phase3f2b/banks/{cat}_bank.pt", map_location="cpu")["bank_tensor"].to(device)
        recs = sorted(cal_by_cat[cat], key=lambda x: str(x["sample_id"]))
        cat_recs = []
        for start in range(0, len(recs), 8):
            br = recs[start : start + 8]
            imgs = torch.stack([tf(Image.open(AD2_ROOT / r["image_path"]).convert("RGB"), None)[0] for r in br], dim=0).to(device)
            sc = det.predict_with_bank(imgs, bank, bank_chunk_size=4096)["anomaly_score"].cpu().tolist()
            for r, v in zip(br, sc):
                cat_recs.append({"sample_id": r["sample_id"], "score": float(v)})
        p0_scores[cat] = cat_recs
        del bank
        if device.type == "cuda":
            torch.cuda.empty_cache()
    del det
    all_scores["P0_PATCH_NN"] = p0_scores

    # 2. A3_FIXED_FUSION_seed42 & A0_CNN_ONLY_seed42
    for run_key, arch in [("A3_FIXED_FUSION_seed42", "A3_FIXED_FUSION"), ("A0_CNN_ONLY_seed42", "A0_CNN_ONLY")]:
        ckpt = torch.load(ROOT_DIR / f"runs/phase3f2b/matrix/{run_key}/checkpoints/last.pt", map_location=device, weights_only=False)
        m = build_stage2_variant(arch, category_id_map=cat_id_map, emb_dim=32, pretrained_backbones=True).to(device)
        m.load_state_dict(ckpt["model_state_dict"], strict=True)
        m.eval()
        m_scores: Dict[str, List[Dict[str, Any]]] = {}
        with torch.no_grad():
            for cat in categories:
                recs = sorted(cal_by_cat[cat], key=lambda x: str(x["sample_id"]))
                cat_recs = []
                for start in range(0, len(recs), 8):
                    br = recs[start : start + 8]
                    imgs = torch.stack([tf(Image.open(AD2_ROOT / r["image_path"]).convert("RGB"), None)[0] for r in br], dim=0).to(device)
                    cids = torch.full((len(br),), cat_id_map[cat], dtype=torch.long, device=device)
                    sc = m(imgs, category_ids=cids)["anomaly_score"].cpu().tolist()
                    for r, v in zip(br, sc):
                        cat_recs.append({"sample_id": r["sample_id"], "score": float(v)})
                m_scores[cat] = cat_recs
        all_scores[run_key] = m_scores
        del m
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Compute & verify thresholds from archived scores
    for mname, by_cat in all_scores.items():
        all_vals = np.asarray([r["score"] for cat in categories for r in by_cat[cat]], dtype=np.float64)
        g_thr = float(np.quantile(all_vals, 0.95))
        g_fp = int((all_vals >= g_thr).sum())
        for cat in categories:
            c_vals = np.asarray([r["score"] for r in by_cat[cat]], dtype=np.float64)
            c_thr = float(np.quantile(c_vals, 0.95))
            c_fp = int((c_vals >= c_thr).sum())
            summary_rows.append({
                "model": mname, "category": cat, "calib_n": len(c_vals),
                "percat_thr": c_thr, "percat_fp": c_fp, "percat_emp_fpr": round(c_fp / len(c_vals), 4),
                "global_thr": g_thr, "global_pooled_fp": g_fp, "global_pooled_fpr": round(g_fp / 302.0, 4),
                "ties_at_thr": int((c_vals == c_thr).sum()),
            })

    (docs_dir / "calibration_scores_completed.json").write_text(json.dumps(all_scores, indent=2), encoding="utf-8")
    with (docs_dir / "calibration_summary_completed.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    print("Calibration complete for P0_PATCH_NN, A3_FIXED_FUSION_seed42, A0_CNN_ONLY_seed42.")


if __name__ == "__main__":
    main()

