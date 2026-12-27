"""Phase 3F.2B Section 3 (Resumed): Verify 3-run parity, calibrate remaining 4 runs, produce 7-run inventory."""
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
from model.stage2.phase3f2_prepare import assert_ad2_normal_only_manifest

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
AD2_ROOT = ROOT_DIR / "mvtec_ad_2"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    docs_dir = ROOT_DIR / "docs/phase3f2b"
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

    # 1. Pre-calibration artifact hashes
    bank_inv = json.loads((docs_dir / "p0_bank_inventory.json").read_text(encoding="utf-8"))
    pre_bank_shas = {b["category"]: _sha256_file(ROOT_DIR / f"runs/phase3f2b/banks/{b['category']}_bank.pt") for b in bank_inv["banks"]}
    for b in bank_inv["banks"]:
        assert pre_bank_shas[b["category"]] == b["file_sha256"]

    decoder_runs = [
        ("A3_FIXED_FUSION_seed42", "A3_FIXED_FUSION", 42),
        ("A0_CNN_ONLY_seed42", "A0_CNN_ONLY", 42),
        ("A3_FIXED_FUSION_seed123", "A3_FIXED_FUSION", 123),
        ("A0_CNN_ONLY_seed123", "A0_CNN_ONLY", 123),
        ("A3_FIXED_FUSION_seed456", "A3_FIXED_FUSION", 456),
        ("A0_CNN_ONLY_seed456", "A0_CNN_ONLY", 456),
    ]
    pre_ckpt_shas = {
        rk: _sha256_file(ROOT_DIR / f"runs/phase3f2b/matrix/{rk}/checkpoints/last.pt")
        for rk, _, _ in decoder_runs
    }

    # 2. Load existing 3-run archived calibration scores & verify exact threshold parity
    prev_scores = json.loads((docs_dir / "calibration_scores_completed.json").read_text(encoding="utf-8"))
    prev_csv = list(csv.DictReader((docs_dir / "calibration_summary_completed.csv").open()))
    for mname in ["P0_PATCH_NN", "A3_FIXED_FUSION_seed42", "A0_CNN_ONLY_seed42"]:
        by_cat = prev_scores[mname]
        all_ids = [r["sample_id"] for cat in categories for r in by_cat[cat]]
        assert len(all_ids) == 302 and len(set(all_ids)) == 302
        all_vals = np.asarray([r["score"] for cat in categories for r in by_cat[cat]], dtype=np.float64)
        g_thr = float(np.quantile(all_vals, 0.95))
        for cat in categories:
            c_vals = np.asarray([r["score"] for r in by_cat[cat]], dtype=np.float64)
            c_thr = float(np.quantile(c_vals, 0.95))
            ref_r = next(r for r in prev_csv if r["model"] == mname and r["category"] == cat)
            assert abs(c_thr - float(ref_r["percat_thr"])) < 1e-12
            assert abs(g_thr - float(ref_r["global_thr"])) < 1e-12
    print("Verified exact calibration threshold parity for P0, A3_seed42, A0_seed42.")

    # 3. Calibrate remaining 4 runs (seeds 123 and 456)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tf = PairedTransform(profile="test", image_size=224)
    all_scores = dict(prev_scores)

    for rk, arch, seed in decoder_runs[2:]:
        ckpt_path = ROOT_DIR / f"runs/phase3f2b/matrix/{rk}/checkpoints/last.pt"
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        assert int(ckpt["successful_updates"]) == 4275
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
        all_scores[rk] = m_scores
        del m
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 4. Verify post-calibration immutability
    for cat, sha in pre_bank_shas.items():
        assert _sha256_file(ROOT_DIR / f"runs/phase3f2b/banks/{cat}_bank.pt") == sha
    for rk, sha in pre_ckpt_shas.items():
        assert _sha256_file(ROOT_DIR / f"runs/phase3f2b/matrix/{rk}/checkpoints/last.pt") == sha
    print("Verified zero mutation of all 8 banks and 6 checkpoints during calibration.")

    # 5. Build complete 7-run calibration summary & final inventory
    summary_rows: List[Dict[str, Any]] = []
    thresholds_map: Dict[str, Any] = {}
    for mname in ["P0_PATCH_NN"] + [rk for rk, _, _ in decoder_runs]:
        by_cat = all_scores[mname]
        all_vals = np.asarray([r["score"] for cat in categories for r in by_cat[cat]], dtype=np.float64)
        g_thr = float(np.quantile(all_vals, 0.95))
        g_fp = int((all_vals >= g_thr).sum())
        thresholds_map[mname] = {"global_thr": g_thr, "global_fp": g_fp, "global_fpr": round(g_fp / 302.0, 6), "per_category": {}}
        for cat in categories:
            c_vals = np.asarray([r["score"] for r in by_cat[cat]], dtype=np.float64)
            c_thr = float(np.quantile(c_vals, 0.95))
            c_fp = int((c_vals >= c_thr).sum())
            thresholds_map[mname]["per_category"][cat] = {"thr": c_thr, "fp": c_fp, "n": len(c_vals), "emp_fpr": round(c_fp / len(c_vals), 6)}
            summary_rows.append({
                "model": mname, "category": cat, "calib_n": len(c_vals),
                "percat_thr": c_thr, "percat_fp": c_fp, "percat_emp_fpr": round(c_fp / len(c_vals), 4),
                "global_thr": g_thr, "global_pooled_fp": g_fp, "global_pooled_fpr": round(g_fp / 302.0, 4),
                "ties_at_thr": int((c_vals == c_thr).sum()),
            })

    (docs_dir / "calibration_scores_all7.json").write_text(json.dumps(all_scores, indent=2), encoding="utf-8")
    with (docs_dir / "calibration_summary_all7.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    inv_7 = {
        "p0_banks": bank_inv,
        "decoders": [
            {
                "run_key": rk, "arch": arch, "seed": seed,
                "last_pt_path": f"runs/phase3f2b/matrix/{rk}/checkpoints/last.pt",
                "last_pt_sha256": pre_ckpt_shas[rk],
                "done": json.loads((ROOT_DIR / f"runs/phase3f2b/matrix/{rk}/done.json").read_text(encoding="utf-8")),
                "input_fingerprints_present": (ROOT_DIR / f"runs/phase3f2b/matrix/{rk}/input_fingerprints.json").is_file(),
            }
            for rk, arch, seed in decoder_runs
        ],
        "thresholds": thresholds_map,
    }
    (docs_dir / "final_7run_inventory.json").write_text(json.dumps(inv_7, indent=2), encoding="utf-8")
    print("Saved 7-run calibration & inventory.")


if __name__ == "__main__":
    main()

