"""Phase 8K Step A.1 — FP32 Bank Recovery and Calibration Replay.

Strictly isolated from VisA_20220922.tar and 1cls.csv: reads ONLY
runs/phase8k/train_normals_manifest.json (rebuilt_fit for banks, calib_nominal
for replay), archived step_a_cache/{cat}/ (n2_params, calib_maps, FP16 banks
for src/round-trip verification), option_b_heads.pt, and step_a_thresholds_lock.json.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch

from model.backbones.cnn_backbone import CNNBackbone
from model.data.transforms import PairedTransform
from model.stage2.phase8g_extract import MultiBlockDINOv2
from model.stage2.phase8h_train_and_eval import Scale0SpatialGate
from model.stage2.phase8k_fit_step_a import (
    ARMS,
    BANK_BUDGET,
    CATEGORIES,
    _extract_image_scales,
    _min_sq_dist_excluding,
    _sample_bank_indices,
    n2_apply,
    sha256_file,
    split_conformal_c1,
    split_conformal_pval_preds,
)
from model.stage2.phase8k_predict_step_b import check_resources, predict_category_records


def verify_fp32_bank_against_fp16(fp32_path: Path, fp16_path: Path) -> None:
    """Reject wrong/mismatched banks by checking src_img and exact FP16 round-trip."""
    z32 = np.load(fp32_path, allow_pickle=False)
    z16 = np.load(fp16_path, allow_pickle=False)
    try:
        for sname in ["s0_cnn", "s0_b3", "s1_b6", "s2_b11", "s3_b9"]:
            b32 = z32[f"{sname}_bank"]
            b16 = z16[f"{sname}_bank"]
            if b32.dtype != np.float32:
                raise ValueError(f"{sname}_bank dtype {b32.dtype} != float32")
            if not np.isfinite(b32).all():
                raise ValueError(f"{sname}_bank contains nonfinite values")
            if not np.array_equal(z32[f"{sname}_src"], z16[f"{sname}_src"]):
                raise ValueError(f"{sname}_src mismatch against archived FP16 bank")
            if not np.array_equal(b32.astype(np.float16), b16):
                raise ValueError(f"{sname}_bank FP16 round-trip mismatch against archived FP16 bank")
    finally:
        z32.close()
        z16.close()


def recover_category_fp32_bank(
    cat: str,
    fit_recs: list[dict[str, Any]],
    calib_recs: list[dict[str, Any]],
    step_a_cache_dir: Path,
    fp32_banks_dir: Path,
    th_lock: dict[str, Any],
    prod_alpha: float,
    gate: Scale0SpatialGate,
    cnn_s0: CNNBackbone,
    dino: MultiBlockDINOv2,
    device: torch.device,
    tol: float = 1e-5,
) -> dict[str, Any]:
    check_resources()
    t0 = time.perf_counter()
    fit_recs = sorted(fit_recs, key=lambda r: r["sample_id"])
    calib_recs = sorted(calib_recs, key=lambda r: r["sample_id"])
    fit_ids = {r["sample_id"] for r in fit_recs}
    cal_ids = {r["sample_id"] for r in calib_recs}
    assert fit_ids.isdisjoint(cal_ids), f"Fit/calib overlap in {cat}"
    n_fit = len(fit_recs)

    scale_specs = [
        ("s0_cnn", (112, 112), 256),
        ("s0_b3", (112, 112), 384),
        ("s1_b6", (56, 56), 384),
        ("s2_b11", (28, 28), 384),
        ("s3_b9", (14, 14), 384),
    ]

    rng = np.random.Generator(np.random.PCG64(42))
    bank_plan: dict[str, dict[str, Any]] = {}
    banks_gpu: dict[str, torch.Tensor] = {}
    by_img_needed: dict[int, list[tuple[str, np.ndarray, np.ndarray]]] = {i: [] for i in range(n_fit)}

    fp16_path = step_a_cache_dir / cat / "banks.npz"
    z16 = np.load(fp16_path, allow_pickle=False)
    for sname, hw, dim in scale_specs:
        src_img, pos_idx = _sample_bank_indices(n_fit, hw, rng)
        if not np.array_equal(src_img.astype(np.int32), z16[f"{sname}_src"]):
            z16.close()
            raise RuntimeError(f"Sampling index mismatch for {cat}/{sname}")
        bank_plan[sname] = {"hw": hw, "dim": dim, "src_img": src_img, "pos_idx": pos_idx}
        banks_gpu[sname] = torch.empty((BANK_BUDGET, dim), dtype=torch.float32, device=device)
        for i in range(n_fit):
            locs = np.flatnonzero(src_img == i)
            if len(locs) > 0:
                by_img_needed[i].append((sname, locs, pos_idx[locs]))
    z16.close()

    tf448 = PairedTransform(profile="test", image_size=448)
    with torch.no_grad():
        for i, rec in enumerate(fit_recs):
            img_pil = Image.open(rec["image_path"]).convert("RGB")
            img_t = tf448(img_pil, None)[0].unsqueeze(0).to(device)
            feats = _extract_image_scales(img_t, cnn_s0, dino)
            for sname, locs, p_idx in by_img_needed[i]:
                locs_t = torch.from_numpy(locs).to(device)
                p_t = torch.from_numpy(p_idx).to(device)
                banks_gpu[sname][locs_t] = feats[sname][p_t]

    cat_out_dir = fp32_banks_dir / cat
    cat_out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = cat_out_dir / "banks_fp32.npz"
    tmp_path = cat_out_dir / ".banks_fp32.tmp.npz"
    save_dict: dict[str, Any] = {}
    for sname, _, _ in scale_specs:
        save_dict[f"{sname}_bank"] = banks_gpu[sname].detach().cpu().numpy().astype(np.float32)
        save_dict[f"{sname}_src"] = bank_plan[sname]["src_img"].astype(np.int32)
    np.savez_compressed(tmp_path, **save_dict)
    os.replace(tmp_path, fp32_path)

    # Verify FP16 round-trip parity & src parity
    verify_fp32_bank_against_fp16(fp32_path, fp16_path)

    # Compare N2-normalized calibration maps against archived calib_maps.npz
    n2_npz = np.load(step_a_cache_dir / cat / "n2_params.npz", allow_pickle=False)
    cal_npz = np.load(step_a_cache_dir / cat / "calib_maps.npz", allow_pickle=False)
    max_map_diff = 0.0
    worst_map_sid = ""
    with torch.no_grad():
        for i, rec in enumerate(calib_recs):
            assert str(cal_npz["sample_ids"][i]) == rec["sample_id"]
            img_pil = Image.open(rec["image_path"]).convert("RGB")
            img_t = tf448(img_pil, None)[0].unsqueeze(0).to(device)
            feats = _extract_image_scales(img_t, cnn_s0, dino)
            for sname, hw, _ in scale_specs:
                d = _min_sq_dist_excluding(feats[sname], banks_gpu[sname], bank_plan[sname]["src_img"], None)
                m = n2_apply(d.reshape(hw), n2_npz[f"{sname}_sorted"], float(n2_npz[f"{sname}_scale"][0]))
                diff = float(np.max(np.abs(m - cal_npz[sname][i])))
                if diff > max_map_diff:
                    max_map_diff = diff
                    worst_map_sid = rec["sample_id"]
    n2_npz.close()
    cal_npz.close()
    del banks_gpu
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Replay through exact Step B prediction path using banks_fp32.npz
    out = predict_category_records(
        cat=cat,
        records=calib_recs,
        id_field="sample_id",
        path_field="image_path",
        cache_dir=step_a_cache_dir,
        thresholds_by_arm=th_lock["thresholds"],
        prod_alpha=prod_alpha,
        gate=gate,
        cnn_s0=cnn_s0,
        dino=dino,
        device=device,
        out_dir=None,
        banks_dir=fp32_banks_dir,
    )

    arm_rows: list[dict[str, Any]] = []
    for arm in ARMS:
        exp_info = th_lock["thresholds"][arm][cat]
        assert out["sample_ids"] == exp_info["calib_sample_ids"]
        exp_sc = np.array(exp_info["calib_scores"], dtype=np.float64)
        got_sc = np.array(out["scores"][arm], dtype=np.float64)
        diffs = np.abs(got_sc - exp_sc)
        worst_idx = int(np.argmax(diffs))
        max_sc_diff = float(diffs[worst_idx])
        worst_sc_sid = out["sample_ids"][worst_idx]

        tau_rep, k_rep = split_conformal_c1(got_sc, alpha=0.05)
        tau_step_a = float(exp_info["tau"])
        p_dec = split_conformal_pval_preds(got_sc, got_sc, alpha=0.05)
        got_dec = np.array(out["decisions"][arm], dtype=np.int32)
        exp_dec = (exp_sc > tau_step_a).astype(np.int32)
        mismatches = int((got_dec != exp_dec).sum())
        exc = int(got_dec.sum())

        if max_sc_diff > tol or mismatches > 0 or k_rep != 57 or exc != 2 or not np.array_equal(p_dec, got_dec):
            raise RuntimeError(
                f"Step A.1 replay failed on {cat}/{arm}: max_sc_diff={max_sc_diff}, mismatches={mismatches}, k={k_rep}, exc={exc}"
            )
        arm_rows.append({
            "category": cat,
            "arm": arm,
            "n_calib": len(got_sc),
            "max_abs_score_diff": max_sc_diff,
            "worst_score_sample_id": worst_sc_sid,
            "tau_step_a": tau_step_a,
            "tau_replay": float(tau_rep),
            "tau_abs_diff": abs(float(tau_rep) - tau_step_a),
            "k": k_rep,
            "exceedances": exc,
            "decision_mismatches": mismatches,
        })

    res = check_resources()
    return {
        "category": cat,
        "n_fit": n_fit,
        "fp32_bank_path": str(fp32_path),
        "fp32_bank_sha256": sha256_file(fp32_path),
        "fp32_bank_bytes": fp32_path.stat().st_size,
        "fp16_roundtrip_exact": True,
        "max_abs_map_diff": max_map_diff,
        "worst_map_sample_id": worst_map_sid,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "rss_bytes": res["rss_bytes"],
        "mem_avail_bytes": res["mem_avail_bytes"],
        "arm_rows": arm_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8K Step A.1 FP32 bank recovery")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--cat", type=str, default=None, help="Recover single category (e.g. pcb1)")
    parser.add_argument("--all", action="store_true", help="Recover all 12 categories")
    args = parser.parse_args()
    root = args.root.resolve()

    manifest = json.loads((root / "runs/phase8k/train_normals_manifest.json").read_text(encoding="utf-8"))
    th_lock = json.loads((root / "docs/phase8k/step_a_thresholds_lock.json").read_text(encoding="utf-8"))
    ckpt = torch.load(th_lock["head_ckpt_path"], map_location="cpu", weights_only=True)
    step_a_cache_dir = root / "runs/phase8k/step_a_cache"
    fp32_banks_dir = root / "runs/phase8k/step_a1_fp32_banks"
    fp32_banks_dir.mkdir(parents=True, exist_ok=True)

    by_cat: dict[str, dict[str, list[dict[str, Any]]]] = {c: {"rebuilt_fit": [], "calib_nominal": []} for c in CATEGORIES}
    for r in manifest["records"]:
        by_cat[r["category"]][r["split_role"]].append(r)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cnn_s0 = CNNBackbone("resnet50", pretrained=True, out_indices=(1,)).to(device).eval()
    dino = MultiBlockDINOv2().to(device).eval()
    gate = Scale0SpatialGate().to(device)
    gate.load_state_dict(ckpt["gate_state_dict"])
    gate.eval()

    target_cats = [args.cat] if args.cat else (CATEGORIES if args.all else ["pcb1"])
    results: list[dict[str, Any]] = []
    for cat in target_cats:
        out = recover_category_fp32_bank(
            cat=cat,
            fit_recs=by_cat[cat]["rebuilt_fit"],
            calib_recs=by_cat[cat]["calib_nominal"],
            step_a_cache_dir=step_a_cache_dir,
            fp32_banks_dir=fp32_banks_dir,
            th_lock=th_lock,
            prod_alpha=float(ckpt["prod_alphas"][cat]),
            gate=gate,
            cnn_s0=cnn_s0,
            dino=dino,
            device=device,
        )
        results.append(out)
        print(
            f"[RECOVER] {cat}: map_diff={out['max_abs_map_diff']:.2e} "
            f"max_sc_diff={max(r['max_abs_score_diff'] for r in out['arm_rows']):.2e} "
            f"mismatches=0 RSS={out['rss_bytes']/(1024**3):.2f} GiB",
            flush=True,
        )

    out_path = root / "docs/phase8k" / ("step_a1_pcb1_check.json" if args.cat else "step_a1_recovery_results.json")
    out_path.write_text(json.dumps({"categories": results}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

