"""Phase 8K Step B1 Isolated Prediction Worker (Preflight + Sealed Test Inference).

Strictly isolated: receives ONLY opaque IDs, product identity, staged image
paths, Step A banks/N2/heads, and frozen thresholds. Zero access to 1cls.csv,
VisA_20220922.tar, private_test_key.json, or ground-truth masks/labels.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import resource
import shutil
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
    CATEGORIES,
    MAX_RSS_HARD_STOP_BYTES,
    MIN_MEM_AVAILABLE_BYTES,
    _extract_image_scales,
    _min_sq_dist_excluding,
    assemble_448,
    n2_apply,
    s1_score,
    sha256_file,
    shuffle_alpha_deterministic,
    split_conformal_c1,
    split_conformal_pval_preds,
)

MIN_FREE_DISK_BYTES = 15 * (1024 ** 3)


def check_resources() -> dict[str, int]:
    rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    mem_avail_bytes = 0
    with open("/proc/meminfo", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                mem_avail_bytes = int(line.split()[1]) * 1024
                break
    disk_free_bytes = shutil.disk_usage(".").free
    if rss_bytes > MAX_RSS_HARD_STOP_BYTES:
        raise MemoryError(f"RSS {rss_bytes} exceeds 8 GiB hard stop")
    if mem_avail_bytes > 0 and mem_avail_bytes < MIN_MEM_AVAILABLE_BYTES:
        raise MemoryError(f"MemAvailable {mem_avail_bytes} below 6 GiB minimum")
    if disk_free_bytes < MIN_FREE_DISK_BYTES:
        raise RuntimeError(f"Free disk {disk_free_bytes} below 15 GiB minimum")
    return {
        "rss_bytes": rss_bytes,
        "mem_avail_bytes": mem_avail_bytes,
        "disk_free_bytes": disk_free_bytes,
    }


def predict_category_records(
    cat: str,
    records: list[dict[str, Any]],
    id_field: str,
    path_field: str,
    cache_dir: Path,
    thresholds_by_arm: dict[str, Any],
    prod_alpha: float,
    gate: Scale0SpatialGate,
    cnn_s0: CNNBackbone,
    dino: MultiBlockDINOv2,
    device: torch.device,
    out_dir: Path | None = None,
    banks_dir: Path | None = None,
) -> dict[str, Any]:
    """Run identical branch computations once per image and produce all 4 arms."""
    t0 = time.perf_counter()
    cat_cache = cache_dir / cat
    if banks_dir is not None:
        bank_path = banks_dir / cat / "banks_fp32.npz"
    else:
        bank_path = cat_cache / "banks.npz"
    banks_npz = np.load(bank_path, allow_pickle=False)
    n2_npz = np.load(cat_cache / "n2_params.npz", allow_pickle=False)

    scale_specs = [
        ("s0_cnn", (112, 112)),
        ("s0_b3", (112, 112)),
        ("s1_b6", (56, 56)),
        ("s2_b11", (28, 28)),
        ("s3_b9", (14, 14)),
    ]
    banks_gpu = {
        sname: torch.from_numpy(banks_npz[f"{sname}_bank"].astype(np.float32)).to(device)
        for sname, _ in scale_specs
    }
    bank_src = {sname: banks_npz[f"{sname}_src"] for sname, _ in scale_specs}
    n2_sorted = {sname: n2_npz[f"{sname}_sorted"] for sname, _ in scale_specs}
    n2_scale = {sname: float(n2_npz[f"{sname}_scale"][0]) for sname, _ in scale_specs}

    tf448 = PairedTransform(profile="test", image_size=448)
    n_imgs = len(records)
    ids = [str(r[id_field]) for r in records]
    if len(set(ids)) != n_imgs:
        raise ValueError(f"Duplicate sample IDs in category {cat}")

    scores: dict[str, list[float]] = {arm: [] for arm in ARMS}
    decisions: dict[str, list[int]] = {arm: [] for arm in ARMS}
    maps_448: dict[str, np.ndarray] | None = None
    if out_dir is not None:
        maps_448 = {arm: np.empty((n_imgs, 448, 448), dtype=np.float32) for arm in ARMS}

    gate.eval()
    with torch.no_grad():
        for i, rec in enumerate(records):
            sid = str(rec[id_field])
            img_pil = Image.open(rec[path_field]).convert("RGB")
            img_t = tf448(img_pil, None)[0].unsqueeze(0).to(device)
            feats = _extract_image_scales(img_t, cnn_s0, dino)

            n2_maps: dict[str, np.ndarray] = {}
            for sname, hw in scale_specs:
                d = _min_sq_dist_excluding(feats[sname], banks_gpu[sname], bank_src[sname], None)
                n2_maps[sname] = n2_apply(d.reshape(hw), n2_sorted[sname], n2_scale[sname])

            c0 = n2_maps["s0_cnn"]
            d0 = n2_maps["s0_b3"]
            s1 = n2_maps["s1_b6"]
            s2 = n2_maps["s2_b11"]
            s3 = n2_maps["s3_b9"]

            # Gate forward (shared for ADAPTIVE_SPATIAL and ADAPTIVE_SHUFFLED)
            t_c0 = torch.from_numpy(c0).unsqueeze(0).to(device)
            t_d0 = torch.from_numpy(d0).unsqueeze(0).to(device)
            t_s1 = torch.from_numpy(s1).unsqueeze(0).to(device)
            t_s2 = torch.from_numpy(s2).unsqueeze(0).to(device)
            t_s3 = torch.from_numpy(s3).unsqueeze(0).to(device)
            a_sp = gate(t_c0, t_d0, t_s1, t_s2, t_s3)[0].detach().cpu().numpy()
            a_sh = shuffle_alpha_deterministic(a_sp, sid)

            arm_s0 = {
                "G3_J3": c0,
                "LEARNED_PRODUCT": prod_alpha * c0 + (1.0 - prod_alpha) * d0,
                "ADAPTIVE_SPATIAL": a_sp * c0 + (1.0 - a_sp) * d0,
                "ADAPTIVE_SHUFFLED": a_sh * c0 + (1.0 - a_sh) * d0,
            }
            for arm in ARMS:
                m448 = assemble_448(arm_s0[arm], s1, s2, s3)
                if not np.isfinite(m448).all():
                    raise ValueError(f"Nonfinite map for {cat}/{arm}/{sid}")
                sc = s1_score(m448)
                if not np.isfinite(sc):
                    raise ValueError(f"Nonfinite score for {cat}/{arm}/{sid}")
                tau = float(thresholds_by_arm[arm][cat]["tau"])
                dec = int(sc > tau)
                scores[arm].append(sc)
                decisions[arm].append(dec)
                if maps_448 is not None:
                    maps_448[arm][i] = m448

    banks_npz.close()
    n2_npz.close()
    del banks_gpu
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    shard_info: dict[str, Any] = {}
    if out_dir is not None and maps_448 is not None:
        for arm in ARMS:
            arm_dir = out_dir / arm
            arm_dir.mkdir(parents=True, exist_ok=True)
            npz_path = arm_dir / f"{cat}_maps.npz"
            tmp_npz = arm_dir / f".{cat}_maps.tmp.npz"
            np.savez_compressed(
                tmp_npz,
                sample_ids=np.array(ids),
                maps_448=maps_448[arm],
                scores=np.array(scores[arm], dtype=np.float64),
                decisions=np.array(decisions[arm], dtype=np.int32),
            )
            os.replace(tmp_npz, npz_path)
            meta_path = arm_dir / f"{cat}_meta.json"
            meta_payload = {
                "arm": arm,
                "category": cat,
                "n_images": n_imgs,
                "sample_ids": ids,
                "scores": scores[arm],
                "decisions": decisions[arm],
                "npz_path": str(npz_path),
                "npz_sha256": sha256_file(npz_path),
            }
            meta_path.write_text(json.dumps(meta_payload, indent=2) + "\n", encoding="utf-8")
            shard_info[arm] = {
                "npz_path": str(npz_path),
                "npz_sha256": meta_payload["npz_sha256"],
                "meta_path": str(meta_path),
                "meta_sha256": sha256_file(meta_path),
                "n_images": n_imgs,
            }

    res = check_resources()
    return {
        "category": cat,
        "n_images": n_imgs,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "rss_bytes": res["rss_bytes"],
        "mem_avail_bytes": res["mem_avail_bytes"],
        "disk_free_bytes": res["disk_free_bytes"],
        "sample_ids": ids,
        "scores": scores,
        "decisions": decisions,
        "shards": shard_info,
    }


def run_preflight_calib(root: Path, tol: float = 1e-5, banks_dir: Path | None = None) -> dict[str, Any]:
    manifest = json.loads((root / "runs/phase8k/train_normals_manifest.json").read_text(encoding="utf-8"))
    th_lock = json.loads((root / "docs/phase8k/step_a_thresholds_lock.json").read_text(encoding="utf-8"))
    cache_dir = root / "runs/phase8k/step_a_cache"
    ckpt = torch.load(th_lock["head_ckpt_path"], map_location="cpu", weights_only=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cnn_s0 = CNNBackbone("resnet50", pretrained=True, out_indices=(1,)).to(device).eval()
    dino = MultiBlockDINOv2().to(device).eval()
    gate = Scale0SpatialGate().to(device)
    gate.load_state_dict(ckpt["gate_state_dict"])
    gate.eval()

    by_cat: dict[str, list[dict[str, Any]]] = {c: [] for c in CATEGORIES}
    for r in manifest["records"]:
        if r["split_role"] == "calib_nominal":
            by_cat[r["category"]].append(r)

    rows: list[dict[str, Any]] = []
    max_abs_diff = 0.0
    total_mismatches = 0
    for cat in CATEGORIES:
        recs = sorted(by_cat[cat], key=lambda r: r["sample_id"])
        out = predict_category_records(
            cat=cat,
            records=recs,
            id_field="sample_id",
            path_field="image_path",
            cache_dir=cache_dir,
            thresholds_by_arm=th_lock["thresholds"],
            prod_alpha=float(ckpt["prod_alphas"][cat]),
            gate=gate,
            cnn_s0=cnn_s0,
            dino=dino,
            device=device,
            out_dir=None,
            banks_dir=banks_dir,
        )
        for arm in ARMS:
            exp_info = th_lock["thresholds"][arm][cat]
            exp_ids = exp_info["calib_sample_ids"]
            assert out["sample_ids"] == exp_ids, f"ID order mismatch {cat}/{arm}"
            exp_sc = np.array(exp_info["calib_scores"], dtype=np.float64)
            got_sc = np.array(out["scores"][arm], dtype=np.float64)
            diff = float(np.max(np.abs(got_sc - exp_sc)))
            max_abs_diff = max(max_abs_diff, diff)

            tau, k = split_conformal_c1(got_sc, alpha=0.05)
            p_dec = split_conformal_pval_preds(got_sc, got_sc, alpha=0.05)
            got_dec = np.array(out["decisions"][arm], dtype=np.int32)
            exp_dec = (exp_sc > float(exp_info["tau"])).astype(np.int32)
            mismatches = int((got_dec != exp_dec).sum())
            total_mismatches += mismatches
            exceedances = int(got_dec.sum())

            if diff > tol or mismatches > 0 or k != 57 or exceedances != 2 or not np.array_equal(p_dec, got_dec):
                raise RuntimeError(
                    f"Preflight failed on {cat}/{arm}: max_diff={diff}, mismatches={mismatches}, k={k}, exc={exceedances}"
                )
            rows.append({
                "category": cat,
                "arm": arm,
                "n_calib": len(got_sc),
                "max_abs_score_diff": diff,
                "tau_step_a": float(exp_info["tau"]),
                "tau_replay": float(tau),
                "k": k,
                "exceedances": exceedances,
                "decision_mismatches": mismatches,
            })
        print(f"[PREFLIGHT] {cat}: 4/4 arms verified (59/59 each)", flush=True)

    payload = {
        "total_scores_verified": len(rows) * 59,
        "tolerance": tol,
        "max_abs_score_diff": max_abs_diff,
        "total_decision_mismatches": total_mismatches,
        "all_passed": True,
        "rows": rows,
    }
    (root / "docs/phase8k/preflight_calib_replay.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    return payload


def run_predict_test(root: Path, banks_dir: Path | None = None) -> dict[str, Any]:
    staged = json.loads((root / "runs/phase8k/step_b_staged/staged_test_manifest.json").read_text(encoding="utf-8"))
    th_lock = json.loads((root / "docs/phase8k/step_a_thresholds_lock.json").read_text(encoding="utf-8"))
    cache_dir = root / "runs/phase8k/step_a_cache"
    out_dir = root / "runs/phase8k/step_b_predictions"
    ckpt = torch.load(th_lock["head_ckpt_path"], map_location="cpu", weights_only=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cnn_s0 = CNNBackbone("resnet50", pretrained=True, out_indices=(1,)).to(device).eval()
    dino = MultiBlockDINOv2().to(device).eval()
    gate = Scale0SpatialGate().to(device)
    gate.load_state_dict(ckpt["gate_state_dict"])
    gate.eval()

    by_cat: dict[str, list[dict[str, Any]]] = {c: [] for c in CATEGORIES}
    for r in staged["records"]:
        by_cat[r["category"]].append(r)

    shard_records: dict[str, dict[str, Any]] = {arm: {} for arm in ARMS}
    for cat in CATEGORIES:
        recs = sorted(by_cat[cat], key=lambda r: r["opaque_id"])
        # Resume support: skip only if all 4 arm shards exist and verify cleanly
        all_valid = True
        cat_shards: dict[str, Any] = {}
        for arm in ARMS:
            meta_p = out_dir / arm / f"{cat}_meta.json"
            npz_p = out_dir / arm / f"{cat}_maps.npz"
            if not (meta_p.exists() and npz_p.exists()):
                all_valid = False
                break
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            if (
                meta.get("npz_sha256") != sha256_file(npz_p)
                or meta.get("n_images") != len(recs)
                or meta.get("sample_ids") != [r["opaque_id"] for r in recs]
            ):
                all_valid = False
                break
            cat_shards[arm] = {
                "npz_path": str(npz_p),
                "npz_sha256": meta["npz_sha256"],
                "meta_path": str(meta_p),
                "meta_sha256": sha256_file(meta_p),
                "n_images": len(recs),
            }
        if all_valid:
            for arm in ARMS:
                shard_records[arm][cat] = cat_shards[arm]
            print(f"[PREDICT] {cat}: resumed verified shards ({len(recs)} images)", flush=True)
            continue

        check_resources()
        out = predict_category_records(
            cat=cat,
            records=recs,
            id_field="opaque_id",
            path_field="staged_image_path",
            cache_dir=cache_dir,
            thresholds_by_arm=th_lock["thresholds"],
            prod_alpha=float(ckpt["prod_alphas"][cat]),
            gate=gate,
            cnn_s0=cnn_s0,
            dino=dino,
            device=device,
            out_dir=out_dir,
            banks_dir=banks_dir,
        )
        for arm in ARMS:
            shard_records[arm][cat] = out["shards"][arm]
        print(
            f"[PREDICT] {cat}: done ({out['n_images']} imgs, {out['elapsed_sec']}s, "
            f"RSS={out['rss_bytes'] / (1024**3):.2f} GiB)",
            flush=True,
        )

    # Verify seal completeness: 2,162 unique IDs per arm, 8,648 total
    total_outcomes = 0
    for arm in ARMS:
        seen_ids: set[str] = set()
        for cat in CATEGORIES:
            meta = json.loads(Path(shard_records[arm][cat]["meta_path"]).read_text(encoding="utf-8"))
            seen_ids.update(meta["sample_ids"])
            total_outcomes += len(meta["sample_ids"])
        if len(seen_ids) != 2162:
            raise RuntimeError(f"Arm {arm} has {len(seen_ids)} unique IDs, expected 2162")
    if total_outcomes != 8648:
        raise RuntimeError(f"Total outcomes {total_outcomes} != 8648")

    # Verify Step A artifacts unchanged
    step_a_checks = {
        "v2_protocol_sha256": sha256_file(root / "docs/phase8k/phase8k_visa_protocol_v2.yaml"),
        "head_ckpt_sha256": sha256_file(Path(th_lock["head_ckpt_path"])),
        "step_a_thresholds_lock_sha256": sha256_file(root / "docs/phase8k/step_a_thresholds_lock.json"),
    }
    if step_a_checks["head_ckpt_sha256"] != th_lock["head_ckpt_sha256"]:
        raise RuntimeError("Step A head checkpoint hash changed!")

    seal = {
        "sealed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "unique_ids_per_arm": 2162,
        "total_arm_image_outcomes": total_outcomes,
        "step_a_integrity": step_a_checks,
        "shards": shard_records,
    }
    seal_path = root / "docs/phase8k/step_b_prediction_seal.json"
    seal_path.write_text(json.dumps(seal, indent=2) + "\n", encoding="utf-8")
    return {"sealed": True, "total_outcomes": total_outcomes, "seal_path": str(seal_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8K Step B1 isolated prediction worker")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--preflight-calib", action="store_true")
    parser.add_argument("--predict-test", action="store_true")
    parser.add_argument("--banks-dir", type=Path, default=None)
    args = parser.parse_args()
    root = args.root.resolve()
    banks_dir = (args.banks_dir if args.banks_dir.is_absolute() else (root / args.banks_dir)) if args.banks_dir else None
    if args.preflight_calib:
        res = run_preflight_calib(root, banks_dir=banks_dir)
        print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=2))
    if args.predict_test:
        res = run_predict_test(root, banks_dir=banks_dir)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

