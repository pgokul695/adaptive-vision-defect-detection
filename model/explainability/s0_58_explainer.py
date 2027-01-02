"""Model-specific deterministic evidence & explanation module for frozen S0_58."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

TOPK = 2008
MAP_SIZE = 448
TOTAL_PIXELS = MAP_SIZE * MAP_SIZE

FORBIDDEN_INSPECTOR_TERMS = (
    "confidence",
    "defect probability",
    "probability of defect",
    "defect-free",
    "defect free",
    "image damaged",
    "percentage of the image",
)


def _format_score_pair(score: float, threshold: float) -> tuple[str, str]:
    """Format score and threshold so strict > never looks like equality."""
    for decimals in (4, 6, 8, 12):
        s_str = f"{score:.{decimals}f}"
        t_str = f"{threshold:.{decimals}f}"
        if score == threshold or s_str != t_str:
            return s_str, t_str
    return f"{score:.15g}", f"{threshold:.15g}"


def build_s0_58_explanation(
    product: str,
    raw_score: float,
    threshold: float,
    map_448: np.ndarray,
    orig_hw: tuple[int, int],
    artifact_sha256: str,
    detector_id: str = "S0_58_A448_G3",
) -> dict[str, Any]:
    """Build structured evidence, inspector text, and technical view from inference outputs only."""
    arr = np.asarray(map_448, dtype=np.float64)
    if arr.shape != (MAP_SIZE, MAP_SIZE):
        raise ValueError(f"Expected ({MAP_SIZE}, {MAP_SIZE}) map, got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite values in map_448")

    orig_h, orig_w = int(orig_hw[0]), int(orig_hw[1])
    if orig_h <= 0 or orig_w <= 0:
        raise ValueError(f"Invalid original dimensions: {orig_hw}")

    raw_score = float(raw_score)
    threshold = float(threshold)
    signed_margin = raw_score - threshold
    decision = "anomaly" if raw_score > threshold else "normal"

    # Exact top-k=2008 selection & tie detection
    flat = arr.ravel()
    order = np.argsort(flat, kind="mergesort")
    sel_idx = order[-TOPK:]
    sel_vals = flat[sel_idx]
    kth_val = float(sel_vals[0])
    n_gt_kth = int((flat > kth_val).sum())
    n_eq_kth = int((flat == kth_val).sum())
    needed_at_kth = TOPK - n_gt_kth
    tie_ambiguity = bool(n_eq_kth > needed_at_kth)

    additive_contribs = sel_vals / float(TOPK)
    recon_score = float(np.sum(additive_contribs))
    recon_abs_diff = abs(recon_score - raw_score)

    # Spatial distribution of the 2,008 selected scoring locations
    topk_mask = np.zeros(TOTAL_PIXELS, dtype=np.uint8)
    topk_mask[sel_idx] = 1
    topk_mask_2d = topk_mask.reshape(MAP_SIZE, MAP_SIZE)
    n_cc_topk, labels_topk = cv2.connectedComponents(topk_mask_2d, connectivity=8)
    n_regions_topk = max(0, int(n_cc_topk) - 1)

    score_map_contrib = np.zeros((MAP_SIZE, MAP_SIZE), dtype=np.float64)
    score_map_contrib.ravel()[sel_idx] = additive_contribs
    comp_sums = [
        float(score_map_contrib[labels_topk == cid].sum())
        for cid in range(1, int(n_cc_topk))
    ]
    largest_share = (max(comp_sums) / max(recon_score, 1e-12)) if comp_sums else 0.0
    concentration = "concentrated" if largest_share >= 0.50 else "distributed"

    ys_tk, xs_tk = np.nonzero(topk_mask_2d)
    topk_bbox_448 = [int(xs_tk.min()), int(ys_tk.min()), int(xs_tk.max()), int(ys_tk.max())]

    # Peak and >= 0.85 * peak connected component (display region only)
    peak_flat = int(np.argmax(arr))
    py_448, px_448 = divmod(peak_flat, MAP_SIZE)
    peak_val = float(arr[py_448, px_448])

    sx = orig_w / float(MAP_SIZE)
    sy = orig_h / float(MAP_SIZE)
    py_orig = min(orig_h - 1, max(0, int(math.floor((py_448 + 0.5) * sy))))
    px_orig = min(orig_w - 1, max(0, int(math.floor((px_448 + 0.5) * sx))))

    disp_bin = (arr >= 0.85 * peak_val).astype(np.uint8)
    n_cc_d, labels_d = cv2.connectedComponents(disp_bin, connectivity=8)
    peak_lbl = int(labels_d[py_448, px_448])
    dy, dx = np.nonzero(labels_d == peak_lbl)
    x1_448, y1_448, x2_448, y2_448 = int(dx.min()), int(dy.min()), int(dx.max()), int(dy.max())
    bbox_orig_xyxy = [
        min(orig_w - 1, max(0, int(math.floor(x1_448 * sx)))),
        min(orig_h - 1, max(0, int(math.floor(y1_448 * sy)))),
        min(orig_w - 1, max(0, int(math.floor((x2_448 + 1) * sx - 1e-6)))),
        min(orig_h - 1, max(0, int(math.floor((y2_448 + 1) * sy - 1e-6)))),
    ]
    bbox_orig_xyxy[2] = max(bbox_orig_xyxy[0], bbox_orig_xyxy[2])
    bbox_orig_xyxy[3] = max(bbox_orig_xyxy[1], bbox_orig_xyxy[3])

    evidence = {
        "product": product,
        "detector_id": detector_id,
        "artifact_sha256": artifact_sha256,
        "orig_hw": [orig_h, orig_w],
        "raw_score": raw_score,
        "threshold": threshold,
        "signed_margin": signed_margin,
        "decision": decision,
        "decision_rule": "strict_gt (raw_score > threshold)",
        "scale_attribution_status": "UNAVAILABLE (archived fused 448x448 maps only; no per-scale pre-fusion maps)",
        "topk_support": {
            "k": TOPK,
            "total_pixels": TOTAL_PIXELS,
            "kth_cutoff_value": kth_val,
            "ties_at_kth_cutoff": n_eq_kth,
            "tie_ambiguity_disclosed": tie_ambiguity,
            "additive_score_reconstruction": recon_score,
            "reconstruction_abs_diff": recon_abs_diff,
            "n_connected_components": n_regions_topk,
            "largest_component_score_share": round(largest_share, 6),
            "concentration_label": concentration,
            "bbox_448_xyxy": topk_bbox_448,
        },
        "peak_and_display_region": {
            "peak_448_yx": [py_448, px_448],
            "peak_value": peak_val,
            "peak_orig_yx": [py_orig, px_orig],
            "display_region_rule": ">= 0.85 * peak_value connected component containing peak (not a defect segmentation mask)",
            "display_region_bbox_orig_xyxy": bbox_orig_xyxy,
        },
    }

    s_disp, t_disp = _format_score_pair(raw_score, threshold)
    margin_sign = "+" if signed_margin >= 0 else ""
    if decision == "anomaly":
        status_phrase = (
            f"Flagged anomaly for {product}: score {s_disp} exceeds threshold {t_disp} "
            f"(margin {margin_sign}{signed_margin:.6g})."
        )
    else:
        status_phrase = (
            f"Did not flag an anomaly for {product}: score {s_disp} does not exceed threshold {t_disp} "
            f"(margin {margin_sign}{signed_margin:.6g})."
        )

    tie_note = (
        f" Note: {n_eq_kth} pixels tie at the {TOPK}th cutoff value, so the exact tied subset is non-unique."
        if tie_ambiguity
        else ""
    )
    inspector_text = (
        f"{status_phrase} The score averages the highest {TOPK} locations on the 448x448 anomaly map "
        f"(scoring support is {concentration} across {n_regions_topk} region(s), "
        f"largest region share {largest_share:.1%}). "
        f"The peak response ({peak_val:.4f}) maps to original pixel (y={py_orig}, x={px_orig}), "
        f"with high-response display region bbox [{bbox_orig_xyxy[0]}, {bbox_orig_xyxy[1]}, "
        f"{bbox_orig_xyxy[2]}, {bbox_orig_xyxy[3]}] (visual guide only, not a defect mask).{tie_note}"
    )

    technical_view = (
        f"detector={detector_id} | product={product} | score={raw_score:.12f} | tau={threshold:.12f} | "
        f"margin={signed_margin:+.12e} | decision={decision} | recon_diff={recon_abs_diff:.3e} | "
        f"topk_regions={n_regions_topk} ({concentration}, largest_share={largest_share:.4f}) | "
        f"kth_ties={n_eq_kth} | scale_attribution=UNAVAILABLE | artifact={artifact_sha256[:16]}"
    )

    return {
        "evidence": evidence,
        "inspector_text": inspector_text,
        "technical_view": technical_view,
    }


def validate_s0_58_explanation(pkg: dict[str, Any]) -> list[str]:
    """Return a list of validation errors (empty list means valid)."""
    errs: list[str] = []
    ev = pkg.get("evidence")
    insp = pkg.get("inspector_text", "")
    tech = pkg.get("technical_view", "")
    if not isinstance(ev, dict) or not insp or not tech:
        return ["Missing required top-level fields (evidence, inspector_text, technical_view)"]

    required_ev = ("product", "detector_id", "artifact_sha256", "orig_hw", "raw_score", "threshold", "signed_margin", "decision", "topk_support", "peak_and_display_region")
    for k in required_ev:
        if k not in ev or ev[k] is None:
            errs.append(f"Missing evidence field: {k}")
    if errs:
        return errs

    sc = float(ev["raw_score"])
    tau = float(ev["threshold"])
    dec = ev["decision"]
    if not (math.isfinite(sc) and math.isfinite(tau)):
        errs.append("Non-finite score or threshold")
    expected_dec = "anomaly" if sc > tau else "normal"
    if dec != expected_dec:
        errs.append(f"Decision mismatch: got {dec}, expected {expected_dec}")

    tk = ev["topk_support"]
    if float(tk["reconstruction_abs_diff"]) > 1e-5:
        errs.append(f"Additive score reconstruction diff {tk['reconstruction_abs_diff']} > 1e-5")
    if tk["tie_ambiguity_disclosed"] and "tie" not in insp.lower():
        errs.append("Tie ambiguity not disclosed in inspector_text")

    h, w = int(ev["orig_hw"][0]), int(ev["orig_hw"][1])
    py, px = ev["peak_and_display_region"]["peak_orig_yx"]
    if not (0 <= py < h and 0 <= px < w):
        errs.append(f"Peak coordinates ({py}, {px}) out of bounds ({h}, {w})")
    x1, y1, x2, y2 = ev["peak_and_display_region"]["display_region_bbox_orig_xyxy"]
    if not (0 <= x1 <= x2 < w and 0 <= y1 <= y2 < h):
        errs.append(f"Display bbox {[x1, y1, x2, y2]} out of bounds ({h}, {w})")

    low_insp = insp.lower()
    for term in FORBIDDEN_INSPECTOR_TERMS:
        if term in low_insp:
            errs.append(f"Forbidden term in inspector_text: {term!r}")

    if dec == "anomaly" and "did not flag" in low_insp:
        errs.append("Contradictory prose: anomaly decision says 'did not flag'")
    if dec == "normal" and "flagged anomaly" in low_insp:
        errs.append("Contradictory prose: normal decision says 'flagged anomaly'")

    s_disp, t_disp = _format_score_pair(sc, tau)
    if sc > tau and s_disp == t_disp:
        errs.append("Display rounding made strict > look like equality")

    return errs

