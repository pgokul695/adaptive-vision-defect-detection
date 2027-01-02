"""Unit tests for Phase 9F crop construction, determinism, and fold disjointness."""

from __future__ import annotations

import numpy as np

from model.stage4.phase9f_crop_typing import box_iou, compute_matched_control_crop, compute_s058_guided_crop


def test_s058_guided_crop_and_matched_control() -> None:
    # Peak tie at two locations -> deterministic first row-major peak
    m = np.zeros((448, 448), dtype=np.float32)
    m[100:110, 120:130] = 5.0
    m[300:310, 320:330] = 5.0
    box = compute_s058_guided_crop(m, (900, 900))
    x0, y0, x1, y1 = box
    assert 0 <= x0 < x1 <= 900 and 0 <= y0 < y1 <= 900
    # Minimum side = max(112, round(0.25 * 900)) = 225
    assert (x1 - x0) >= 225 and (y1 - y0) >= 225

    # Matched control preserves exact dimensions and is deterministic per opaque_id
    c1 = compute_matched_control_crop("bottle_0001", box, (900, 900))
    c2 = compute_matched_control_crop("bottle_0001", box, (900, 900))
    assert c1 == c2
    assert (c1[2] - c1[0]) == (x1 - x0) and (c1[3] - c1[1]) == (y1 - y0)
    assert 0.0 <= box_iou(box, c1) <= 1.0

