"""Unit tests for Phase 3F.2C public evaluation guards and index isolation."""
from __future__ import annotations

import pytest
from model.stage2.phase3f2c_eval_public import verify_all_locked_artifacts
from model.stage2.phase3f2_prepare import verify_ad2_eval_lock


def test_public_eval_verifies_all_locked_artifacts(tmp_path):
    from pathlib import Path
    lock_p = Path(__file__).resolve().parent.parent / "docs/phase3f2b/phase3f2_final_eval_lock.json"
    lock = verify_ad2_eval_lock(lock_p)
    verify_all_locked_artifacts(lock)

    bad = dict(lock)
    bad["protocol_sha256"] = "0" * 64
    with pytest.raises(AssertionError):
        verify_all_locked_artifacts(bad)


def test_invert_map_unclipped_preserves_distance_range():
    import numpy as np
    from model.data.transforms import TransformMetadata, invert_map_to_original

    m = np.linspace(0.5, 80.0, 224 * 224, dtype=np.float32).reshape(224, 224)
    meta = TransformMetadata(
        orig_width=640, orig_height=480,
        target_width=224, target_height=224,
        scale_x=224.0 / 640, scale_y=224.0 / 480,
        profile="test",
    )
    out_unclipped = invert_map_to_original(m, meta, is_mask=False, clip_0_1=False)
    assert out_unclipped.shape == (480, 640)
    assert float(out_unclipped.max()) > 70.0
    assert float(out_unclipped.min()) < 1.0


