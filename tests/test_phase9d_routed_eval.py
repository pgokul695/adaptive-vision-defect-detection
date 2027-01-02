"""Synthetic router-output fixture tests for Phase 9D unsupported-route abstention."""

from __future__ import annotations

import io
from PIL import Image

from model.stage2.phase9d_routed_eval import route_with_s058


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(100, 120, 140)).save(buf, format="PNG")
    return buf.getvalue()


class _RecordingAdapter:
    def __init__(self, fail_products: set[str] | None = None) -> None:
        self.calls: list[str] = []
        self.fail_products = fail_products or set()

    def predict(self, product: str, image_bytes: bytes) -> dict:
        self.calls.append(product)
        if product == "toothbrush":
            raise AssertionError("toothbrush inference must NEVER be executed")
        if product in self.fail_products:
            raise FileNotFoundError(f"Bank unavailable for {product}")
        return {
            "product": product,
            "detector_id": "S0_58_A448_G3",
            "score": 5.0,
            "threshold": 4.5,
            "decision": "anomaly",
        }


def test_unsupported_router_outputs_abstain_without_fallback() -> None:
    img = _png_bytes()
    adapter = _RecordingAdapter(fail_products={"screw"})

    # 1. Valid product warms/uses only that product
    r_ok = route_with_s058("bottle", img, adapter)
    assert r_ok["status"] == "predicted" and r_ok["decision"] == "anomaly"
    assert adapter.calls == ["bottle"]

    # 2. Toothbrush -> abstain, never calls adapter.predict("toothbrush") or falls back to "bottle"
    r_tb = route_with_s058("toothbrush", img, adapter)
    assert r_tb["status"] == "abstained" and r_tb["reason"] == "toothbrush_excluded"
    assert r_tb["decision"] is None and r_tb["score"] is None
    assert adapter.calls == ["bottle"]

    # 3. Missing / empty / None / invalid outputs -> abstain, no fallback
    for bad in (None, "", "   ", "unknown_product", "mvtec_ad2_sheet", 123):  # type: ignore[arg-type]
        r_bad = route_with_s058(bad, img, adapter)
        assert r_bad["status"] == "abstained" and r_bad["decision"] is None
        assert adapter.calls == ["bottle"]

    # 4. Unavailable bank -> abstain cleanly, no fallback to previous "bottle" bank
    r_unavail = route_with_s058("screw", img, adapter)
    assert r_unavail["status"] == "abstained"
    assert "unavailable_bank_or_adapter" in r_unavail["reason"]
    assert r_unavail["decision"] is None
    assert adapter.calls == ["bottle", "screw"]

    # 5. Missing adapter -> abstain cleanly
    r_none = route_with_s058("carpet", img, None)
    assert r_none["status"] == "abstained" and r_none["decision"] is None

