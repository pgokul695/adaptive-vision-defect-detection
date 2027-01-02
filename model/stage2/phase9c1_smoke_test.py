"""Phase 9C.1 — In-process 28-request FastAPI POST /v3/predict calibration smoke test."""

from __future__ import annotations

import asyncio
import csv
import json
import resource
import shutil
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from httpx import ASGITransport, AsyncClient
import numpy as np
import torch

from backend.app.api.routes import predict_v3
from backend.app.core.config import settings
from backend.app.core.deps import Principal, get_current_principal
from backend.app.db.session import get_db
from backend.app.main import app
from model.explainability.s0_58_explainer import _format_score_pair
from model.stage5.s0_58_adapter import ELIGIBLE_14, ROOT, S058Adapter

AD1_DIR = ROOT / "mvtec_anomaly_detection"
DOCS_9C1 = ROOT / "docs/phase9c1"


async def run_28_smoke() -> dict:
    DOCS_9C1.mkdir(parents=True, exist_ok=True)
    p1 = json.loads((ROOT / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    by_sid = {str(s["sample_id"]): s for s in p1["samples"]}

    ad_ro = S058Adapter(root=ROOT, verify_weights=False, load_backbones=False)
    smoke_pairs = []
    for cat in ELIGIBLE_14:
        with np.load(ad_ro.bank_path_for(cat), allow_pickle=False) as z:
            sc = z["exp_sc"].astype(np.float64)
            sids = [str(x) for x in z["exp_sids"]]
        tau = ad_ro.thresholds[cat]
        idx_58 = int(np.flatnonzero(sc == tau)[0])
        idx_gt = int(np.flatnonzero(sc > tau)[0])
        smoke_pairs.append((cat, "rank58_boundary", sids[idx_58], float(sc[idx_58]), tau, "normal"))
        smoke_pairs.append((cat, "above_threshold", sids[idx_gt], float(sc[idx_gt]), tau, "anomaly"))

    assert len(smoke_pairs) == 28

    app.dependency_overrides[get_current_principal] = lambda: Principal(
        user=SimpleNamespace(id="smoke_u", email="smoke@local", role="user", credit_balance=1000),
        auth_method="api_key",
    )
    app.dependency_overrides[get_db] = lambda: None

    rows = []
    examples = {}
    latencies = []
    transport = ASGITransport(app=app)

    try:
        with patch.object(settings, "ENABLE_V3_PREDICT", True), patch.object(predict_v3, "consume_credits", return_value=999):
            async with AsyncClient(transport=transport, base_url="http://testserver") as client:
                for cat, kind, sid, ref_sc, ref_tau, ref_dec in smoke_pairs:
                    img_bytes = (AD1_DIR / str(by_sid[sid]["image_path"])).read_bytes()
                    t0 = time.perf_counter()
                    res = await client.post(
                        "/v3/predict",
                        data={"product_id": cat},
                        files={"file": ("upload.png", img_bytes, "image/png")},
                    )
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    latencies.append(dt_ms)
                    assert res.status_code == 200, f"{cat}/{kind}: {res.status_code} {res.text}"
                    d = res.json()

                    sc_diff = abs(float(d["score"]) - ref_sc)
                    assert sc_diff <= 1e-5
                    assert d["decision"] == ref_dec
                    assert d["threshold"] == ref_tau
                    assert d["explanation_valid"] is True
                    assert d["anomaly_map_overlay"].startswith("data:image/jpeg;base64,")
                    assert "mvtec_anomaly_detection" not in json.dumps(d)
                    assert sid not in json.dumps(d)
                    s_disp, t_disp = _format_score_pair(d["score"], d["threshold"])
                    if d["decision"] == "anomaly":
                        assert s_disp != t_disp

                    rows.append({
                        "category": cat, "case_kind": kind,
                        "ref_score": ref_sc, "api_score": d["score"], "abs_diff": sc_diff,
                        "threshold": d["threshold"], "ref_decision": ref_dec, "api_decision": d["decision"],
                        "explanation_valid": d["explanation_valid"], "http_latency_ms": round(dt_ms, 2),
                    })
                    if cat == "bottle":
                        ex = dict(d)
                        ex["anomaly_map_overlay"] = ex["anomaly_map_overlay"][:64] + "...(truncated)"
                        examples[f"bottle_{kind}"] = ex
    finally:
        app.dependency_overrides.clear()

    with open(DOCS_9C1 / "smoke_28_parity.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    (DOCS_9C1 / "example_sanitized_responses.json").write_text(json.dumps(examples, indent=2) + "\n", encoding="utf-8")

    prof = {
        "n_requests": len(rows),
        "max_abs_score_diff": max(r["abs_diff"] for r in rows),
        "decision_mismatches": sum(1 for r in rows if r["ref_decision"] != r["api_decision"]),
        "http_p50_ms": round(float(np.percentile(latencies, 50)), 2),
        "http_p95_ms": round(float(np.percentile(latencies, 95)), 2),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0, 2),
        "peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2), 3),
        "free_disk_gib": round(shutil.disk_usage(ROOT).free / (1024 ** 3), 2),
        "human_evaluation_status": "NOT CONDUCTED",
    }
    (DOCS_9C1 / "resource_log.json").write_text(json.dumps(prof, indent=2) + "\n", encoding="utf-8")
    return prof


def main() -> None:
    print(json.dumps(asyncio.run(run_28_smoke()), indent=2))


if __name__ == "__main__":
    main()
