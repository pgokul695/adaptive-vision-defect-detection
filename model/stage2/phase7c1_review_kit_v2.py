"""Phase 7C.1: Versioned 24-distinct-source Latin-square human-review kit (v2), preserving Phase 7C v1."""
from __future__ import annotations

import csv
import hashlib
import json
import random
from pathlib import Path
from typing import Any, Dict, List

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from model.stage2.phase6d_run_resolution import _generate_source_res_fixture
from model.stage2.phase7a_build import _direction, _strongest_region
from model.stage2.phase7b1_validator import render_deterministic_structured, structured_to_blinded_text
from model.stage2.phase7b2c_hybrid import render_hybrid_local_prose

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
AD1_DIR = ROOT_DIR / "mvtec_anomaly_detection"
DOCS_DIR = ROOT_DIR / "docs/phase7c1"
RUNS_DIR = ROOT_DIR / "runs/phase7c1"
KIT_DIR = RUNS_DIR / "review_kit_v2"
KEY_DIR = RUNS_DIR / "private_answer_key"
PILOT_CATS = ["screw", "cable", "grid", "capsule", "wood"]
ANON_REVIEWERS = ["R1", "R2", "R3"]
ARMS = ["X0_NUMERICAL_REPORT", "X1_DETERMINISTIC_BASELINE", "X2_HYBRID_GROUNDED"]


def build_review_kit_v2(seed: int = 701724) -> Dict[str, Any]:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    KIT_DIR.mkdir(parents=True, exist_ok=True)
    (KIT_DIR / "images").mkdir(parents=True, exist_ok=True)
    KEY_DIR.mkdir(parents=True, exist_ok=True)

    prev_7a = json.loads((ROOT_DIR / "docs/phase7a/phase7a_evidence_records.json").read_text(encoding="utf-8"))
    unblinded_sids = {r["source_id"] for r in prev_7a}

    dfj = pd.read_csv(ROOT_DIR / "runs/phase6j/phase6j_per_image_results.csv")
    pool = dfj[(dfj["set"] == "primary_2026") & (~dfj["sample_id"].isin(unblinded_sids))].copy()
    pool["delta_mean"] = pool["score_D_MEAN_S2"] - pool["score_D_RELIABILITY_BALANCED"]
    pool["ap_delta"] = pool["pix_ap_D_RELIABILITY_BALANCED"] - pool["pix_ap_D_MEAN_S2"]

    rng = random.Random(seed)
    selected_rows: List[pd.Series] = []
    used_sources = set()

    def _pick_distinct_sources(df_cand: pd.DataFrame, k: int, tag: str) -> None:
        idxs = [i for i in df_cand.index if df_cand.loc[i, "sample_id"] not in used_sources]
        rng.shuffle(idxs)
        for i in idxs:
            sid = str(df_cand.loc[i, "sample_id"])
            if sid in used_sources:
                continue
            row = df_cand.loc[i].copy()
            row["stratum"] = tag
            selected_rows.append(row)
            used_sources.add(sid)
            if sum(1 for r in selected_rows if r["stratum"] == tag) >= k:
                break

    # 24 distinct source images: 5 clean (1 per product), 6 tiny_scar, 6 medium_patch, 4 strong_iv, 3 harmful_adaptive
    for c in PILOT_CATS:
        _pick_distinct_sources(pool[(pool["category"] == c) & (pool["kind"] == "clean")], 1, f"clean_{c}")
    _pick_distinct_sources(pool[(pool["kind"] != "clean") & (pool["delta_mean"].abs() >= 1.5)], 5, "strong_intervention")
    _pick_distinct_sources(pool[(pool["kind"] != "clean") & (pool["ap_delta"] <= -0.05)], 4, "harmful_adaptive")
    _pick_distinct_sources(pool[pool["kind"] == "tiny_scar"], 5, "tiny_scar")
    _pick_distinct_sources(pool[pool["kind"] == "medium_patch"], 5, "medium_patch")
    assert len(selected_rows) == 24 and len(used_sources) == 24, f"Got {len(selected_rows)} rows, {len(used_sources)} sources"

    # Generate primary_2026 images & load maps one category at a time
    p1 = json.loads((ROOT_DIR / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    val_by_cat = {
        c: sorted([s for s in p1["samples"] if s["category"] == c and s["experimental_split"] == "val_nominal"], key=lambda x: str(x["sample_id"]))
        for c in PILOT_CATS
    }
    py_rng = random.Random(2026)
    np_rng = np.random.Generator(np.random.PCG64(2026))
    need = {(str(r["category"]), str(r["sample_id"]), str(r["kind"])) for r in selected_rows}
    imgs: Dict[Any, Any] = {}
    for c in PILOT_CATS:
        for r in val_by_cat[c]:
            with Image.open(AD1_DIR / r["image_path"]) as im:
                pil = im.convert("RGB")
                for kind in ("clean", "tiny_scar", "medium_patch"):
                    cor_pil, _ = _generate_source_res_fixture(pil, kind, py_rng, np_rng)
                    if (c, str(r["sample_id"]), kind) in need:
                        imgs[(c, str(r["sample_id"]), kind)] = cor_pil

    dfi = pd.read_csv(ROOT_DIR / "runs/phase6i/phase6i_per_image_results.csv").set_index(["set", "category", "sample_id", "kind"])
    dfm = pd.read_csv(ROOT_DIR / "runs/phase6m/phase6m_per_image_results.csv").set_index(["set", "category", "sample_id", "kind"])

    # Latin-square balanced assignment: each reviewer gets 8 X0, 8 X1, 8 X2; each case shown once per arm across R1/R2/R3
    arm_triples = [
        ("X0_NUMERICAL_REPORT", "X1_DETERMINISTIC_BASELINE", "X2_HYBRID_GROUNDED"),
        ("X1_DETERMINISTIC_BASELINE", "X2_HYBRID_GROUNDED", "X0_NUMERICAL_REPORT"),
        ("X2_HYBRID_GROUNDED", "X0_NUMERICAL_REPORT", "X1_DETERMINISTIC_BASELINE"),
    ]
    # 8 copies of each cyclic shift (24 total) -> shuffled across the 24 cases
    schedule = arm_triples * 8
    rng.shuffle(schedule)

    npz_cache: Dict[str, Any] = {}
    cases_by_reviewer: Dict[str, List[Dict[str, Any]]] = {r: [] for r in ANON_REVIEWERS}
    assignment_rows: List[Dict[str, Any]] = []
    answer_key: List[Dict[str, Any]] = []

    for idx, r in enumerate(selected_rows):
        cat, sid, kind = str(r["category"]), str(r["sample_id"]), str(r["kind"])
        if cat not in npz_cache:
            npz_cache[cat] = np.load(ROOT_DIR / f"runs/phase6j/maps/primary_2026/{cat}_maps.npz")
        npz = npz_cache[cat]
        sids, kinds = npz["sample_id"].tolist(), npz["kind"].tolist()
        j = next(k for k in range(len(sids)) if sids[k] == sid and kinds[k] == kind)
        m448 = npz["map448_D_RELIABILITY_BALANCED"][j]
        al28 = npz["d_alpha_28x28"][j]
        dc28 = npz["d_cnn_s2_28x28"][j]
        dv28 = npz["d_swin_s2_28x28"][j]

        cid = f"v2_{idx:02d}_{hashlib.sha256(f'v2:{cat}:{sid}:{kind}'.encode()).hexdigest()[:6]}"
        cor_pil = imgs[(cat, sid, kind)].resize((448, 448))
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3))
        axes[0].imshow(cor_pil); axes[0].set_title(f"{cat} ({cid})"); axes[0].axis("off")
        axes[1].imshow(m448, cmap="inferno"); axes[1].set_title("Anomaly Map"); axes[1].axis("off")
        fig.tight_layout()
        img_rel = f"images/{cid}.png"
        fig.savefig(KIT_DIR / img_rel, dpi=120)
        plt.close(fig)

        reg = _strongest_region(m448)
        x1, y1, x2, y2 = reg["bbox_xyxy"]
        pm = np.zeros((448, 448), dtype=bool); pm[y1 : y2 + 1, x1 : x2 + 1] = True
        al448 = cv2.resize(al28, (448, 448), interpolation=cv2.INTER_LINEAR)
        sc_d = float(r["score_D_RELIABILITY_BALANCED"])
        sc_mean = float(r["score_D_MEAN_S2"])
        sc_shuf = float(r["score_D_SHUFFLED_S2"])
        row_i = dfi.loc[("primary_2026", cat, sid, kind)]
        row_m = dfm.loc[("primary_2026", cat, sid, kind)]

        rec = {
            "case_id": cid, "product": cat, "model_id": "D_RELIABILITY_BALANCED",
            "inference_evidence": {
                "anomaly_score": round(sc_d, 6),
                "score_rule": "max_over_448x448_4scale_fused_map_no_threshold_pass_fail",
                "strongest_region_orig_coords": reg,
                "scale2_branch_evidence": {
                    "d_cnn_s2_peak": round(float(dc28.max()), 6), "d_swin_s2_peak": round(float(dv28.max()), 6),
                    "d_cnn_s2_mean": round(float(dc28.mean()), 6), "d_swin_s2_mean": round(float(dv28.mean()), 6),
                },
                "gate_weights_summary": {
                    "alpha_convention": "1.0=CNN_at_scale2, 0.0=Swin_at_scale2",
                    "alpha_in_predicted_region_mean": round(float(al448[pm].mean()), 6),
                    "alpha_rest_of_image_mean": round(float(al448[~pm].mean()) if (~pm).any() else float(al448.mean()), 6),
                    "alpha_global_mean": round(float(al28.mean()), 6),
                },
            },
            "additional_pass_interventions": {
                "score_delta_mean_minus_model": round(sc_mean - sc_d, 6),
                "direction_mean": _direction(sc_mean - sc_d),
                "score_delta_shuffled_minus_model": round(sc_shuf - sc_d, 6),
                "direction_shuffled": _direction(sc_shuf - sc_d),
                "score_delta_b1_swin_minus_model": round(float(row_i["score_B1_SWIN_ONLY_NN"]) - sc_d, 6),
                "score_delta_fixed0010_cnn_minus_model": round(float(row_i["score_FIXED_0010_NN"]) - sc_d, 6),
                "m_attn_case_study_score": round(float(row_m["score_M_ATTN"]), 6),
            },
        }
        arm_texts = {
            "X0_NUMERICAL_REPORT": (
                f"Product={cat} | Score={sc_d:.4f} | Peak=({reg['peak_xy'][0]},{reg['peak_xy'][1]}) | "
                f"Box={reg['bbox_xyxy']} | Alpha_reg={rec['inference_evidence']['gate_weights_summary']['alpha_in_predicted_region_mean']:.4f} | "
                f"Delta_mean={rec['additional_pass_interventions']['score_delta_mean_minus_model']:+.4f}"
            ),
            "X1_DETERMINISTIC_BASELINE": structured_to_blinded_text(render_deterministic_structured(rec)),
            "X2_HYBRID_GROUNDED": render_hybrid_local_prose(rec)["inspector_prose"],
        }

        triple = schedule[idx]
        for rev, arm in zip(ANON_REVIEWERS, triple):
            cases_by_reviewer[rev].append({
                "case_id": cid, "image_rel": img_rel, "product": cat, "explanation_text": arm_texts[arm],
            })
        assignment_rows.append({
            "case_id": cid, "product": cat, "stratum": str(r["stratum"]),
            "R1_arm": triple[0], "R2_arm": triple[1], "R3_arm": triple[2],
        })
        answer_key.append({
            "case_id": cid, "source_id": sid, "synthetic_kind": kind,
            "R1_arm": triple[0], "R2_arm": triple[1], "R3_arm": triple[2],
            "gt_peak_xy": reg["peak_xy"],
            "gt_greater_scale2_branch": "CNN" if rec["inference_evidence"]["gate_weights_summary"]["alpha_in_predicted_region_mean"] >= 0.5 else "Swin",
            "gt_pass_fail_available": False,
            "gt_mean_gate_effect": rec["additional_pass_interventions"]["direction_mean"],
        })

    # Randomize presentation order independently per reviewer
    for rev in ANON_REVIEWERS:
        rng.shuffle(cases_by_reviewer[rev])

    pd.DataFrame(assignment_rows).to_csv(DOCS_DIR / "reviewer_assignment_audit.csv", index=False)
    (KIT_DIR / "review_cases_v2.json").write_text(json.dumps(cases_by_reviewer, indent=2), encoding="utf-8")
    (KEY_DIR / "answer_key_v2.json").write_text(json.dumps(answer_key, indent=2), encoding="utf-8")

    # Blank v2 rating sheet (1 row per reviewer x case = 72 rows)
    cols = [
        "reviewer_id", "case_id", "factual_faithfulness_1to5", "clarity_1to5", "localization_comp_1to5",
        "adaptive_fusion_understanding_1to5", "usefulness_1to5", "uncertainty_1to5", "mental_effort_1to5",
        "q_strongest_evidence_xy", "q_greater_scale2_branch", "q_pass_fail_available",
        "q_mean_gate_effect", "q_weight_proves_accuracy", "q_necessarily_physical_defect", "comments",
    ]
    with (DOCS_DIR / "blank_rating_sheet_v2.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for rev in ANON_REVIEWERS:
            for c in cases_by_reviewer[rev]:
                w.writerow([rev, c["case_id"]] + [""] * (len(cols) - 2))

    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Phase 7C.1 Blinded Review v2 (Offline)</title>
<style>body{{font-family:sans-serif;max-width:1000px;margin:20px auto;padding:0 16px}} .card{{border:1px solid #ccc;padding:16px;border-radius:8px}} pre{{white-space:pre-wrap;background:#f7f7f7;padding:12px}}</style>
</head><body>
<h1>Phase 7C.1 Blinded Inspection Review (v2, Offline)</h1>
<p>Reviewer: <select id="rev"><option value="R1">Reviewer R1</option><option value="R2">Reviewer R2</option><option value="R3">Reviewer R3</option></select>
Case: <select id="csel"></select>
<button onclick="exportJSON()">Export JSON</button></p>
<div id="view"></div>
<script>
const CASES_BY_REV = {json.dumps(cases_by_reviewer)};
const STORE_KEY = "phase7c1_review_v2_autosave";
let saved = JSON.parse(localStorage.getItem(STORE_KEY) || "{{}}");
const revSel = document.getElementById("rev");
const csel = document.getElementById("csel");
function populateCases() {{
  csel.innerHTML = "";
  CASES_BY_REV[revSel.value].forEach((c, i) => {{
    const o = document.createElement("option"); o.value = i; o.textContent = `${{i+1}}/24: ${{c.case_id}} (${{c.product}})`; csel.appendChild(o);
  }});
}}
function render() {{
  const c = CASES_BY_REV[revSel.value][csel.value];
  const k = `${{revSel.value}}::${{c.case_id}}`;
  const cur = saved[k] || {{}};
  document.getElementById("view").innerHTML = `
    <div class="card"><img src="${{c.image_rel}}" style="max-width:100%"><br>
    <h3>Assigned Explanation</h3><pre>${{c.explanation_text}}</pre>
    <label>Faithfulness (1-5): <input id="f1" size="4" value="${{cur.f1||''}}"></label>
    <label>Clarity (1-5): <input id="f2" size="4" value="${{cur.f2||''}}"></label>
    <label>Usefulness (1-5): <input id="f3" size="4" value="${{cur.f3||''}}"></label><br><br>
    <label>Pass/Fail Available (yes/no): <input id="qpf" size="8" value="${{cur.qpf||''}}"></label>
    <label>Notes: <input id="notes" size="40" value="${{cur.notes||''}}"></label>
    <button onclick="saveCur()">Save</button></div>`;
}}
window.saveCur = () => {{
  const c = CASES_BY_REV[revSel.value][csel.value];
  saved[`${{revSel.value}}::${{c.case_id}}`] = {{reviewer_id: revSel.value, case_id: c.case_id, f1: document.getElementById("f1").value, f2: document.getElementById("f2").value, f3: document.getElementById("f3").value, qpf: document.getElementById("qpf").value, notes: document.getElementById("notes").value}};
  localStorage.setItem(STORE_KEY, JSON.stringify(saved));
}};
window.exportJSON = () => {{
  const blob = new Blob([JSON.stringify(saved, null, 2)], {{type: "application/json"}});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "phase7c1_reviewer_responses.json"; a.click();
}};
revSel.onchange = () => {{ populateCases(); render(); }}; csel.onchange = render; populateCases(); render();
</script></body></html>"""
    (KIT_DIR / "review_interface.html").write_text(html, encoding="utf-8")
    return {"n_cases": len(selected_rows), "n_unique_sources": len(used_sources), "seed": seed}

