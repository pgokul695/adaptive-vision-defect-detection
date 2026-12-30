"""Phase 7C: 24-case stratified human interpretability study kit & zero-network offline HTML UI."""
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
DOCS_DIR = ROOT_DIR / "docs/phase7c"
RUNS_DIR = ROOT_DIR / "runs/phase7c"
KIT_DIR = RUNS_DIR / "review_kit"
KEY_DIR = RUNS_DIR / "private_answer_key"
PILOT_CATS = ["screw", "cable", "grid", "capsule", "wood"]
REVIEWERS = ["Gokul P", "Keerthana Vinod", "Raniya Nazrine"]


def build_human_study_kit(seed: int = 700724) -> Dict[str, Any]:
    KIT_DIR.mkdir(parents=True, exist_ok=True)
    (KIT_DIR / "images").mkdir(parents=True, exist_ok=True)
    KEY_DIR.mkdir(parents=True, exist_ok=True)

    # Exclude the 8 previously unblinded Phase 7A cases where possible
    prev_7a = json.loads((ROOT_DIR / "docs/phase7a/phase7a_evidence_records.json").read_text(encoding="utf-8"))
    unblinded = {(r["product"], r["source_id"], r["synthetic_kind"]) for r in prev_7a}

    dfj = pd.read_csv(ROOT_DIR / "runs/phase6j/phase6j_per_image_results.csv")
    sub = dfj[dfj["set"] == "primary_2026"].copy()
    sub["delta_mean"] = sub["score_D_MEAN_S2"] - sub["score_D_RELIABILITY_BALANCED"]
    sub["ap_delta"] = sub["pix_ap_D_RELIABILITY_BALANCED"] - sub["pix_ap_D_MEAN_S2"]
    sub["is_unblinded"] = [
        (r["category"], r["sample_id"], r["kind"]) in unblinded for _, r in sub.iterrows()
    ]
    pool = sub[~sub["is_unblinded"]].copy()

    rng = random.Random(seed)
    selected_rows: List[pd.Series] = []
    used_keys = set()

    def _pick(df_cand: pd.DataFrame, k: int, tag: str) -> None:
        idxs = [i for i in df_cand.index if (df_cand.loc[i, "category"], df_cand.loc[i, "sample_id"], df_cand.loc[i, "kind"]) not in used_keys]
        rng.shuffle(idxs)
        for i in idxs[:k]:
            row = df_cand.loc[i].copy()
            row["stratum"] = tag
            selected_rows.append(row)
            used_keys.add((row["category"], row["sample_id"], row["kind"]))

    # Stratified 24 cases across all 5 products, clean/tiny/medium, strong/negligible/harmful
    for c in PILOT_CATS:
        _pick(pool[(pool["category"] == c) & (pool["kind"] == "clean")], 1, "clean")
    _pick(pool[(pool["kind"] != "clean") & (pool["delta_mean"].abs() >= 1.5)], 5, "strong_intervention")
    _pick(pool[(pool["kind"] != "clean") & (pool["delta_mean"].abs() <= 0.05)], 5, "negligible_intervention")
    _pick(pool[(pool["kind"] != "clean") & (pool["ap_delta"] <= -0.05)], 5, "harmful_adaptive")
    _pick(pool[pool["kind"] == "tiny_scar"], 4, "tiny_fill")
    if len(selected_rows) < 24:
        _pick(pool, 24 - len(selected_rows), "fill")
    selected_rows = selected_rows[:24]

    # Generate matching primary_2026 images & load maps one category at a time
    p1 = json.loads((ROOT_DIR / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    val_by_cat = {
        c: sorted([s for s in p1["samples"] if s["category"] == c and s["experimental_split"] == "val_nominal"], key=lambda x: str(x["sample_id"]))
        for c in PILOT_CATS
    }
    py_rng = random.Random(2026)
    np_rng = np.random.Generator(np.random.PCG64(2026))
    need = {(r["category"], r["sample_id"], r["kind"]) for r in selected_rows}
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

    review_cases: List[Dict[str, Any]] = []
    answer_key: List[Dict[str, Any]] = []
    npz_cache: Dict[str, Any] = {}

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

        cid = f"hstudy_{idx:02d}_{hashlib.sha256(f'{cat}:{sid}:{kind}'.encode()).hexdigest()[:6]}"
        cor_pil = imgs[(cat, sid, kind)].resize((448, 448))
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3))
        axes[0].imshow(cor_pil); axes[0].set_title(f"{cat} ({cid})"); axes[0].axis("off")
        axes[1].imshow(m448, cmap="inferno"); axes[1].set_title("Anomaly Map (D_REL)"); axes[1].axis("off")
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
        x0 = f"Product={cat} | Score={sc_d:.4f} | Peak=({reg['peak_xy'][0]},{reg['peak_xy'][1]}) | Box={reg['bbox_xyxy']} | Alpha_reg={rec['inference_evidence']['gate_weights_summary']['alpha_in_predicted_region_mean']:.4f} | Delta_mean={rec['additional_pass_interventions']['score_delta_mean_minus_model']:+.4f}"
        x1_txt = structured_to_blinded_text(render_deterministic_structured(rec))
        x2_txt = render_hybrid_local_prose(rec)["inspector_prose"]

        arms = [("X0_NUMERICAL_REPORT", x0), ("X1_DETERMINISTIC_BASELINE", x1_txt), ("X2_HYBRID_GROUNDED", x2_txt)]
        rng.shuffle(arms)
        review_cases.append({
            "case_id": cid, "image_rel": img_rel, "product": cat,
            "option_1": arms[0][1], "option_2": arms[1][1], "option_3": arms[2][1],
        })
        answer_key.append({
            "case_id": cid, "stratum": str(r["stratum"]), "source_id": sid, "synthetic_kind": kind,
            "option_1_arm": arms[0][0], "option_2_arm": arms[1][0], "option_3_arm": arms[2][0],
            "gt_peak_xy": reg["peak_xy"],
            "gt_greater_scale2_branch": "CNN" if rec["inference_evidence"]["gate_weights_summary"]["alpha_in_predicted_region_mean"] >= 0.5 else "Swin",
            "gt_pass_fail_available": False,
            "gt_mean_gate_effect": rec["additional_pass_interventions"]["direction_mean"],
            "gt_higher_weight_proves_accuracy": False,
            "gt_highlighted_necessarily_physical_defect": False,
        })

    (KIT_DIR / "review_cases.json").write_text(json.dumps(review_cases, indent=2), encoding="utf-8")
    (KEY_DIR / "human_study_answer_key.json").write_text(json.dumps(answer_key, indent=2), encoding="utf-8")

    # Blank rating sheet (never populated)
    cols = [
        "case_id", "reviewer_id", "option_slot",
        "factual_faithfulness_1to5", "clarity_1to5", "localization_comp_1to5",
        "adaptive_fusion_understanding_1to5", "usefulness_1to5", "uncertainty_1to5", "mental_effort_1to5",
        "q_strongest_evidence_xy", "q_greater_scale2_branch", "q_pass_fail_available",
        "q_mean_gate_effect", "q_weight_proves_accuracy", "q_necessarily_physical_defect",
        "preferred_option_1_2_3_tie", "comments",
    ]
    with (DOCS_DIR / "blank_rating_sheet.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for rc in review_cases:
            for slot in ("option_1", "option_2", "option_3"):
                w.writerow([rc["case_id"], "", slot] + [""] * (len(cols) - 3))

    # Offline zero-network HTML review interface (no answer key embedded!)
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Phase 7C Blinded Inspection Review</title>
<style>body{{font-family:sans-serif;max-width:1100px;margin:20px auto;padding:0 16px}} .card{{border:1px solid #ccc;padding:16px;margin-bottom:16px;border-radius:8px}} pre{{white-space:pre-wrap;background:#f7f7f7;padding:10px}}</style>
</head><body>
<h1>Phase 7C Blinded Inspection Review (Offline)</h1>
<p>Reviewer: <select id="rev"><option>Gokul P</option><option>Keerthana Vinod</option><option>Raniya Nazrine</option><option>Other</option></select>
Case: <select id="csel"></select>
<button onclick="exportJSON()">Export JSON</button></p>
<div id="view"></div>
<script>
const CASES = {json.dumps(review_cases)};
const STORE_KEY = "phase7c_review_autosave_v1";
let saved = JSON.parse(localStorage.getItem(STORE_KEY) || "{{}}");
const csel = document.getElementById("csel");
CASES.forEach((c, i) => {{ const o = document.createElement("option"); o.value = i; o.textContent = `${{i+1}}/24: ${{c.case_id}} (${{c.product}})`; csel.appendChild(o); }});
function render() {{
  const c = CASES[csel.value];
  const rev = document.getElementById("rev").value;
  const k = `${{rev}}::${{c.case_id}}`;
  const cur = saved[k] || {{}};
  document.getElementById("view").innerHTML = `
    <div class="card"><img src="${{c.image_rel}}" style="max-width:100%"><br>
    <h3>Option 1</h3><pre>${{c.option_1}}</pre>
    <h3>Option 2</h3><pre>${{c.option_2}}</pre>
    <h3>Option 3</h3><pre>${{c.option_3}}</pre>
    <label>Preferred (1/2/3/tie): <input id="pref" value="${{cur.pref||''}}"></label>
    <label>Notes: <input id="notes" size="50" value="${{cur.notes||''}}"></label>
    <button onclick="saveCur()">Save</button></div>`;
}}
window.saveCur = () => {{
  const c = CASES[csel.value]; const rev = document.getElementById("rev").value;
  saved[`${{rev}}::${{c.case_id}}`] = {{case_id: c.case_id, reviewer: rev, pref: document.getElementById("pref").value, notes: document.getElementById("notes").value}};
  localStorage.setItem(STORE_KEY, JSON.stringify(saved));
}};
window.exportJSON = () => {{
  const blob = new Blob([JSON.stringify(saved, null, 2)], {{type: "application/json"}});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "phase7c_reviewer_responses.json"; a.click();
}};
csel.onchange = render; document.getElementById("rev").onchange = render; render();
</script></body></html>"""
    (KIT_DIR / "review_interface.html").write_text(html, encoding="utf-8")
    return {"n_cases": len(review_cases), "reviewers": REVIEWERS, "seed": seed}
