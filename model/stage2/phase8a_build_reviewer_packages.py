"""Phase 8A: Build three isolated offline reviewer packages (R1, R2, R3) preserving v1 and v2 kits."""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
V2_DIR = ROOT_DIR / "runs/phase7c1/review_kit_v2"
OUT_BASE = ROOT_DIR / "runs/phase8a/reviewer_packages"


def build_isolated_reviewer_packages() -> Dict[str, str]:
    cases_by_rev: Dict[str, List[Dict[str, Any]]] = json.loads((V2_DIR / "review_cases_v2.json").read_text(encoding="utf-8"))
    paths: Dict[str, str] = {}

    for rev in ("R1", "R2", "R3"):
        rdir = OUT_BASE / rev
        img_dir = rdir / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        rev_cases = cases_by_rev[rev]
        assert len(rev_cases) == 24

        # Copy ONLY the 24 images for this reviewer
        for c in rev_cases:
            src_img = V2_DIR / c["image_rel"]
            dst_img = rdir / c["image_rel"]
            shutil.copy2(src_img, dst_img)

        export_name = f"phase8a_responses_{rev}.json"
        store_key = f"phase8a_autosave_{rev}_v1"
        html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Industrial Inspection Review — {rev}</title>
<style>body{{font-family:sans-serif;max-width:1000px;margin:20px auto;padding:0 16px}} .card{{border:1px solid #ccc;padding:16px;border-radius:8px}} pre{{white-space:pre-wrap;background:#f7f7f7;padding:12px}}</style>
</head><body>
<h1>Blind Inspection Review — Reviewer {rev} (Offline)</h1>
<p>Case: <select id="csel"></select>
<button onclick="exportJSON()">Export {export_name}</button></p>
<div id="view"></div>
<script>
const REVIEWER_ID = {json.dumps(rev)};
const CASES = {json.dumps(rev_cases)};
const STORE_KEY = {json.dumps(store_key)};
let saved = JSON.parse(localStorage.getItem(STORE_KEY) || "{{}}");
const csel = document.getElementById("csel");
CASES.forEach((c, i) => {{
  const o = document.createElement("option");
  o.value = i;
  o.textContent = `${{i+1}}/24: ${{c.case_id}} (${{c.product}})`;
  csel.appendChild(o);
}});
function render() {{
  const c = CASES[csel.value];
  const cur = saved[c.case_id] || {{}};
  document.getElementById("view").innerHTML = `
    <div class="card"><img src="${{c.image_rel}}" style="max-width:100%"><br>
    <h3>Explanation</h3><pre>${{c.explanation_text}}</pre>
    <label>Faithfulness (1-5): <input id="f1" size="4" value="${{cur.f1||''}}"></label>
    <label>Clarity (1-5): <input id="f2" size="4" value="${{cur.f2||''}}"></label>
    <label>Localization (1-5): <input id="f3" size="4" value="${{cur.f3||''}}"></label>
    <label>Fusion (1-5): <input id="f4" size="4" value="${{cur.f4||''}}"></label>
    <label>Usefulness (1-5): <input id="f5" size="4" value="${{cur.f5||''}}"></label>
    <label>Uncertainty (1-5): <input id="f6" size="4" value="${{cur.f6||''}}"></label>
    <label>Mental Effort (1-5): <input id="f7" size="4" value="${{cur.f7||''}}"></label><br><br>
    <label>Strongest Peak (x,y): <input id="q1" size="12" value="${{cur.q1||''}}"></label>
    <label>Greater Scale-2 Branch: <input id="q2" size="8" value="${{cur.q2||''}}"></label>
    <label>Pass/Fail Available (yes/no): <input id="q3" size="6" value="${{cur.q3||''}}"></label>
    <label>Mean-Gate Effect: <input id="q4" size="10" value="${{cur.q4||''}}"></label>
    <label>Weight Proves Accuracy (yes/no): <input id="q5" size="6" value="${{cur.q5||''}}"></label>
    <label>Confirmed Defect (yes/no): <input id="q6" size="6" value="${{cur.q6||''}}"></label><br><br>
    <label>Comments: <input id="notes" size="50" value="${{cur.notes||''}}"></label>
    <button onclick="saveCur()">Save</button></div>`;
}}
window.saveCur = () => {{
  const c = CASES[csel.value];
  saved[c.case_id] = {{
    reviewer_id: REVIEWER_ID, case_id: c.case_id,
    f1: document.getElementById("f1").value, f2: document.getElementById("f2").value,
    f3: document.getElementById("f3").value, f4: document.getElementById("f4").value,
    f5: document.getElementById("f5").value, f6: document.getElementById("f6").value,
    f7: document.getElementById("f7").value,
    q1: document.getElementById("q1").value, q2: document.getElementById("q2").value,
    q3: document.getElementById("q3").value, q4: document.getElementById("q4").value,
    q5: document.getElementById("q5").value, q6: document.getElementById("q6").value,
    notes: document.getElementById("notes").value
  }};
  localStorage.setItem(STORE_KEY, JSON.stringify(saved));
}};
window.exportJSON = () => {{
  const blob = new Blob([JSON.stringify(saved, null, 2)], {{type: "application/json"}});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = {json.dumps(export_name)}; a.click();
}};
csel.onchange = render; render();
</script></body></html>"""
        html_path = rdir / f"review_interface_{rev}.html"
        html_path.write_text(html, encoding="utf-8")
        paths[rev] = str(html_path)

    return paths


if __name__ == "__main__":
    print(json.dumps(build_isolated_reviewer_packages(), indent=2))

