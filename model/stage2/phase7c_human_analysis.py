"""Phase 7C: Offline analysis script for submitted human evaluation ratings (never run on fabricated data)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd


def analyze_human_ratings(ratings_csv: Path, answer_key_json: Path) -> Dict[str, Any]:
    df = pd.read_csv(ratings_csv)
    if df["factual_faithfulness_1to5"].dropna().empty:
        return {"status": "PENDING_HUMAN_RATINGS", "submitted_rows": 0}
    key = {r["case_id"]: r for r in json.loads(answer_key_json.read_text(encoding="utf-8"))}
    df = df.dropna(subset=["factual_faithfulness_1to5"]).copy()
    df["arm"] = [key[r["case_id"]][f"{r['option_slot']}_arm"] for _, r in df.iterrows()]
    summary = df.groupby("arm")[["factual_faithfulness_1to5", "clarity_1to5", "usefulness_1to5", "uncertainty_1to5"]].median().to_dict(orient="index")
    return {"status": "ANALYZED", "submitted_rows": len(df), "median_by_arm": summary}

