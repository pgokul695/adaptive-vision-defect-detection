"""Phase 3F.2B Section 5: Create and verify the final AD2 evaluation lock."""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
import sklearn
import timm
import torch

from model.stage2.aupro_bounded import AUPRO_BOUNDED_VERSION
from model.stage2.phase3f2_prepare import verify_ad2_eval_lock

ROOT_DIR = Path(__file__).resolve().parent.parent.parent


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    docs_dir = ROOT_DIR / "docs/phase3f2b"
    proto_lock = json.loads((ROOT_DIR / "docs/phase3f2a/phase3f2_protocol_v1_lock.json").read_text(encoding="utf-8"))
    inv_7 = json.loads((docs_dir / "final_7run_inventory.json").read_text(encoding="utf-8"))

    git_rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT_DIR, text=True).strip()
    git_dirty = subprocess.check_output(["git", "status", "-s"], cwd=ROOT_DIR, text=True).strip().splitlines()

    lock = {
        "phase": "3F.2",
        "status": "authorized_final_eval",
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_file": proto_lock["protocol_file"],
        "protocol_sha256": proto_lock["sha256"],
        "normal_manifest_hash": proto_lock["normal_manifest_hash"],
        "git_revision": git_rev,
        "git_dirty_files": git_dirty,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "timm": timm.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
        },
        "bank_hashes": {b["category"]: b["file_sha256"] for b in inv_7["p0_banks"]["banks"]},
        "checkpoint_hashes": {d["run_key"]: d["last_pt_sha256"] for d in inv_7["decoders"]},
        "calibration_summary_sha256": _sha256_file(docs_dir / "calibration_summary_all7.csv"),
        "calibration_scores_sha256": _sha256_file(docs_dir / "calibration_scores_all7.json"),
        "metric_implementation": f"model/stage2/aupro_bounded.py@v{AUPRO_BOUNDED_VERSION} (max_fpr=0.05, connectivity=4)",
        "evaluation_split": "test_public",
    }
    lock_path = docs_dir / "phase3f2_final_eval_lock.json"
    lock_path.write_text(json.dumps(lock, indent=2), encoding="utf-8")

    verified = verify_ad2_eval_lock(lock_path)
    assert verified["protocol_sha256"] == proto_lock["sha256"]
    print("Created and verified final AD2 evaluation lock:", lock_path)


if __name__ == "__main__":
    main()

