"""Reusable programmatic split-integrity and data-leakage auditor."""

from collections import defaultdict
from typing import Any, Dict, List, Set

from model.data.protocols import ProtocolID, get_protocol_spec
from model.data.schema import LeakageAuditReport


class LeakageError(RuntimeError):
    """Raised when a manifest violates experimental protocol leakage invariants."""


class LeakageAuditor:
    """Validates manifests against protocol-specific leakage rules and fails closed."""

    @staticmethod
    def audit_manifest(manifest: Dict[str, Any]) -> LeakageAuditReport:
        protocol_str = manifest.get("protocol", "")
        manifest_hash = manifest.get("manifest_hash", "")
        spec = get_protocol_spec(protocol_str)
        samples: List[Dict[str, Any]] = manifest.get("samples", [])

        violations: List[str] = []
        warnings: List[str] = []
        checks: Dict[str, bool] = {}

        # Group memberships by split
        by_split: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for s in samples:
            sp = s.get("experimental_split", "unassigned")
            by_split[sp].append(s)

        # 1. Sample ID uniqueness / no cross-split overlap
        seen_sids: Dict[str, str] = {}
        sid_overlap = False
        for s in samples:
            sid = s["sample_id"]
            sp = s["experimental_split"]
            if sid in seen_sids and seen_sids[sid] != sp:
                sid_overlap = True
                violations.append(f"Sample ID '{sid}' appears in both '{seen_sids[sid]}' and '{sp}'.")
            seen_sids[sid] = sp
        checks["no_sample_id_overlap"] = not sid_overlap

        # 2. Source image ID overlap across splits
        src_splits: Dict[str, Set[str]] = defaultdict(set)
        for s in samples:
            src_splits[s["source_image_id"]].add(s["experimental_split"])
        src_overlap = any(len(sps) > 1 for sps in src_splits.values())
        if src_overlap:
            bad = [k for k, v in src_splits.items() if len(v) > 1][:5]
            violations.append(f"Source image IDs cross multiple splits: {bad}")
        checks["no_source_image_overlap"] = not src_overlap

        # 3. Group ID isolation across splits
        grp_splits: Dict[str, Set[str]] = defaultdict(set)
        for s in samples:
            grp_splits[s["group_id"]].add(s["experimental_split"])
        grp_overlap = any(len(sps) > 1 for sps in grp_splits.values())
        if grp_overlap and spec.require_group_isolation:
            bad = [k for k, v in grp_splits.items() if len(v) > 1][:5]
            violations.append(f"Group IDs cross multiple splits: {bad}")
        checks["no_group_overlap"] = not grp_overlap

        # 4. Image content hash overlap across splits (exact duplicate leakage)
        hash_splits: Dict[str, Set[str]] = defaultdict(set)
        for s in samples:
            h = s.get("image_sha256", "")
            if h:
                hash_splits[h].add(s["experimental_split"])
        hash_overlap = any(len(sps) > 1 for sps in hash_splits.values())
        if hash_overlap:
            bad_hashes = [h[:12] for h, sps in hash_splits.items() if len(sps) > 1][:5]
            violations.append(f"Identical image SHA-256 content hashes cross splits: {bad_hashes}")
        checks["no_content_hash_overlap"] = not hash_overlap

        # 5. P1 strict one-class checks
        p1_ok = True
        if spec.protocol_id == ProtocolID.P1_ONE_CLASS:
            for sp in ("train_nominal", "val_nominal", "calib_nominal"):
                for s in by_split.get(sp, []):
                    if s["status"] != "normal":
                        p1_ok = False
                        violations.append(f"P1 violation: non-normal sample '{s['sample_id']}' in '{sp}'.")
                    if s["official_split"] not in ("train", "validation"):
                        p1_ok = False
                        violations.append(
                            f"P1 violation: official '{s['official_split']}' sample '{s['sample_id']}' in '{sp}'."
                        )
        checks["p1_strict_one_class_isolation"] = p1_ok

        # 6. No test/good in clean finetune/adapt splits
        test_good_ok = True
        if not spec.allow_test_good_in_finetune:
            for sp in ("train_nominal", "val_nominal", "calib_nominal", "adapt_anomaly", "val_anomaly", "calib_anomaly"):
                for s in by_split.get(sp, []):
                    if s["official_split"] == "test" and s["status"] == "normal":
                        test_good_ok = False
                        violations.append(f"Official test/good sample '{s['sample_id']}' leaked into '{sp}'.")
        checks["no_test_good_in_train_or_calib"] = test_good_ok

        # 7. P4 category disjointness
        p4_ok = True
        if spec.require_category_disjoint_eval:
            seen_cats = {s["category"] for s in by_split.get("seen_train", []) + by_split.get("seen_val", [])}
            dev_cats = {s["category"] for s in by_split.get("dev_support", []) + by_split.get("dev_query", [])}
            eval_cats = {s["category"] for s in by_split.get("eval_support", []) + by_split.get("eval_query", [])}
            if seen_cats & eval_cats:
                p4_ok = False
                violations.append(f"P4 violation: seen and eval categories overlap: {sorted(seen_cats & eval_cats)}")
            if dev_cats & eval_cats:
                p4_ok = False
                violations.append(f"P4 violation: dev and eval categories overlap: {sorted(dev_cats & eval_cats)}")
            if seen_cats & dev_cats:
                p4_ok = False
                violations.append(f"P4 violation: seen and dev categories overlap: {sorted(seen_cats & dev_cats)}")
        checks["p4_category_disjoint"] = p4_ok

        # 8. Reasoning data isolation check (explicit flag if reasoning_samples present)
        reasoning_ids = set(manifest.get("reasoning_sample_ids", []))
        test_final_ids = {s["sample_id"] for s in by_split.get("test_final", [])}
        reasoning_ok = len(reasoning_ids & test_final_ids) == 0
        if not reasoning_ok:
            violations.append("Final test_final samples appear in reasoning_sample_ids.")
        checks["no_test_in_reasoning"] = reasoning_ok

        passed = len(violations) == 0
        return LeakageAuditReport(
            protocol=spec.protocol_id.value,
            manifest_hash=manifest_hash,
            passed=passed,
            checks=checks,
            violations=violations,
            warnings=warnings,
        )

    @classmethod
    def assert_clean(cls, manifest: Dict[str, Any], expected_protocol: str | None = None) -> LeakageAuditReport:
        if expected_protocol is not None and manifest.get("protocol") != expected_protocol:
            raise LeakageError(
                f"Protocol mismatch: manifest is '{manifest.get('protocol')}', expected '{expected_protocol}'."
            )
        report = cls.audit_manifest(manifest)
        if not report.passed:
            raise LeakageError(
                f"Leakage audit failed for protocol {report.protocol}: " + "; ".join(report.violations)
            )
        return report

