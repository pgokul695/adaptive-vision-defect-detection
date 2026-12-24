"""Deterministic, immutable manifest and split manager for protocols P1..P4."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

from model.data.leakage import LeakageAuditor
from model.data.protocols import ProtocolID, get_protocol_spec
from model.data.schema import DatasetSampleMetadata


def _compute_manifest_hash(payload: Dict[str, Any]) -> str:
    """Compute deterministic SHA-256 over manifest contents (excluding manifest_hash itself)."""
    clean = {k: v for k, v in payload.items() if k != "manifest_hash"}
    encoded = json.dumps(clean, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _group_by_content_hash(records: Sequence[DatasetSampleMetadata]) -> List[List[DatasetSampleMetadata]]:
    """Group records sharing identical image_sha256 so duplicates never split apart."""
    groups: Dict[str, List[DatasetSampleMetadata]] = defaultdict(list)
    for r in sorted(records, key=lambda x: x.sample_id):
        key = r.image_sha256 if r.image_sha256 else r.group_id
        groups[key].append(r)
    return [groups[k] for k in sorted(groups.keys())]


class SplitManager:
    """Generates deterministic, leakage-safe manifests for P1, P2, P3, and P4."""

    MANIFEST_VERSION = "1.0"

    @staticmethod
    def _assign_groups(
        groups: List[List[DatasetSampleMetadata]],
        split_name: str,
        out_list: List[Dict[str, Any]],
    ) -> None:
        for grp in groups:
            for r in grp:
                d = r.to_dict()
                d["experimental_split"] = split_name
                out_list.append(d)

    @classmethod
    def build_p1_manifest(
        cls,
        records: List[DatasetSampleMetadata],
        seed: int = 42,
        val_ratio: float = 0.1,
        calib_ratio: float = 0.1,
        existing_manifest: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Build P1 Strict One-Class manifest.

        - Official train/good -> train_nominal / val_nominal / calib_nominal (unless AD2 validation/good exists,
          in which case official validation/good is used for val_nominal).
        - Official test & test_public -> test_final.
        - Official test_private* -> excluded from labeled test_final (kept as unassigned/private).
        """
        rng = random.Random(seed)
        existing_map = {
            s["sample_id"]: s["experimental_split"]
            for s in (existing_manifest or {}).get("samples", [])
        }

        assigned: List[Dict[str, Any]] = []
        by_cat: Dict[str, List[DatasetSampleMetadata]] = defaultdict(list)
        for r in records:
            by_cat[r.category].append(r)

        for cat in sorted(by_cat.keys()):
            cat_recs = by_cat[cat]
            train_normals = [r for r in cat_recs if r.official_split == "train" and r.status == "normal"]
            official_val_normals = [r for r in cat_recs if r.official_split == "validation" and r.status == "normal"]
            test_public = [r for r in cat_recs if r.official_split in ("test", "test_public")]

            # Preserve existing assignments if present
            new_train_normals = [r for r in train_normals if r.sample_id not in existing_map]
            for r in train_normals:
                if r.sample_id in existing_map:
                    d = r.to_dict()
                    d["experimental_split"] = existing_map[r.sample_id]
                    assigned.append(d)

            groups = _group_by_content_hash(new_train_normals)
            rng.shuffle(groups)
            n = len(groups)
            n_calib = max(1, int(round(n * calib_ratio))) if n >= 5 else 0
            n_val = 0 if official_val_normals else (max(1, int(round(n * val_ratio))) if n >= 5 else 0)

            calib_g = groups[:n_calib]
            val_g = groups[n_calib : n_calib + n_val]
            train_g = groups[n_calib + n_val :]

            cls._assign_groups(train_g, "train_nominal", assigned)
            cls._assign_groups(val_g, "val_nominal", assigned)
            cls._assign_groups(calib_g, "calib_nominal", assigned)

            if official_val_normals:
                cls._assign_groups(_group_by_content_hash(official_val_normals), "val_nominal", assigned)

            cls._assign_groups(_group_by_content_hash(test_public), "test_final", assigned)

        return cls._finalize_manifest(
            protocol=ProtocolID.P1_ONE_CLASS,
            records=records,
            assigned=assigned,
            seed=seed,
            split_config={"val_ratio": val_ratio, "calib_ratio": calib_ratio},
        )

    @classmethod
    def build_p2_manifest(
        cls,
        records: List[DatasetSampleMetadata],
        budget_per_defect: int = 3,
        seed: int = 42,
        val_ratio: float = 0.1,
        calib_ratio: float = 0.1,
    ) -> Dict[str, Any]:
        """Build P2 Few-Shot Supervised Anomaly Detection manifest."""
        rng = random.Random(seed)
        assigned: List[Dict[str, Any]] = []
        feasibility_notes: List[str] = []

        by_cat: Dict[str, List[DatasetSampleMetadata]] = defaultdict(list)
        for r in records:
            by_cat[r.category].append(r)

        for cat in sorted(by_cat.keys()):
            cat_recs = by_cat[cat]
            train_normals = [r for r in cat_recs if r.official_split == "train" and r.status == "normal"]
            groups = _group_by_content_hash(train_normals)
            rng.shuffle(groups)
            n = len(groups)
            n_calib = max(1, int(round(n * calib_ratio))) if n >= 5 else 0
            n_val = max(1, int(round(n * val_ratio))) if n >= 5 else 0
            cls._assign_groups(groups[:n_calib], "calib_nominal", assigned)
            cls._assign_groups(groups[n_calib : n_calib + n_val], "val_nominal", assigned)
            cls._assign_groups(groups[n_calib + n_val :], "train_nominal", assigned)

            # Test normals stay strictly in test_final
            test_normals = [r for r in cat_recs if r.official_split in ("test", "test_public") and r.status == "normal"]
            cls._assign_groups(_group_by_content_hash(test_normals), "test_final", assigned)

            # Partition anomalies per defect type
            by_def: Dict[str, List[DatasetSampleMetadata]] = defaultdict(list)
            for r in cat_recs:
                if r.official_split in ("test", "test_public") and r.status == "anomalous":
                    by_def[r.defect_type].append(r)

            for dtype in sorted(by_def.keys()):
                d_groups = _group_by_content_hash(by_def[dtype])
                rng.shuffle(d_groups)
                if len(d_groups) < budget_per_defect + 2:
                    # Reduce adapt budget so val/calib/test_final still have samples
                    eff_budget = max(1, len(d_groups) // 3)
                    feasibility_notes.append(
                        f"{cat}/{dtype}: requested budget={budget_per_defect}, only {len(d_groups)} groups; reduced to {eff_budget}."
                    )
                else:
                    eff_budget = budget_per_defect

                adapt_g = d_groups[:eff_budget]
                rem = d_groups[eff_budget:]
                n_val_a = 1 if len(rem) >= 3 else 0
                n_cal_a = 1 if len(rem) >= 4 else 0
                val_g = rem[:n_val_a]
                cal_g = rem[n_val_a : n_val_a + n_cal_a]
                test_g = rem[n_val_a + n_cal_a :]

                cls._assign_groups(adapt_g, "adapt_anomaly", assigned)
                cls._assign_groups(val_g, "val_anomaly", assigned)
                cls._assign_groups(cal_g, "calib_anomaly", assigned)
                cls._assign_groups(test_g, "test_final", assigned)

        return cls._finalize_manifest(
            protocol=ProtocolID.P2_FEW_SHOT,
            records=records,
            assigned=assigned,
            seed=seed,
            split_config={"budget_per_defect": budget_per_defect, "val_ratio": val_ratio, "calib_ratio": calib_ratio},
            extra={"feasibility_notes": feasibility_notes},
        )

    @classmethod
    def build_p3_manifest(
        cls,
        records: List[DatasetSampleMetadata],
        seed: int = 42,
        train_ratio: float = 0.6,
        val_ratio: float = 0.2,
    ) -> Dict[str, Any]:
        """Build P3 Supervised Defect Subclassification manifest (stratified, group-aware)."""
        rng = random.Random(seed)
        assigned: List[Dict[str, Any]] = []

        by_cat_def: Dict[Tuple[str, str], List[DatasetSampleMetadata]] = defaultdict(list)
        for r in records:
            if r.status == "anomalous":
                by_cat_def[(r.category, r.defect_type)].append(r)

        for key in sorted(by_cat_def.keys()):
            d_groups = _group_by_content_hash(by_cat_def[key])
            rng.shuffle(d_groups)
            n = len(d_groups)
            n_train = max(1, int(round(n * train_ratio)))
            n_val = max(1, int(round(n * val_ratio))) if n - n_train >= 2 else 0
            if n - n_train - n_val < 1 and n >= 3:
                n_train = max(1, n_train - 1)
            cls._assign_groups(d_groups[:n_train], "train_defect", assigned)
            cls._assign_groups(d_groups[n_train : n_train + n_val], "val_defect", assigned)
            cls._assign_groups(d_groups[n_train + n_val :], "test_final", assigned)

        return cls._finalize_manifest(
            protocol=ProtocolID.P3_SUBCLASSIFICATION,
            records=records,
            assigned=assigned,
            seed=seed,
            split_config={"train_ratio": train_ratio, "val_ratio": val_ratio},
        )

    @classmethod
    def build_p4_manifest(
        cls,
        records: List[DatasetSampleMetadata],
        seen_categories: Sequence[str],
        dev_categories: Sequence[str],
        eval_categories: Sequence[str],
        few_shot_k: int = 5,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Build P4 Cross-Category Generalization & Few-Shot SKU Adaptation manifest."""
        seen_set = set(seen_categories)
        dev_set = set(dev_categories)
        eval_set = set(eval_categories)
        if (seen_set & dev_set) or (seen_set & eval_set) or (dev_set & eval_set):
            raise ValueError("P4 requires strictly disjoint seen, dev, and eval category sets.")

        rng = random.Random(seed)
        assigned: List[Dict[str, Any]] = []

        for cat in sorted(seen_set | dev_set | eval_set):
            cat_recs = [r for r in records if r.category == cat]
            train_normals = _group_by_content_hash([r for r in cat_recs if r.official_split == "train" and r.status == "normal"])
            test_all = _group_by_content_hash([r for r in cat_recs if r.official_split in ("test", "test_public")])
            rng.shuffle(train_normals)

            if cat in seen_set:
                n_val = max(1, int(round(len(train_normals) * 0.1))) if len(train_normals) >= 5 else 0
                cls._assign_groups(train_normals[:n_val], "seen_val", assigned)
                cls._assign_groups(train_normals[n_val:], "seen_train", assigned)
            elif cat in dev_set:
                cls._assign_groups(train_normals[:few_shot_k], "dev_support", assigned)
                cls._assign_groups(test_all, "dev_query", assigned)
            elif cat in eval_set:
                cls._assign_groups(train_normals[:few_shot_k], "eval_support", assigned)
                cls._assign_groups(test_all, "eval_query", assigned)

        return cls._finalize_manifest(
            protocol=ProtocolID.P4_CROSS_CATEGORY,
            records=records,
            assigned=assigned,
            seed=seed,
            split_config={
                "seen_categories": sorted(seen_set),
                "dev_categories": sorted(dev_set),
                "eval_categories": sorted(eval_set),
                "few_shot_k": few_shot_k,
            },
        )

    @classmethod
    def _finalize_manifest(
        cls,
        protocol: ProtocolID,
        records: Sequence[DatasetSampleMetadata],
        assigned: List[Dict[str, Any]],
        seed: int,
        split_config: Dict[str, Any],
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        assigned_sorted = sorted(assigned, key=lambda s: (s["experimental_split"], s["sample_id"]))
        inv_hash = hashlib.sha256(
            json.dumps(sorted(r.sample_id for r in records)).encode("utf-8")
        ).hexdigest()

        split_counts: Dict[str, int] = defaultdict(int)
        group_counts: Dict[str, int] = defaultdict(int)
        seen_groups: Dict[str, set] = defaultdict(set)
        for s in assigned_sorted:
            sp = s["experimental_split"]
            split_counts[sp] += 1
            seen_groups[sp].add(s["group_id"])
        for sp, gs in seen_groups.items():
            group_counts[sp] = len(gs)

        spec = get_protocol_spec(protocol)
        manifest: Dict[str, Any] = {
            "manifest_version": cls.MANIFEST_VERSION,
            "protocol": spec.protocol_id.value,
            "protocol_version": spec.version,
            "dataset_id": records[0].dataset_id if records else "unknown",
            "inventory_fingerprint": inv_hash,
            "seed": seed,
            "split_config": split_config,
            "split_counts": dict(split_counts),
            "group_counts": dict(group_counts),
            "samples": assigned_sorted,
        }
        if extra:
            manifest.update(extra)
        manifest["manifest_hash"] = _compute_manifest_hash(manifest)
        LeakageAuditor.assert_clean(manifest, expected_protocol=spec.protocol_id.value)
        return manifest

    @staticmethod
    def save_manifest(manifest: Dict[str, Any], path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return path

    @staticmethod
    def load_manifest(path: Path) -> Dict[str, Any]:
        return json.loads(Path(path).read_text(encoding="utf-8"))

