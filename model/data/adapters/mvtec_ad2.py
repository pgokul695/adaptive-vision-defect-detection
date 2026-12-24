"""MVTec AD 2 dataset adapter (official structure + private test protection).

Official source: https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2
Note: Local MVTec AD 2 dataset is not currently present; adapter is unit-tested
against temporary fixtures and marked pending real-dataset verification.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from model.data.adapters.base import BaseDatasetAdapter, compute_file_sha256, inspect_image_file
from model.data.schema import DatasetSampleMetadata


class MVTecAD2Adapter(BaseDatasetAdapter):
    """Adapter for MVTec AD 2 directory layout.

    Supports:
      - train/good (official training)
      - validation/good (official validation)
      - test_public/{good, bad, ground_truth/bad} (public test with annotations)
      - test_private/ & test_private_mixed/ (private test with status='unknown', no fabricated masks)
      - Optional condition/lighting subdirectories or metadata
    """

    dataset_id = "mvtec_ad2"
    dataset_version = "2.0"

    IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

    def discover_categories(self) -> List[str]:
        if not self.root_dir.is_dir():
            raise FileNotFoundError(f"MVTec AD2 root directory not found: {self.root_dir}")
        cats = []
        for p in sorted(self.root_dir.iterdir()):
            if p.is_dir() and (p / "train" / "good").is_dir():
                cats.append(p.name)
        return cats

    def _iter_images_recursive(self, directory: Path) -> List[Tuple[Path, Optional[str]]]:
        """Return (image_path, condition_name) pairs, supporting optional condition subdirs."""
        if not directory.is_dir():
            return []
        results: List[Tuple[Path, Optional[str]]] = []
        for p in sorted(directory.rglob("*")):
            if p.is_file() and p.suffix.lower() in self.IMAGE_EXTS:
                rel = p.relative_to(directory)
                cond = rel.parts[0] if len(rel.parts) > 1 else None
                results.append((p, cond))
        return results

    def scan_inventory(
        self,
        categories: Optional[List[str]] = None,
        compute_hashes: bool = True,
    ) -> Tuple[List[DatasetSampleMetadata], List[Dict[str, str]]]:
        available = self.discover_categories()
        target_cats = sorted(categories) if categories is not None else available
        missing = [c for c in target_cats if c not in available]
        if missing:
            raise FileNotFoundError(f"AD2 categories not found under {self.root_dir}: {missing}")

        records: List[DatasetSampleMetadata] = []
        corrupt_reports: List[Dict[str, str]] = []

        for cat in target_cats:
            cat_dir = self.root_dir / cat
            cat_id = self.category_registry.get_id(self.dataset_id, cat)
            self.defect_registry.register_category_defects(self.dataset_id, cat, ["bad"])

            # 1. Official train/good
            for img_path, cond in self._iter_images_recursive(cat_dir / "train" / "good"):
                rec = self._build_record(
                    cat, cat_id, cat_dir, img_path, None, "train", "normal", "good", cond, compute_hashes, corrupt_reports
                )
                if rec:
                    records.append(rec)

            # 2. Official validation/good
            for img_path, cond in self._iter_images_recursive(cat_dir / "validation" / "good"):
                rec = self._build_record(
                    cat, cat_id, cat_dir, img_path, None, "validation", "normal", "good", cond, compute_hashes, corrupt_reports
                )
                if rec:
                    records.append(rec)

            # 3. Official test_public/good & test_public/bad
            pub_dir = cat_dir / "test_public"
            if pub_dir.is_dir():
                for img_path, cond in self._iter_images_recursive(pub_dir / "good"):
                    rec = self._build_record(
                        cat, cat_id, cat_dir, img_path, None, "test_public", "normal", "good", cond, compute_hashes, corrupt_reports
                    )
                    if rec:
                        records.append(rec)

                gt_bad = pub_dir / "ground_truth" / "bad"
                for img_path, cond in self._iter_images_recursive(pub_dir / "bad"):
                    mask_path: Optional[Path] = None
                    sub = gt_bad / cond if cond else gt_bad
                    for cand in (sub / f"{img_path.stem}_mask.png", sub / f"{img_path.stem}.png"):
                        if cand.is_file():
                            mask_path = cand
                            break
                    rec = self._build_record(
                        cat, cat_id, cat_dir, img_path, mask_path, "test_public", "anomalous", "bad", cond, compute_hashes, corrupt_reports
                    )
                    if rec:
                        records.append(rec)

            # 4. Official test_private & test_private_mixed (NO ground truth, never fabricate labels/masks)
            for priv_name in ("test_private", "test_private_mixed"):
                priv_dir = cat_dir / priv_name
                if priv_dir.is_dir():
                    for img_path, cond in self._iter_images_recursive(priv_dir):
                        rec = self._build_record(
                            cat, cat_id, cat_dir, img_path, None, priv_name, "unknown", "unknown", cond, compute_hashes, corrupt_reports
                        )
                        if rec:
                            records.append(rec)

        return records, corrupt_reports

    def _build_record(
        self,
        cat: str,
        cat_id: int,
        cat_dir: Path,
        img_path: Path,
        mask_path: Optional[Path],
        official_split: str,
        status: str,
        defect_type: str,
        condition: Optional[str],
        compute_hashes: bool,
        corrupt_reports: List[Dict[str, str]],
    ) -> Optional[DatasetSampleMetadata]:
        rel_img = str(img_path.relative_to(self.root_dir))
        try:
            w, h, c = inspect_image_file(img_path)
        except Exception as exc:
            corrupt_reports.append({"path": rel_img, "error": str(exc)})
            return None

        img_hash = compute_file_sha256(img_path) if compute_hashes else ""
        rel_mask: Optional[str] = None
        mask_hash: Optional[str] = None
        has_mask = False

        if mask_path is not None and mask_path.is_file():
            rel_mask = str(mask_path.relative_to(self.root_dir))
            has_mask = True
            if compute_hashes:
                mask_hash = compute_file_sha256(mask_path)

        rel_cat = str(img_path.relative_to(cat_dir))
        source_image_id = f"{self.dataset_id}:{cat}:{rel_cat}"
        defect_label_id = self.defect_registry.get_label_id(self.dataset_id, cat, defect_type)

        return DatasetSampleMetadata(
            sample_id=source_image_id,
            source_image_id=source_image_id,
            dataset_id=self.dataset_id,
            dataset_version=self.dataset_version,
            category=cat,
            category_id=cat_id,
            official_split=official_split,
            experimental_split="unassigned",
            image_path=rel_img,
            mask_path=rel_mask,
            status=status,
            defect_type=defect_type,
            defect_label_id=defect_label_id,
            width=w,
            height=h,
            channels=c,
            group_id=source_image_id,
            image_sha256=img_hash,
            mask_sha256=mask_hash,
            provenance=f"mvtec_ad2/{rel_img}",
            has_mask=has_mask,
            license=self.license_info.license_name,
            condition=condition,
        )

    @staticmethod
    def export_private_predictions(
        predictions: List[Dict[str, Any]],
        output_path: Path,
    ) -> Path:
        """Export formatted private test predictions locally without automatic submission."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "dataset": "mvtec_ad2",
            "auto_submitted": False,
            "num_predictions": len(predictions),
            "predictions": predictions,
        }
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return output_path

