"""MVTec Anomaly Detection (AD1) dataset adapter supporting all 15 categories."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

from model.data.adapters.base import BaseDatasetAdapter, compute_file_sha256, inspect_image_file
from model.data.schema import DatasetSampleMetadata


class MVTecAD1Adapter(BaseDatasetAdapter):
    """Adapter for MVTec AD (AD1) directory layout.

    Validates directory structure dynamically rather than hardcoding counts.
    """

    dataset_id = "mvtec_ad1"
    dataset_version = "1.0"

    IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

    def discover_categories(self) -> List[str]:
        if not self.root_dir.is_dir():
            raise FileNotFoundError(f"MVTec AD1 root directory not found: {self.root_dir}")
        cats = []
        for p in sorted(self.root_dir.iterdir()):
            if p.is_dir() and (p / "train" / "good").is_dir() and (p / "test").is_dir():
                cats.append(p.name)
        return cats

    def _iter_images(self, directory: Path) -> List[Path]:
        if not directory.is_dir():
            return []
        return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in self.IMAGE_EXTS)

    def scan_inventory(
        self,
        categories: Optional[List[str]] = None,
        compute_hashes: bool = True,
    ) -> Tuple[List[DatasetSampleMetadata], List[Dict[str, str]]]:
        available = self.discover_categories()
        target_cats = sorted(categories) if categories is not None else available
        missing = [c for c in target_cats if c not in available]
        if missing:
            raise FileNotFoundError(f"Categories not found under {self.root_dir}: {missing}")

        records: List[DatasetSampleMetadata] = []
        corrupt_reports: List[Dict[str, str]] = []

        for cat in target_cats:
            cat_dir = self.root_dir / cat
            cat_id = self.category_registry.get_id(self.dataset_id, cat)

            # Discover defect types from test/ subdirectories
            test_dir = cat_dir / "test"
            defect_types = [d.name for d in sorted(test_dir.iterdir()) if d.is_dir() and d.name != "good"]
            self.defect_registry.register_category_defects(self.dataset_id, cat, defect_types)

            # 1. Official train/good
            for img_path in self._iter_images(cat_dir / "train" / "good"):
                rec = self._build_record(
                    cat=cat,
                    cat_id=cat_id,
                    cat_dir=cat_dir,
                    img_path=img_path,
                    mask_path=None,
                    official_split="train",
                    status="normal",
                    defect_type="good",
                    compute_hashes=compute_hashes,
                    corrupt_reports=corrupt_reports,
                )
                if rec is not None:
                    records.append(rec)

            # 2. Official test/good and test/<defect_type>
            gt_dir = cat_dir / "ground_truth"
            for sub_dir in sorted(test_dir.iterdir()):
                if not sub_dir.is_dir():
                    continue
                d_name = sub_dir.name
                is_good = d_name == "good"
                for img_path in self._iter_images(sub_dir):
                    mask_path: Optional[Path] = None
                    if not is_good:
                        cand1 = gt_dir / d_name / f"{img_path.stem}_mask.png"
                        cand2 = gt_dir / d_name / f"{img_path.stem}.png"
                        if cand1.is_file():
                            mask_path = cand1
                        elif cand2.is_file():
                            mask_path = cand2

                    rec = self._build_record(
                        cat=cat,
                        cat_id=cat_id,
                        cat_dir=cat_dir,
                        img_path=img_path,
                        mask_path=mask_path,
                        official_split="test",
                        status="normal" if is_good else "anomalous",
                        defect_type="good" if is_good else d_name,
                        compute_hashes=compute_hashes,
                        corrupt_reports=corrupt_reports,
                    )
                    if rec is not None:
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
        sample_id = f"{source_image_id}"
        defect_label_id = self.defect_registry.get_label_id(self.dataset_id, cat, defect_type)

        return DatasetSampleMetadata(
            sample_id=sample_id,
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
            provenance=f"mvtec_ad1/{rel_img}",
            has_mask=has_mask,
            license=self.license_info.license_name,
            condition=None,
        )

