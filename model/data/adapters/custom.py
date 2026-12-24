"""Adapter for custom industrial datasets and user-created SKU datasets."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

from model.data.adapters.base import BaseDatasetAdapter, compute_file_sha256, inspect_image_file
from model.data.schema import DatasetSampleMetadata


class CustomSKUDatasetAdapter(BaseDatasetAdapter):
    """Flexible adapter for custom / user-created SKU datasets.

    Expected layout per category/SKU:
      <root>/<category>/
        ├── normal/*.png|jpg        (or train/good/)
        ├── anomalous/<defect>/*.png|jpg  (optional)
        ├── ground_truth/<defect>/*_mask.png (optional)
        └── unlabeled/*.png|jpg     (optional, status='unknown')
    """

    IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")

    def __init__(
        self,
        root_dir: Path,
        dataset_id: str = "sku",
        dataset_version: str = "1.0",
        **kwargs,
    ) -> None:
        self.dataset_id = dataset_id
        self.dataset_version = dataset_version
        super().__init__(root_dir=root_dir, **kwargs)

    def discover_categories(self) -> List[str]:
        if not self.root_dir.is_dir():
            raise FileNotFoundError(f"Custom/SKU root not found: {self.root_dir}")
        return sorted(p.name for p in self.root_dir.iterdir() if p.is_dir())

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
        records: List[DatasetSampleMetadata] = []
        corrupt_reports: List[Dict[str, str]] = []

        for cat in target_cats:
            cat_dir = self.root_dir / cat
            cat_id = self.category_registry.get_id(self.dataset_id, cat)

            # Normal images
            for norm_dir in (cat_dir / "normal", cat_dir / "train" / "good"):
                for img_path in self._iter_images(norm_dir):
                    rec = self._build(cat, cat_id, cat_dir, img_path, None, "train", "normal", "good", compute_hashes, corrupt_reports)
                    if rec:
                        records.append(rec)

            # Anomalous images
            anom_root = cat_dir / "anomalous"
            gt_root = cat_dir / "ground_truth"
            if anom_root.is_dir():
                defects = [d.name for d in sorted(anom_root.iterdir()) if d.is_dir()]
                self.defect_registry.register_category_defects(self.dataset_id, cat, defects)
                for d_dir in sorted(anom_root.iterdir()):
                    if not d_dir.is_dir():
                        continue
                    for img_path in self._iter_images(d_dir):
                        mask_path = None
                        for cand in (gt_root / d_dir.name / f"{img_path.stem}_mask.png", gt_root / d_dir.name / f"{img_path.stem}.png"):
                            if cand.is_file():
                                mask_path = cand
                                break
                        rec = self._build(cat, cat_id, cat_dir, img_path, mask_path, "test", "anomalous", d_dir.name, compute_hashes, corrupt_reports)
                        if rec:
                            records.append(rec)

            # Unlabeled images
            for img_path in self._iter_images(cat_dir / "unlabeled"):
                rec = self._build(cat, cat_id, cat_dir, img_path, None, "unlabeled", "unknown", "unknown", compute_hashes, corrupt_reports)
                if rec:
                    records.append(rec)

        return records, corrupt_reports

    def _build(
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
        rel_mask = str(mask_path.relative_to(self.root_dir)) if (mask_path and mask_path.is_file()) else None
        mask_hash = compute_file_sha256(mask_path) if (rel_mask and compute_hashes and mask_path) else None
        rel_cat = str(img_path.relative_to(cat_dir))
        src_id = f"{self.dataset_id}:{cat}:{rel_cat}"
        return DatasetSampleMetadata(
            sample_id=src_id,
            source_image_id=src_id,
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
            defect_label_id=self.defect_registry.get_label_id(self.dataset_id, cat, defect_type),
            width=w,
            height=h,
            channels=c,
            group_id=src_id,
            image_sha256=img_hash,
            mask_sha256=mask_hash,
            provenance=f"{self.dataset_id}/{rel_img}",
            has_mask=rel_mask is not None,
            license=self.license_info.license_name,
            condition=None,
        )

