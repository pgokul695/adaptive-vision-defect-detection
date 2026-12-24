"""Base dataset adapter interface and shared file inspection utilities."""

from abc import ABC, abstractmethod
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from model.data.registry import CategoryRegistry, DefectRegistry, get_license_info
from model.data.schema import DatasetSampleMetadata


def compute_file_sha256(path: Path, chunk_size: int = 1 << 16) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def inspect_image_file(path: Path) -> Tuple[int, int, int]:
    """Verify image readability and return (width, height, channels).

    Raises Exception if the file is corrupt or unreadable.
    """
    with Image.open(path) as img:
        img.verify()
    with Image.open(path) as img:
        w, h = img.size
        mode = img.mode
        if mode in ("L", "1", "I", "F"):
            c = 1
        elif mode == "RGBA":
            c = 4
        else:
            c = 3
        return w, h, c


class BaseDatasetAdapter(ABC):
    """Abstract adapter scanning a dataset root into DatasetSampleMetadata records."""

    dataset_id: str = "base"
    dataset_version: str = "1.0"

    def __init__(
        self,
        root_dir: Path,
        category_registry: Optional[CategoryRegistry] = None,
        defect_registry: Optional[DefectRegistry] = None,
    ) -> None:
        self.root_dir = Path(root_dir).expanduser().resolve()
        self.category_registry = category_registry or CategoryRegistry()
        self.defect_registry = defect_registry or DefectRegistry()
        self.license_info = get_license_info(self.dataset_id)

    @abstractmethod
    def discover_categories(self) -> List[str]:
        """Return sorted list of valid category directories present under root_dir."""
        raise NotImplementedError

    @abstractmethod
    def scan_inventory(
        self,
        categories: Optional[List[str]] = None,
        compute_hashes: bool = True,
    ) -> Tuple[List[DatasetSampleMetadata], List[Dict[str, str]]]:
        """Scan dataset into normalized metadata records and corrupt-image reports."""
        raise NotImplementedError

