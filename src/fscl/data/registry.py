"""Dataset registry, scanning, validation and version fingerprinting.

A dataset is a list of :class:`ImageRecord` (relative path, class name, group). ``group``
is the coarser unit used for leakage-free splitting: for MVTec AD it is the object
category (``bottle``, ``cable``…), so all defect types of one product end up on the same
side of a base/novel split. Only registered dataset names can be loaded; callers (CLI,
API) never pass filesystem paths.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from fscl.utils import data_dir

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}


class DatasetError(ValueError):
    """Raised for missing, empty or malformed datasets."""


@dataclass(frozen=True)
class ImageRecord:
    rel_path: str
    label: str  # globally unique class name, e.g. "bottle/broken_large"
    group: str  # splitting unit, e.g. "bottle"


@dataclass(frozen=True)
class Dataset:
    name: str
    root: Path
    records: tuple[ImageRecord, ...]
    license: str

    @property
    def classes(self) -> list[str]:
        return sorted({r.label for r in self.records})

    @property
    def groups(self) -> list[str]:
        return sorted({r.group for r in self.records})

    def class_counts(self) -> dict[str, int]:
        return dict(sorted(Counter(r.label for r in self.records).items()))

    def fingerprint(self) -> str:
        """Content-addressed version id: hash of (path, size, label) for every record."""
        h = hashlib.sha256()
        for r in sorted(self.records, key=lambda r: r.rel_path):
            size = (self.root / r.rel_path).stat().st_size
            h.update(f"{r.rel_path}|{size}|{r.label}\n".encode())
        return h.hexdigest()[:16]

    def statistics(self) -> dict[str, object]:
        counts = self.class_counts()
        per_group = Counter(r.group for r in self.records)
        vals = list(counts.values())
        return {
            "name": self.name,
            "images": len(self.records),
            "classes": len(counts),
            "groups": len(per_group),
            "min_per_class": min(vals),
            "max_per_class": max(vals),
            "median_per_class": sorted(vals)[len(vals) // 2],
            "images_per_group": dict(sorted(per_group.items())),
            "license": self.license,
        }


def _scan_two_level(root: Path, *, grouped: bool) -> list[ImageRecord]:
    """``root/<group>/<class>/<img>`` (grouped) or ``root/<class>/<img>``."""
    if not root.is_dir():
        raise DatasetError(f"dataset directory not found: {root} (run `fscl data download`)")
    records: list[ImageRecord] = []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in IMAGE_SUFFIXES or not path.is_file():
            continue
        rel = path.relative_to(root)
        if grouped:
            if len(rel.parts) != 3:
                raise DatasetError(f"unexpected layout: {rel}")
            group, cls, _ = rel.parts
            records.append(ImageRecord(rel.as_posix(), f"{group}/{cls}", group))
        else:
            if len(rel.parts) != 2:
                raise DatasetError(f"unexpected layout: {rel}")
            cls, _ = rel.parts
            records.append(ImageRecord(rel.as_posix(), cls, "all"))
    return records


def _load_mvtec(root: Path) -> list[ImageRecord]:
    return _scan_two_level(root, grouped=True)


def _load_neu(root: Path) -> list[ImageRecord]:
    return _scan_two_level(root, grouped=False)


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    subdir: str  # dataset directory (holds SOURCE.json)
    image_subdir: str  # images root, relative to ``subdir``
    loader: Callable[[Path], list[ImageRecord]]
    license: str
    description: str


REGISTRY: dict[str, DatasetSpec] = {
    "mvtec_ad": DatasetSpec(
        "mvtec_ad",
        "raw/mvtec_ad",
        "",
        _load_mvtec,
        "CC BY-NC-SA 4.0",
        "MVTec AD anomalous test images; classes are the 73 (category, defect type) pairs.",
    ),
    "neu_cls": DatasetSpec(
        "neu_cls",
        "raw/neu_cls",
        "images",
        _load_neu,
        "research use (not stated by distributor)",
        "NEU-CLS hot-rolled steel strip surface defects, 6 classes x 300 grayscale images.",
    ),
}


def register(spec: DatasetSpec) -> None:
    if spec.name in REGISTRY:
        raise DatasetError(f"dataset already registered: {spec.name}")
    REGISTRY[spec.name] = spec


def validate_records(records: list[ImageRecord], min_per_class: int = 1) -> None:
    if not records:
        raise DatasetError("dataset is empty")
    for r in records:
        if not r.label or "/" in r.group or ".." in r.rel_path:
            raise DatasetError(f"invalid record: {r}")
    counts = Counter(r.label for r in records)
    small = {c: n for c, n in counts.items() if n < min_per_class}
    if small:
        raise DatasetError(f"classes below minimum size {min_per_class}: {small}")
    if len({r.rel_path for r in records}) != len(records):
        raise DatasetError("duplicate image paths")


def load_dataset(name: str, root: Path | None = None) -> Dataset:
    if name not in REGISTRY:
        raise DatasetError(f"unknown dataset {name!r}; registered: {sorted(REGISTRY)}")
    spec = REGISTRY[name]
    images_root = (root or data_dir()) / spec.subdir / spec.image_subdir
    records = spec.loader(images_root)
    validate_records(records)
    return Dataset(name, images_root, tuple(records), spec.license)


def source_manifest(name: str, root: Path | None = None) -> dict[str, object]:
    path = (root or data_dir()) / REGISTRY[name].subdir / "SOURCE.json"
    return json.loads(path.read_text()) if path.exists() else {}
