from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

IMAGE_SUFFIXES = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def convert_coatingvision_to_mvtec(
    source_root: Path | str,
    output_root: Path | str,
    *,
    train_good_ratio: float = 0.8,
    defect_type: str = "coating_defect",
) -> dict[str, object]:
    """Convert CoatingVision-like image/mask pairs into an MVTec/Anomalib folder layout."""
    source_root = Path(source_root)
    output_root = Path(output_root)
    image_paths = _find_images(source_root)
    pairs = [(image_path, _find_mask_for_image(source_root, image_path)) for image_path in image_paths]

    good_pairs = [(image, mask) for image, mask in pairs if mask is None or not _mask_has_defect(mask)]
    defect_pairs = [(image, mask) for image, mask in pairs if mask is not None and _mask_has_defect(mask)]

    _reset_output_dirs(output_root)
    train_count = max(1, math.ceil(len(good_pairs) * train_good_ratio)) if good_pairs else 0

    for image_path, _ in good_pairs[:train_count]:
        shutil.copy2(image_path, output_root / "train" / "good" / image_path.name)

    for image_path, _ in good_pairs[train_count:]:
        shutil.copy2(image_path, output_root / "test" / "good" / image_path.name)

    for image_path, mask_path in defect_pairs:
        assert mask_path is not None
        defect_image_dir = output_root / "test" / defect_type
        defect_image_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(image_path, defect_image_dir / image_path.name)
        _save_binary_mask(mask_path, output_root / "ground_truth" / defect_type / f"{image_path.stem}_mask.png")

    manifest: dict[str, object] = {
        "source_root": str(source_root),
        "output_root": str(output_root),
        "num_good": len(good_pairs),
        "num_defective": len(defect_pairs),
        "defect_types": [defect_type] if defect_pairs else [],
        "train_good": train_count,
        "test_good": max(0, len(good_pairs) - train_count),
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _find_images(source_root: Path) -> list[Path]:
    image_dirs = [source_root / name for name in ("images", "image", "Images", "JPEGImages") if (source_root / name).is_dir()]
    if not image_dirs:
        raise ValueError(
            f"No images/ directory under {source_root}. "
            "Pass the CoatingVision segmentation folder, e.g. data/raw/coatingvision/extracted/segmentation"
        )
    images: list[Path] = []
    for root in image_dirs:
        images.extend(
            path
            for path in root.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES and "mask" not in path.stem.lower()
        )
    return sorted(images)


def _find_mask_for_image(source_root: Path, image_path: Path) -> Path | None:
    mask_dirs = [source_root / name for name in ("masks", "mask", "Masks", "ground_truth", "annotations") if (source_root / name).is_dir()]
    candidate_names = [
        f"{image_path.stem}{suffix}" for suffix in IMAGE_SUFFIXES
    ] + [
        f"{image_path.stem}_mask{suffix}" for suffix in IMAGE_SUFFIXES
    ]
    for mask_dir in mask_dirs:
        for name in candidate_names:
            candidate = mask_dir / name
            if candidate.is_file():
                return candidate
    return None


def _mask_has_defect(mask_path: Path) -> bool:
    return bool((_load_binary_mask(mask_path) > 0).any())


def _load_binary_mask(mask_path: Path) -> np.ndarray:
    array = np.asarray(Image.open(mask_path))
    if array.ndim == 3:
        array = array.max(axis=2)
    return (array > 0).astype(np.uint8) * 255


def _save_binary_mask(mask_path: Path, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(_load_binary_mask(mask_path), mode="L").save(output_path)


def _reset_output_dirs(output_root: Path) -> None:
    for relative in ("train/good", "test/good", "test/coating_defect", "ground_truth/coating_defect"):
        target = output_root / relative
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True, exist_ok=True)
