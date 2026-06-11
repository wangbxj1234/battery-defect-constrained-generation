"""Library of real defect templates used as relocation sources.

A *template* is one real ``(defect image, GT mask, defect types)`` triple drawn from
the CoatingVision MVTec-style dataset. The augmentation agent relocates the template's
defect to a new position on a clean image, so the template provides:

- the **shape** of the defect (its binary mask),
- the real **texture/contrast** (used to compute the IoU ceiling and as the Kontext
  reference), and
- the **defect type** label (looked up from the CoatingVision classification CSV).

Templates are filtered by mask *area fraction* (the same convention used elsewhere in
the project) so huge-bbox-but-tiny-pixel annotations are excluded.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from battery_defect_lab.inpaint_adapter import (
    defect_image_path_for_mask,
    list_mask_paths,
    resize_mask_to_image,
)
from battery_defect_lab.kontext_prompts import DEFAULT_LABELS_CSV, lookup_reference_defect_types


@dataclass(frozen=True)
class Template:
    """A real defect source: paths + cached metadata (images loaded lazily)."""

    mask_path: Path
    defect_path: Path
    types: tuple[str, ...]
    mask_fraction: float
    bbox_fraction: float


@dataclass(frozen=True)
class TemplateAssets:
    """A template resized to a target image and cropped to its defect bounding box.

    ``defect_crop`` is RGB ``(h, w, 3)`` uint8; ``mask_crop`` is ``(h, w)`` uint8 with
    values in ``{0, 255}``. Both share the same ``(h, w)`` tight bounding box.
    """

    defect_crop: np.ndarray
    mask_crop: np.ndarray
    types: tuple[str, ...]
    source_mask_path: Path
    source_defect_path: Path


def _tight_bbox(mask_bool: np.ndarray) -> tuple[int, int, int, int]:
    rows = np.any(mask_bool, axis=1)
    cols = np.any(mask_bool, axis=0)
    if not rows.any() or not cols.any():
        raise ValueError("mask is empty; cannot compute bounding box")
    y0 = int(np.argmax(rows))
    y1 = int(len(rows) - np.argmax(rows[::-1]))
    x0 = int(np.argmax(cols))
    x1 = int(len(cols) - np.argmax(cols[::-1]))
    return y0, y1, x0, x1


def load_template_assets(template: Template, normal_size: tuple[int, int]) -> TemplateAssets:
    """Load a template, resize to ``normal_size`` (W, H), and crop to its defect bbox.

    The defect image is resized with BICUBIC and the mask with NEAREST, matching the
    existing Kontext reference pipeline, so generated textures stay consistent.
    """
    defect = Image.open(template.defect_path).convert("RGB").resize(normal_size, Image.BICUBIC)
    mask = resize_mask_to_image(Image.open(template.mask_path).convert("L"), normal_size)
    defect_arr = np.asarray(defect, dtype=np.uint8)
    mask_arr = np.asarray(mask, dtype=np.uint8)
    mask_bool = mask_arr > 0
    y0, y1, x0, x1 = _tight_bbox(mask_bool)
    defect_crop = defect_arr[y0:y1, x0:x1].copy()
    mask_crop = (mask_bool[y0:y1, x0:x1].astype(np.uint8)) * 255
    return TemplateAssets(
        defect_crop=defect_crop,
        mask_crop=mask_crop,
        types=template.types,
        source_mask_path=template.mask_path,
        source_defect_path=template.defect_path,
    )


class TemplateLibrary:
    """Indexes and samples real defect templates filtered by mask area fraction."""

    def __init__(self, templates: list[Template]) -> None:
        if not templates:
            raise ValueError("TemplateLibrary requires at least one template")
        self.templates = templates

    def __len__(self) -> int:
        return len(self.templates)

    @classmethod
    def from_roots(
        cls,
        *,
        mask_root: Path,
        defect_root: Path,
        labels_csv: Path = DEFAULT_LABELS_CSV,
        min_fraction: float = 0.002,
        max_fraction: float = 0.08,
        max_bbox_fraction: float = 0.5,
    ) -> "TemplateLibrary":
        """Build the library, keeping only relocatable defect templates.

        Templates are filtered by mask **area** fraction (``min_fraction`` ..
        ``max_fraction``) *and* by their tight **bounding-box** fraction
        (``max_bbox_fraction``). The bbox filter is essential: a long thin crack can
        occupy ~3% of pixels yet span almost the whole frame, leaving no room to
        translate -- excluding those keeps "change the position" meaningful.
        """
        templates: list[Template] = []
        for mask_path in list_mask_paths(mask_root):
            mask = np.asarray(Image.open(mask_path).convert("L"))
            mask_bool = mask > 0
            fraction = float(mask_bool.mean())
            if not (min_fraction <= fraction <= max_fraction):
                continue
            try:
                y0, y1, x0, x1 = _tight_bbox(mask_bool)
            except ValueError:
                continue
            bbox_fraction = float(((y1 - y0) * (x1 - x0)) / mask_bool.size)
            if bbox_fraction > max_bbox_fraction:
                continue
            try:
                defect_path = defect_image_path_for_mask(mask_path, defect_root)
            except FileNotFoundError:
                continue
            types = tuple(lookup_reference_defect_types(defect_path, labels_csv=labels_csv)) or ("unclassified",)
            templates.append(
                Template(
                    mask_path=mask_path,
                    defect_path=defect_path,
                    types=types,
                    mask_fraction=fraction,
                    bbox_fraction=bbox_fraction,
                )
            )
        if not templates:
            raise SystemExit(
                f"No usable defect templates found under {mask_root} "
                f"(min_fraction={min_fraction}, max_fraction={max_fraction}, "
                f"max_bbox_fraction={max_bbox_fraction})"
            )
        return cls(templates)

    def sample(self, rng: np.random.Generator) -> Template:
        index = int(rng.integers(0, len(self.templates)))
        return self.templates[index]
