"""Relocate a real defect template to a new position on a clean image.

The sampler takes a tight ``TemplateAssets`` crop, optionally flips/rotates it (90-degree
steps only, so no resampling artifacts), then translates it to a uniformly random
in-bounds position. It returns:

- ``placed_mask``  -- full-size binary mask at the new location (the label seed),
- ``placed_reference`` -- the clean image with the real defect crop hard-pasted at the
  new location. This feeds *both* the IoU ceiling (``composite[mask] = reference[mask]``)
  and the Kontext reference/IP-adapter condition, keeping the agent's calibration valid.

Placement is "anywhere" (uniform), with diversity control so the N variants of one clean
image are not near-duplicates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class PlacementError(RuntimeError):
    """Raised when a transformed template cannot be placed within image bounds."""


@dataclass(frozen=True)
class PlacedDefect:
    placed_mask: np.ndarray  # (H, W) uint8 in {0, 255}
    placed_reference: np.ndarray  # (H, W, 3) uint8
    bbox: tuple[int, int, int, int]  # x0, y0, w, h (pixels)
    transform: dict[str, int | bool]
    types: tuple[str, ...]

    @property
    def center(self) -> tuple[float, float]:
        x0, y0, w, h = self.bbox
        return (x0 + w / 2.0, y0 + h / 2.0)


def _apply_transform(
    crop: np.ndarray,
    mask: np.ndarray,
    *,
    rot_k: int,
    flip_h: bool,
    flip_v: bool,
) -> tuple[np.ndarray, np.ndarray]:
    if flip_h:
        crop = np.flip(crop, axis=1)
        mask = np.flip(mask, axis=1)
    if flip_v:
        crop = np.flip(crop, axis=0)
        mask = np.flip(mask, axis=0)
    if rot_k % 4:
        crop = np.rot90(crop, k=rot_k, axes=(0, 1))
        mask = np.rot90(mask, k=rot_k, axes=(0, 1))
    return np.ascontiguousarray(crop), np.ascontiguousarray(mask)


class MaskPlacementSampler:
    """Samples a new in-bounds position (and optional flip/rot90) for a template."""

    def __init__(
        self,
        *,
        enable_rotation: bool = True,
        enable_flip: bool = True,
        max_tries: int = 20,
    ) -> None:
        self.enable_rotation = enable_rotation
        self.enable_flip = enable_flip
        self.max_tries = max_tries

    def sample(
        self,
        *,
        clean_rgb: np.ndarray,
        defect_crop: np.ndarray,
        mask_crop: np.ndarray,
        types: tuple[str, ...],
        rng: np.random.Generator,
    ) -> PlacedDefect:
        if clean_rgb.ndim != 3 or clean_rgb.shape[2] != 3:
            raise ValueError("clean_rgb must be an (H, W, 3) RGB array")
        height, width = clean_rgb.shape[:2]

        last_error: PlacementError | None = None
        for _ in range(self.max_tries):
            rot_k = int(rng.integers(0, 4)) if self.enable_rotation else 0
            flip_h = bool(rng.integers(0, 2)) if self.enable_flip else False
            flip_v = bool(rng.integers(0, 2)) if self.enable_flip else False
            crop_t, mask_t = _apply_transform(
                defect_crop, mask_crop, rot_k=rot_k, flip_h=flip_h, flip_v=flip_v
            )
            ch, cw = mask_t.shape[:2]
            if ch > height or cw > width:
                last_error = PlacementError(
                    f"transformed template {cw}x{ch} does not fit image {width}x{height}"
                )
                continue
            x0 = int(rng.integers(0, width - cw + 1))
            y0 = int(rng.integers(0, height - ch + 1))

            placed_mask = np.zeros((height, width), dtype=np.uint8)
            placed_mask[y0 : y0 + ch, x0 : x0 + cw] = mask_t

            placed_reference = clean_rgb.copy()
            region = placed_reference[y0 : y0 + ch, x0 : x0 + cw]
            mask_bool = mask_t > 0
            region[mask_bool] = crop_t[mask_bool]

            return PlacedDefect(
                placed_mask=placed_mask,
                placed_reference=placed_reference,
                bbox=(x0, y0, cw, ch),
                transform={"rot_k": rot_k, "flip_h": flip_h, "flip_v": flip_v},
                types=types,
            )
        raise last_error or PlacementError("could not place template within bounds")


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    a_bool = a > 0
    b_bool = b > 0
    union = int((a_bool | b_bool).sum())
    if union == 0:
        return 0.0
    return float((a_bool & b_bool).sum()) / float(union)


def placement_diversity_ok(
    candidate: PlacedDefect,
    accepted: list[PlacedDefect],
    *,
    min_center_distance: float,
    max_mask_iou: float,
) -> bool:
    """True when ``candidate`` is sufficiently distinct from all accepted placements."""
    cx, cy = candidate.center
    for other in accepted:
        ox, oy = other.center
        distance = float(np.hypot(cx - ox, cy - oy))
        if distance < min_center_distance:
            return False
        if _mask_iou(candidate.placed_mask, other.placed_mask) > max_mask_iou:
            return False
    return True
