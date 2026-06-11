"""Feathered seam blending (Approach B generation-side realism lever).

FLUX Kontext inpainting can leave a faint boundary halo or a hard paste edge between the
edited mask region and the surrounding coating. ``feather_composite`` removes that seam by
alpha-compositing the generated image over the clean image with a soft mask: the interior
of the defect mask stays fully generated, a thin boundary ring ramps smoothly toward the
clean image, and everything outside the mask is forced back to clean (so any bleed past the
mask disappears). The actual defect lives in the mask interior, so a small feather (a few
pixels) cleans the seam without erasing the defect.

The blended result is fed back through the agent's three rulers + realism gate, so if the
feather ever weakens the defect below the IoU target the closed loop simply escalates --
the blend is a safe, self-correcting post-step.
"""

from __future__ import annotations

import numpy as np


def _binary(mask: np.ndarray) -> np.ndarray:
    array = np.asarray(mask)
    if array.ndim == 3:
        array = array.max(axis=2)
    return array > 0


def feather_alpha(mask: np.ndarray, feather_px: int) -> np.ndarray:
    """Soft alpha in [0, 1]: 1 deep inside the mask, ramping to 0 at/just outside the edge."""
    mask_bool = _binary(mask)
    if feather_px <= 0:
        return mask_bool.astype(np.float32)
    from scipy.ndimage import distance_transform_edt  # noqa: PLC0415

    dist_inside = distance_transform_edt(mask_bool)
    alpha = np.clip(dist_inside / float(feather_px), 0.0, 1.0)
    return alpha.astype(np.float32)


def feather_composite(
    generated: np.ndarray,
    clean: np.ndarray,
    mask: np.ndarray,
    *,
    feather_px: int = 5,
) -> np.ndarray:
    """Composite ``generated`` over ``clean`` using a feathered defect mask.

    Returns an ``(H, W, 3)`` uint8 RGB array. Interior of the mask = generated; a
    ``feather_px`` ring at the boundary blends to clean; outside the mask = clean.
    """
    gen = np.asarray(generated, dtype=np.float32)
    base = np.asarray(clean, dtype=np.float32)
    if gen.ndim == 2:
        gen = np.stack([gen] * 3, axis=-1)
    if base.ndim == 2:
        base = np.stack([base] * 3, axis=-1)
    if gen.shape != base.shape:
        raise ValueError("generated and clean must share the same shape")

    alpha = feather_alpha(mask, feather_px)[:, :, None]
    blended = alpha * gen + (1.0 - alpha) * base
    return np.clip(blended, 0, 255).astype(np.uint8)
