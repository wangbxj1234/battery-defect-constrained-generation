"""Realism / detectability gate applied after the agent's three rulers accept.

The prompt agent already enforces position (diff-IoU), visibility (inside_mae), and
structure (outside_ssim). This gate adds two augmentation-specific safety checks:

1. **Detectability** -- a normal-only :class:`LightweightPatchDetector` (fit on clean
   images) must flag the inside-mask region. We require both a robust normalized **peak**
   inside the mask and a scale-free **contrast ratio** (mean raw anomaly score inside vs
   outside), so the placed defect is genuinely anomalous and useful as training data.
2. **Seam continuity** -- the edit must not bleed past the mask: the mean absolute
   difference between the generated and clean image in a thin ring *just outside* the
   mask must stay below a threshold, ruling out obvious paste halos.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from battery_defect_lab.lightweight_detector import LightweightPatchDetector


@dataclass(frozen=True)
class RealismResult:
    passed: bool
    inside_peak_score: float
    contrast_ratio: float
    inside_mean_raw: float
    outside_mean_raw: float
    seam_mae: float
    reasons: tuple[str, ...]
    lpips: float | None = None

    def to_dict(self) -> dict[str, float | bool | list[str] | None]:
        return {
            "passed": bool(self.passed),
            "inside_peak_score": round(float(self.inside_peak_score), 6),
            "contrast_ratio": round(float(self.contrast_ratio), 6),
            "inside_mean_raw": round(float(self.inside_mean_raw), 6),
            "outside_mean_raw": round(float(self.outside_mean_raw), 6),
            "seam_mae": round(float(self.seam_mae), 6),
            "lpips": (round(float(self.lpips), 6) if self.lpips is not None else None),
            "reasons": list(self.reasons),
        }


def _to_gray_uint8(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim == 3:
        gray = 0.299 * array[:, :, 0] + 0.587 * array[:, :, 1] + 0.114 * array[:, :, 2]
        return gray.astype(np.uint8)
    return array.astype(np.uint8)


def _binary(mask: np.ndarray) -> np.ndarray:
    array = np.asarray(mask)
    if array.ndim == 3:
        array = array.max(axis=2)
    return array > 0


def _dilate(mask_bool: np.ndarray, iterations: int) -> np.ndarray:
    out = mask_bool.copy()
    for _ in range(max(0, iterations)):
        shifted = out.copy()
        shifted[1:, :] |= out[:-1, :]
        shifted[:-1, :] |= out[1:, :]
        shifted[:, 1:] |= out[:, :-1]
        shifted[:, :-1] |= out[:, 1:]
        out = shifted
    return out


class RealismGate:
    """Detectability + seam check for a placed-defect variant."""

    def __init__(
        self,
        detector: LightweightPatchDetector,
        *,
        min_inside_peak_score: float = 0.45,
        min_contrast_ratio: float = 1.5,
        max_seam_mae: float = 14.0,
        seam_radius: int = 4,
        max_lpips: float | None = None,
    ) -> None:
        self.detector = detector
        self.min_inside_peak_score = min_inside_peak_score
        self.min_contrast_ratio = min_contrast_ratio
        self.max_seam_mae = max_seam_mae
        self.seam_radius = seam_radius
        self.max_lpips = max_lpips

    def _resize_to_detector(self, generated_gray: np.ndarray) -> tuple[np.ndarray, bool]:
        target = self.detector.mean_.shape[:2] if self.detector.mean_ is not None else None
        if target is None or generated_gray.shape[:2] == target:
            return generated_gray, False
        resized = np.asarray(
            Image.fromarray(generated_gray).resize((target[1], target[0]), Image.BILINEAR)
        )
        return resized, True

    def _upscale_map(self, heatmap: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
        scaled = (np.clip(heatmap, 0.0, None))
        scaled = scaled / (scaled.max() + 1e-9)
        up = Image.fromarray((scaled * 255).astype(np.uint8)).resize((shape[1], shape[0]), Image.BILINEAR)
        return np.asarray(up, dtype=np.float32) / 255.0 * (heatmap.max() + 1e-9)

    def evaluate(
        self,
        *,
        normal: np.ndarray,
        generated: np.ndarray,
        mask: np.ndarray,
        lpips: float | None = None,
    ) -> RealismResult:
        normal_gray = _to_gray_uint8(normal)
        generated_gray = _to_gray_uint8(generated)
        mask_bool = _binary(mask)
        shape = generated_gray.shape[:2]

        scoring_gray, resized = self._resize_to_detector(generated_gray)
        norm_map = self.detector.score(scoring_gray)
        raw_map = self.detector.score_raw(scoring_gray)
        if resized:
            norm_map = self._upscale_map(norm_map, shape)
            raw_map = self._upscale_map(raw_map, shape)

        outside_bool = ~mask_bool
        if mask_bool.any():
            inside_peak = float(norm_map[mask_bool].max())
            inside_mean_raw = float(raw_map[mask_bool].mean())
        else:
            inside_peak = 0.0
            inside_mean_raw = 0.0
        outside_mean_raw = float(raw_map[outside_bool].mean()) if outside_bool.any() else 0.0
        contrast_ratio = inside_mean_raw / (outside_mean_raw + 1e-6)

        ring = _dilate(mask_bool, self.seam_radius) & outside_bool
        if ring.any():
            diff = np.abs(generated_gray.astype(np.float32) - normal_gray.astype(np.float32))
            seam_mae = float(diff[ring].mean())
        else:
            seam_mae = 0.0

        reasons: list[str] = []
        if inside_peak < self.min_inside_peak_score:
            reasons.append("inside_peak_below_threshold")
        if contrast_ratio < self.min_contrast_ratio:
            reasons.append("low_contrast_ratio")
        if seam_mae > self.max_seam_mae:
            reasons.append("seam_discontinuity")
        if self.max_lpips is not None and lpips is not None and lpips > self.max_lpips:
            reasons.append("low_perceptual_realism")

        return RealismResult(
            passed=not reasons,
            inside_peak_score=inside_peak,
            contrast_ratio=contrast_ratio,
            inside_mean_raw=inside_mean_raw,
            outside_mean_raw=outside_mean_raw,
            seam_mae=seam_mae,
            reasons=tuple(reasons),
            lpips=lpips,
        )
