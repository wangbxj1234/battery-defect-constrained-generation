from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class LightweightPatchDetector:
    """Small normal-only detector for demo inference without heavyweight dependencies."""

    window: int = 15
    eps: float = 1e-6
    mean_: np.ndarray | None = None
    std_: np.ndarray | None = None
    defect_prototype_mean_: np.ndarray | None = None
    defect_prototype_std_: np.ndarray | None = None
    prototype_blend: float = 0.5

    def fit(self, normal_images: list[np.ndarray]) -> "LightweightPatchDetector":
        features = [self._features(image) for image in normal_images]
        stacked = np.stack(features, axis=0)
        self.mean_ = stacked.mean(axis=0)
        self.std_ = stacked.std(axis=0) + self.eps
        return self

    def register_synthetic_defects(self, images: list[np.ndarray], masks: list[np.ndarray]) -> "LightweightPatchDetector":
        inside_features = []
        for image, mask in zip(images, masks, strict=True):
            features = self._features(image)
            active = _binary_mask(mask)
            if active.any():
                inside_features.append(features[active].reshape(-1, features.shape[2]))
        if not inside_features:
            self.defect_prototype_mean_ = None
            self.defect_prototype_std_ = None
            return self
        stacked = np.concatenate(inside_features, axis=0)
        self.defect_prototype_mean_ = stacked.mean(axis=0)
        self.defect_prototype_std_ = stacked.std(axis=0) + self.eps
        return self

    def score(self, image: np.ndarray) -> np.ndarray:
        return _normalize(self.score_raw(image))

    def score_augmented(self, image: np.ndarray) -> np.ndarray:
        base = self.score_raw(image)
        if self.defect_prototype_mean_ is None or self.defect_prototype_std_ is None:
            return _normalize(base)
        features = self._features(image)
        proto = np.abs((features - self.defect_prototype_mean_) / self.defect_prototype_std_).mean(axis=2)
        combined = (1.0 - self.prototype_blend) * base + self.prototype_blend * proto
        return _normalize(combined.astype(np.float32))

    def score_raw(self, image: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Detector must be fitted before scoring.")
        features = self._features(image)
        z = np.abs((features - self.mean_) / self.std_)
        return z.mean(axis=2).astype(np.float32)

    def _features(self, image: np.ndarray) -> np.ndarray:
        gray = _to_gray_float(image)
        local_mean = _box_filter(gray, self.window)
        local_sq_mean = _box_filter(gray * gray, self.window)
        local_std = np.sqrt(np.maximum(local_sq_mean - local_mean * local_mean, 0.0))
        grad_y, grad_x = np.gradient(gray)
        grad_mag = np.sqrt(grad_x * grad_x + grad_y * grad_y)
        return np.stack([gray, local_mean, local_std, grad_mag], axis=2)


def _to_gray_float(image: np.ndarray) -> np.ndarray:
    array = image.astype(np.float32)
    if array.ndim == 3:
        array = 0.299 * array[:, :, 0] + 0.587 * array[:, :, 1] + 0.114 * array[:, :, 2]
    return array / 255.0


def _box_filter(image: np.ndarray, window: int) -> np.ndarray:
    pad = window // 2
    padded = np.pad(image, pad, mode="reflect")
    integral = np.pad(padded, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    total = (
        integral[window:, window:]
        - integral[:-window, window:]
        - integral[window:, :-window]
        + integral[:-window, :-window]
    )
    return total / float(window * window)


def _binary_mask(mask: np.ndarray) -> np.ndarray:
    array = np.asarray(mask)
    if array.ndim == 3:
        array = array.max(axis=2)
    return array > 0


def _normalize(values: np.ndarray) -> np.ndarray:
    minimum = float(values.min())
    maximum = float(values.max())
    if maximum - minimum < 1e-12:
        return np.zeros_like(values, dtype=np.float32)
    return ((values - minimum) / (maximum - minimum)).astype(np.float32)
