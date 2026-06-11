from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from battery_defect_lab.infinity_adapter import load_grayscale_image, pseudo_mask_from_difference
from battery_defect_lab.lightweight_detector import LightweightPatchDetector


@dataclass(frozen=True)
class StructurePreservationMetrics:
    outside_mae: float
    outside_ssim: float


@dataclass(frozen=True)
class DefectDetectabilityMetrics:
    inside_mean_score: float
    inside_peak_score: float
    inside_area_fraction: float


@dataclass(frozen=True)
class MaskAlignmentMetrics:
    iou: float
    pseudo_area_fraction: float


@dataclass(frozen=True)
class InpaintSampleMetrics:
    source_image: str
    mask: str
    synthetic_image: str
    defect_type: str
    backend: str
    structure: StructurePreservationMetrics
    detectability: DefectDetectabilityMetrics
    alignment: MaskAlignmentMetrics


@dataclass(frozen=True)
class InpaintQualityReport:
    num_samples: int
    mean_outside_mae: float
    mean_outside_ssim: float
    mean_inside_mean_score: float
    mean_inside_peak_score: float
    mean_mask_iou: float
    by_defect_type: dict[str, dict[str, float]]
    by_backend: dict[str, dict[str, float]]
    samples: list[InpaintSampleMetrics]

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_samples": self.num_samples,
            "mean_outside_mae": self.mean_outside_mae,
            "mean_outside_ssim": self.mean_outside_ssim,
            "mean_inside_mean_score": self.mean_inside_mean_score,
            "mean_inside_peak_score": self.mean_inside_peak_score,
            "mean_mask_iou": self.mean_mask_iou,
            "by_defect_type": self.by_defect_type,
            "by_backend": self.by_backend,
            "samples": [
                {
                    "source_image": sample.source_image,
                    "mask": sample.mask,
                    "synthetic_image": sample.synthetic_image,
                    "defect_type": sample.defect_type,
                    "backend": sample.backend,
                    "structure": asdict(sample.structure),
                    "detectability": asdict(sample.detectability),
                    "alignment": asdict(sample.alignment),
                }
                for sample in self.samples
            ],
        }


def _to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image.astype(np.float32)
    gray = 0.299 * image[:, :, 0] + 0.587 * image[:, :, 1] + 0.114 * image[:, :, 2]
    return gray.astype(np.float32)


def _binary_mask(mask: np.ndarray) -> np.ndarray:
    array = mask
    if array.ndim == 3:
        array = array.max(axis=2)
    return array > 0


def compute_outside_mae(normal: np.ndarray, generated: np.ndarray, mask: np.ndarray) -> float:
    normal_gray = _to_gray(normal)
    generated_gray = _to_gray(generated)
    if normal_gray.shape != generated_gray.shape:
        raise ValueError("normal and generated must share the same shape")
    outside = ~_binary_mask(mask)
    if not outside.any():
        return 0.0
    diff = np.abs(normal_gray[outside] - generated_gray[outside]) / 255.0
    return round(float(diff.mean()), 6)


def compute_global_ssim(a: np.ndarray, b: np.ndarray) -> float:
    a_gray = _to_gray(a)
    b_gray = _to_gray(b)
    if a_gray.shape != b_gray.shape:
        raise ValueError("images must share the same shape")
    a_norm = a_gray / 255.0
    b_norm = b_gray / 255.0
    mu_a = float(a_norm.mean())
    mu_b = float(b_norm.mean())
    var_a = float(a_norm.var())
    var_b = float(b_norm.var())
    cov = float(((a_norm - mu_a) * (b_norm - mu_b)).mean())
    c1 = 0.01**2
    c2 = 0.03**2
    numerator = (2 * mu_a * mu_b + c1) * (2 * cov + c2)
    denominator = (mu_a * mu_a + mu_b * mu_b + c1) * (var_a + var_b + c2)
    if denominator == 0:
        return 1.0
    return round(float(numerator / denominator), 6)


def compute_outside_ssim(normal: np.ndarray, generated: np.ndarray, mask: np.ndarray) -> float:
    normal_gray = _to_gray(normal)
    generated_gray = _to_gray(generated)
    inside = _binary_mask(mask)
    outside = ~inside
    if not outside.any():
        return 1.0
    fill = (float(normal_gray[outside].mean()) + float(generated_gray[outside].mean())) / 2.0
    normal_out = normal_gray.copy()
    generated_out = generated_gray.copy()
    normal_out[inside] = fill
    generated_out[inside] = fill
    return compute_global_ssim(normal_out, generated_out)


def compute_mask_iou(input_mask: np.ndarray, pseudo_mask: np.ndarray) -> float:
    a = _binary_mask(input_mask)
    b = _binary_mask(pseudo_mask)
    if a.shape != b.shape:
        raise ValueError("input and pseudo masks must share the same shape")
    intersection = int((a & b).sum())
    union = int((a | b).sum())
    if union == 0:
        return 0.0
    return round(intersection / union, 6)


def evaluate_inpaint_sample(
    *,
    normal: np.ndarray,
    generated: np.ndarray,
    input_mask: np.ndarray,
    detector: LightweightPatchDetector,
    source_image: str,
    mask_path: str,
    synthetic_image: str,
    defect_type: str,
    backend: str,
    diff_quantile: float = 0.92,
) -> InpaintSampleMetrics:
    if normal.shape != generated.shape:
        raise ValueError("normal and generated must share the same shape")
    if input_mask.shape[:2] != normal.shape[:2]:
        raise ValueError("mask shape must match image shape")

    generated_gray = _to_gray(generated).astype(np.uint8)
    normal_gray = _to_gray(normal).astype(np.uint8)
    heatmap = detector.score(generated_gray)
    pseudo_mask = pseudo_mask_from_difference(generated_gray, normal_gray, quantile=diff_quantile)
    inside = _binary_mask(input_mask)

    structure = StructurePreservationMetrics(
        outside_mae=compute_outside_mae(normal, generated, input_mask),
        outside_ssim=compute_outside_ssim(normal, generated, input_mask),
    )
    detectability = DefectDetectabilityMetrics(
        inside_mean_score=round(float(heatmap[inside].mean()) if inside.any() else 0.0, 6),
        inside_peak_score=round(float(heatmap[inside].max()) if inside.any() else 0.0, 6),
        inside_area_fraction=round(float(inside.mean()), 6),
    )
    alignment = MaskAlignmentMetrics(
        iou=compute_mask_iou(input_mask, pseudo_mask),
        pseudo_area_fraction=round(float(_binary_mask(pseudo_mask).mean()), 6),
    )
    return InpaintSampleMetrics(
        source_image=source_image,
        mask=mask_path,
        synthetic_image=synthetic_image,
        defect_type=defect_type,
        backend=backend,
        structure=structure,
        detectability=detectability,
        alignment=alignment,
    )


def _aggregate_group(samples: list[InpaintSampleMetrics]) -> dict[str, float]:
    if not samples:
        return {}
    return {
        "count": float(len(samples)),
        "mean_outside_mae": round(float(np.mean([s.structure.outside_mae for s in samples])), 6),
        "mean_outside_ssim": round(float(np.mean([s.structure.outside_ssim for s in samples])), 6),
        "mean_inside_mean_score": round(float(np.mean([s.detectability.inside_mean_score for s in samples])), 6),
        "mean_inside_peak_score": round(float(np.mean([s.detectability.inside_peak_score for s in samples])), 6),
        "mean_mask_iou": round(float(np.mean([s.alignment.iou for s in samples])), 6),
    }


def build_quality_report(samples: list[InpaintSampleMetrics]) -> InpaintQualityReport:
    if not samples:
        return InpaintQualityReport(
            num_samples=0,
            mean_outside_mae=0.0,
            mean_outside_ssim=0.0,
            mean_inside_mean_score=0.0,
            mean_inside_peak_score=0.0,
            mean_mask_iou=0.0,
            by_defect_type={},
            by_backend={},
            samples=[],
        )

    by_type: dict[str, list[InpaintSampleMetrics]] = {}
    by_backend: dict[str, list[InpaintSampleMetrics]] = {}
    for sample in samples:
        by_type.setdefault(sample.defect_type, []).append(sample)
        by_backend.setdefault(sample.backend, []).append(sample)

    return InpaintQualityReport(
        num_samples=len(samples),
        mean_outside_mae=round(float(np.mean([s.structure.outside_mae for s in samples])), 6),
        mean_outside_ssim=round(float(np.mean([s.structure.outside_ssim for s in samples])), 6),
        mean_inside_mean_score=round(float(np.mean([s.detectability.inside_mean_score for s in samples])), 6),
        mean_inside_peak_score=round(float(np.mean([s.detectability.inside_peak_score for s in samples])), 6),
        mean_mask_iou=round(float(np.mean([s.alignment.iou for s in samples])), 6),
        by_defect_type={key: _aggregate_group(items) for key, items in sorted(by_type.items())},
        by_backend={key: _aggregate_group(items) for key, items in sorted(by_backend.items())},
        samples=samples,
    )


def load_manifest_records(manifest_path: Path) -> list[dict[str, Any]]:
    import json

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"Expected list manifest at {manifest_path}")
    return payload


def fit_detector_from_normals(normal_root: Path, *, limit: int = 36, image_size: tuple[int, int] | None = None) -> LightweightPatchDetector:
    from battery_defect_lab.infinity_adapter import load_normal_images

    if not normal_root.is_dir():
        raise ValueError(f"normal-root does not exist: {normal_root}")
    if image_size is None:
        image_paths = sorted(normal_root.rglob("*"))
        image_paths = [path for path in image_paths if path.suffix.lower() in {".png", ".jpg", ".jpeg"}][:1]
        if not image_paths:
            raise ValueError(f"No images under {normal_root}")
        probe = load_grayscale_image(image_paths[0])
        image_size = probe.shape[:2]
    samples = load_normal_images(normal_root, size=image_size, limit=limit)
    return LightweightPatchDetector(window=19).fit([sample.image for sample in samples])
