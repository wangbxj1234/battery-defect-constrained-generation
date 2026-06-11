"""Write accepted variants as a general-purpose, MVTec-compatible labeled dataset.

For each accepted variant the writer emits:

- ``images/<clean_stem>_aug{k}.png``        -- the generated defective image,
- ``ground_truth/<clean_stem>_aug{k}_mask.png`` -- a tight per-pixel label mask,
- ``labels/<clean_stem>_aug{k}.txt``        -- a YOLO bbox line (class cx cy w h),
- a row in ``manifest.json``                -- full provenance + metrics.

The label mask is the diff-derived pseudo mask (where the generated image actually
differs from the clean source) intersected with the placed mask, so the label hugs the
real rendered defect instead of the looser placement region.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from battery_defect_lab.infinity_adapter import pseudo_mask_from_difference
from battery_defect_lab.kontext_prompts import COATINGVISION_DEFECT_TYPES

CLASS_IDS: dict[str, int] = {name: index for index, name in enumerate(COATINGVISION_DEFECT_TYPES)}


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


def final_label_mask(
    *,
    normal: np.ndarray,
    generated: np.ndarray,
    placed_mask: np.ndarray,
    diff_quantile: float = 0.92,
    placed_dilation: int = 3,
) -> np.ndarray:
    """Tight label mask = (diff pseudo-mask) ∩ (dilated placed mask).

    Falls back to the placed mask if the intersection is empty (very subtle defect).
    Returns an ``(H, W)`` uint8 array in ``{0, 255}``.
    """
    normal_gray = _to_gray_uint8(normal)
    generated_gray = _to_gray_uint8(generated)
    pseudo = pseudo_mask_from_difference(generated_gray, normal_gray, quantile=diff_quantile) > 0
    region = _dilate(_binary(placed_mask), placed_dilation)
    label = pseudo & region
    if not label.any():
        label = _binary(placed_mask)
    return label.astype(np.uint8) * 255


def mask_to_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """Pixel bbox ``(x, y, w, h)`` of the mask, or ``None`` if empty."""
    mask_bool = _binary(mask)
    if not mask_bool.any():
        return None
    rows = np.any(mask_bool, axis=1)
    cols = np.any(mask_bool, axis=0)
    y0 = int(np.argmax(rows))
    y1 = int(len(rows) - np.argmax(rows[::-1]))
    x0 = int(np.argmax(cols))
    x1 = int(len(cols) - np.argmax(cols[::-1]))
    return x0, y0, x1 - x0, y1 - y0


def yolo_line(class_id: int, bbox: tuple[int, int, int, int], *, img_w: int, img_h: int) -> str:
    x, y, w, h = bbox
    cx = (x + w / 2.0) / img_w
    cy = (y + h / 2.0) / img_h
    nw = w / img_w
    nh = h / img_h
    return f"{class_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"


def primary_class(types: tuple[str, ...] | list[str]) -> tuple[int, str]:
    for name in COATINGVISION_DEFECT_TYPES:
        if name in types:
            return CLASS_IDS[name], name
    return CLASS_IDS["unclassified"], "unclassified"


@dataclass
class AugmentationWriter:
    output_root: Path
    diff_quantile: float = 0.92
    placed_dilation: int = 3

    def __post_init__(self) -> None:
        self.images_dir = self.output_root / "images"
        self.ground_truth_dir = self.output_root / "ground_truth"
        self.labels_dir = self.output_root / "labels"
        for directory in (self.images_dir, self.ground_truth_dir, self.labels_dir):
            directory.mkdir(parents=True, exist_ok=True)
        self.records: list[dict[str, Any]] = []

    def write_variant(
        self,
        *,
        clean_stem: str,
        variant_index: int,
        normal: np.ndarray,
        generated: np.ndarray,
        placed,
        agent_result,
        realism,
        clean_path: str,
        base_seed: int,
        source_template: Any = None,
    ) -> dict[str, Any]:
        stem = f"{clean_stem}_aug{variant_index}"
        img_h, img_w = np.asarray(generated).shape[:2]

        label = final_label_mask(
            normal=normal,
            generated=generated,
            placed_mask=placed.placed_mask,
            diff_quantile=self.diff_quantile,
            placed_dilation=self.placed_dilation,
        )
        bbox = mask_to_bbox(label)
        class_id, class_name = primary_class(placed.types)

        image_path = self.images_dir / f"{stem}.png"
        mask_path = self.ground_truth_dir / f"{stem}_mask.png"
        label_path = self.labels_dir / f"{stem}.txt"

        Image.fromarray(np.asarray(generated).astype(np.uint8), mode="RGB").save(image_path)
        Image.fromarray(label, mode="L").save(mask_path)
        label_path.write_text(
            (yolo_line(class_id, bbox, img_w=img_w, img_h=img_h) + "\n") if bbox else "",
            encoding="utf-8",
        )

        accepted = agent_result.accepted
        record = {
            "image": str(image_path),
            "mask": str(mask_path),
            "label": str(label_path),
            "source_clean_image": clean_path,
            "defect_types": list(placed.types),
            "class_id": class_id,
            "class_name": class_name,
            "bbox_xywh": list(bbox) if bbox else None,
            "placement": {
                "bbox_xywh": list(placed.bbox),
                "transform": placed.transform,
                "source_template_mask": (
                    str(source_template.source_mask_path) if source_template is not None else None
                ),
                "source_template_defect": (
                    str(source_template.source_defect_path) if source_template is not None else None
                ),
            },
            "agent": {
                "ceiling": round(agent_result.ceiling, 6),
                "target_iou": round(agent_result.target_iou, 6),
                "accepted_index": agent_result.accepted_index,
                "accepted_early": agent_result.accepted_early,
                "num_attempts": len(agent_result.attempts),
                "accepted_iou": round(accepted.metrics.iou, 6),
                "accepted_inside_mae": round(accepted.metrics.inside_mae, 6),
                "accepted_outside_ssim": round(accepted.metrics.outside_ssim, 6),
                "prompt": accepted.prompt,
                "seed": accepted.params.seed,
                "base_seed": base_seed,
                "accepted_lpips": (
                    round(float(accepted.realism), 6) if accepted.realism is not None else None
                ),
                "trajectory": [
                    {
                        "index": attempt.index,
                        "failure": attempt.failure,
                        "score": round(attempt.score, 6),
                        "lpips": (
                            round(float(attempt.realism), 6) if attempt.realism is not None else None
                        ),
                        "metrics": attempt.metrics.to_dict(),
                    }
                    for attempt in agent_result.attempts
                ],
            },
            "realism": realism.to_dict(),
        }
        self.records.append(record)
        return record

    def finalize(self, *, config: dict[str, Any]) -> dict[str, Any]:
        manifest_path = self.output_root / "manifest.json"
        manifest_path.write_text(json.dumps(self.records, indent=2), encoding="utf-8")
        summary = self._summary()
        (self.output_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (self.output_root / "inference_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        return summary

    def _summary(self) -> dict[str, Any]:
        if not self.records:
            return {"num_variants": 0, "num_source_images": 0}
        sources = sorted({record["source_clean_image"] for record in self.records})
        accepted_iou = [float(record["agent"]["accepted_iou"]) for record in self.records]
        attempts = [int(record["agent"]["num_attempts"]) for record in self.records]
        by_class: dict[str, int] = {}
        for record in self.records:
            by_class[record["class_name"]] = by_class.get(record["class_name"], 0) + 1
        return {
            "num_variants": len(self.records),
            "num_source_images": len(sources),
            "variants_per_source": round(len(self.records) / max(1, len(sources)), 4),
            "mean_accepted_iou": round(float(np.mean(accepted_iou)), 6),
            "mean_attempts": round(float(np.mean(attempts)), 6),
            "by_class": by_class,
            "manifest": str(self.output_root / "manifest.json"),
        }
