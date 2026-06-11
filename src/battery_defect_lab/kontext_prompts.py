from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from battery_defect_lab.runtime import PROJECT_ROOT

DEFAULT_LABELS_CSV = (
    PROJECT_ROOT / "data/raw/coatingvision/extracted/classification/labels.csv"
)

COATINGVISION_DEFECT_TYPES = (
    "Surface_Crack",
    "Delamination",
    "Pinhole",
    "unclassified",
)

TYPE_MORPHOLOGY: dict[str, str] = {
    "Surface_Crack": "thin dark surface crack lines and hairline scratches",
    "Delamination": "coating delamination strips and coating break bands",
    "Pinhole": "small round pinholes and circular voids",
    "unclassified": "irregular unclassified coating defect texture",
}


def image_stem_from_reference_path(path: Path | str) -> str:
    stem = Path(path).stem
    if stem.endswith("_mask"):
        stem = stem[: -len("_mask")]
    return stem


@lru_cache(maxsize=1)
def load_coatingvision_label_rows(labels_csv: str) -> tuple[dict[str, list[str]], ...]:
    path = Path(labels_csv)
    if not path.is_file():
        return ({},)
    by_file_name: dict[str, list[str]] = {}
    by_stem: dict[str, list[str]] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            types = defect_types_from_label_row(row)
            file_name = row["file_name"].strip()
            by_file_name[file_name] = types
            by_stem[Path(file_name).stem] = types
    return (by_file_name, by_stem)


def defect_types_from_label_row(row: dict[str, str]) -> list[str]:
    types = [name for name in COATINGVISION_DEFECT_TYPES if row.get(name, "0").strip() == "1"]
    return types


def lookup_reference_defect_types(
    reference_path: Path | str,
    *,
    labels_csv: Path | str = DEFAULT_LABELS_CSV,
) -> list[str]:
    path = Path(reference_path)
    labels_path = Path(labels_csv)
    if not labels_path.is_file():
        return []

    by_file_name, by_stem = load_coatingvision_label_rows(str(labels_path))
    candidates = (
        path.name,
        f"{path.stem}.jpg",
        f"{image_stem_from_reference_path(path)}.jpg",
        image_stem_from_reference_path(path),
    )
    for candidate in candidates:
        if candidate in by_file_name:
            return list(by_file_name[candidate])
        if candidate in by_stem:
            return list(by_stem[candidate])
    return []


def build_typed_kontext_prompt(defect_types: list[str]) -> str:
    active_types = [name for name in COATINGVISION_DEFECT_TYPES if name in defect_types]
    if not active_types:
        active_types = ["unclassified"]

    morphology_parts = [TYPE_MORPHOLOGY[name] for name in active_types]
    if len(morphology_parts) == 1:
        morphology_text = morphology_parts[0]
    else:
        morphology_text = "; and ".join(morphology_parts)

    type_label = "+".join(active_types)
    return (
        f"Copy {type_label} defect from reference into masked region on normal battery coating. "
        f"Morphology: {morphology_text}. "
        "Clearly visible inside mask. Match reference contrast and width. Mask-only edit. Photorealistic."
    )


@dataclass(frozen=True)
class ReferencePromptFeatures:
    reference_inside_mae: float
    reference_coverage_fraction: float
    polarity: str
    structure: str


def build_reference_calibrated_kontext_prompt(
    *,
    defect_types: list[str],
    mask_fraction: float,
    reference_inside_mae: float,
    reference_coverage_fraction: float,
    polarity: str,
    structure: str,
) -> str:
    active_types = [name for name in COATINGVISION_DEFECT_TYPES if name in defect_types]
    if not active_types:
        active_types = ["unclassified"]
    type_label = "+".join(active_types)
    morphology = _morphology_text(active_types)

    if mask_fraction >= 0.10 or reference_inside_mae < 10.0:
        return (
            f"Use the reference defect image as visual guidance. Add the same realistic {type_label} coating defect "
            "appearance to the masked region. Preserve unmasked coating texture, illumination, stripe direction, "
            "camera noise, and geometry. No text/artifacts."
        )

    if any(name in active_types for name in ("Delamination", "Pinhole")):
        return build_typed_kontext_prompt(active_types)

    if mask_fraction <= 0.025:
        return (
            f"Copy {type_label} defect from reference into masked coating. Morphology: {morphology}. "
            "Clearly visible inside mask. Match reference contrast and width. Mask-only edit. Photorealistic."
        )

    return (
        f"Copy reference {type_label} defect into mask: {morphology}. "
        "Match reference contrast, coverage, and scale. Mask-only edit; preserve coating grain and illumination. No artifacts."
    )


def estimate_reference_prompt_features(
    *,
    normal_gray: np.ndarray,
    reference_gray: np.ndarray,
    mask: np.ndarray,
) -> ReferencePromptFeatures:
    mask_bool = mask > 0
    if not mask_bool.any():
        return ReferencePromptFeatures(
            reference_inside_mae=0.0,
            reference_coverage_fraction=0.0,
            polarity="neutral",
            structure="irregular coating defect texture",
        )

    normal_arr = normal_gray.astype(np.float32)
    reference_arr = reference_gray.astype(np.float32)
    diff = reference_arr - normal_arr
    inside_abs = np.abs(diff[mask_bool])
    reference_inside_mae = float(inside_abs.mean())
    threshold = max(4.0, float(np.quantile(inside_abs, 0.70)))
    reference_coverage_fraction = float((inside_abs >= threshold).mean())
    mean_delta = float(diff[mask_bool].mean())
    polarity = "dark" if mean_delta < -1.0 else "bright" if mean_delta > 1.0 else "mixed"
    structure = _structure_text(reference_coverage_fraction=reference_coverage_fraction, mask_fraction=float(mask_bool.mean()))
    return ReferencePromptFeatures(
        reference_inside_mae=reference_inside_mae,
        reference_coverage_fraction=reference_coverage_fraction,
        polarity=polarity,
        structure=structure,
    )


def _structure_text(*, reference_coverage_fraction: float, mask_fraction: float) -> str:
    if reference_coverage_fraction >= 0.55:
        density = "dense"
    elif reference_coverage_fraction <= 0.25:
        density = "sparse"
    else:
        density = "moderate"
    scale = "fine" if mask_fraction <= 0.03 else "broad" if mask_fraction >= 0.10 else "local"
    return f"{density} {scale} defect texture"


def _morphology_text(active_types: list[str]) -> str:
    morphology_parts = [TYPE_MORPHOLOGY[name] for name in active_types]
    if len(morphology_parts) == 1:
        return morphology_parts[0]
    return "; ".join(morphology_parts)
