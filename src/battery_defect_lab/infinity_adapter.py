from __future__ import annotations

"""Deprecated: archived Infinity T2I integration. Prefer battery_defect_lab.inpaint_adapter."""

import json
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class RolloutRecord:
    prompt_id: int
    sample_id: int
    prompt: str
    image_path: Path
    defect_type: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class NormalSample:
    image: np.ndarray
    source_path: Path


@dataclass(frozen=True)
class ValidationReport:
    ok: bool
    errors: list[str]
    num_records: int = 0
    num_missing_images: int = 0
    num_assets: int = 0
    num_missing_assets: int = 0


DEFECT_PROMPTS: tuple[tuple[str, str], ...] = (
    (
        "coating_scratch",
        "fine bright scratch on lithium battery electrode coating, local linear defect",
    ),
    (
        "pinholes",
        "small dark pinholes scattered on battery electrode coating, local coating voids",
    ),
    (
        "wrinkle",
        "subtle wrinkle ridge on battery electrode coating film, local surface deformation",
    ),
    (
        "delamination",
        "local delamination edge on battery electrode coating, lifted coating boundary",
    ),
    (
        "dark_stain",
        "localized dark stain on battery electrode coating, industrial contamination mark",
    ),
    (
        "coating_gap",
        "narrow coating gap on battery electrode sheet, missing coating stripe",
    ),
)

IMAGE_SUFFIXES = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}
DEFECT_TYPE_BY_FAMILY_ID = {index: item[0] for index, item in enumerate(DEFECT_PROMPTS)}

BASE_VISUAL_CONSTRAINT = (
    "industrial inspection image, single battery electrode surface, flat grayscale coating texture, "
    "macro camera view, no text, no label, no extra object"
)

DEFAULT_INFINITY_ROOT = Path("/mnt/data/var_dec_scripts_small/VAR_dec")
DEFAULT_CTF_ROOT = DEFAULT_INFINITY_ROOT / "coarse_to_fine_scaling"
DEFAULT_INFINITY_PYTHON = DEFAULT_INFINITY_ROOT / ".venv_infer" / "bin" / "python"
DEFAULT_GENERATOR_SCRIPT = DEFAULT_CTF_ROOT / "generate_rollouts.py"


def build_default_prompt_rows(samples_per_type: int = 1) -> list[dict[str, Any]]:
    if samples_per_type < 1:
        raise ValueError("samples_per_type must be at least 1.")

    rows: list[dict[str, Any]] = []
    for family_id, (defect_type, description) in enumerate(DEFECT_PROMPTS):
        for sample_index in range(samples_per_type):
            rows.append(
                {
                    "family_id": family_id,
                    "role": "synthetic_defect",
                    "defect_type": defect_type,
                    "sample_index": sample_index,
                    "prompt": f"{description}, {BASE_VISUAL_CONSTRAINT}",
                    "negative_constraints": "no text, no logo, no people, no tools, no global deformation",
                }
            )
    return rows


def write_prompt_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_infinity_rollout_command(
    prompts_jsonl: Path,
    output_dir: Path,
    *,
    python_executable: Path = DEFAULT_INFINITY_PYTHON,
    generator_script: Path = DEFAULT_GENERATOR_SCRIPT,
    num_samples: int = 1,
    infer_batch: int = 12,
    save_features: str = "none",
) -> list[str]:
    return [
        str(python_executable),
        str(generator_script),
        "--families_jsonl",
        str(prompts_jsonl),
        "--output_dir",
        str(output_dir),
        "--num_samples",
        str(num_samples),
        "--infer_batch",
        str(infer_batch),
        "--save-features",
        save_features,
    ]


def build_gpu_guard_command(
    rollout_command: list[str],
    *,
    log_path: Path,
    guard_script: Path,
    project_python: Path,
    minimum_used_mb: int = 100_000,
    check_after_seconds: int = 30,
    low_memory_checks: int = 3,
    parallel_command: str | None = None,
    wait: bool = False,
) -> list[str]:
    command = [
        str(project_python),
        str(guard_script),
        "--log",
        str(log_path),
        "--minimum-used-mb",
        str(minimum_used_mb),
        "--check-after-seconds",
        str(check_after_seconds),
        "--low-memory-checks",
        str(low_memory_checks),
    ]
    if parallel_command:
        command.extend(["--parallel-command", parallel_command])
    if wait:
        command.append("--wait")
    command.extend(["--", *rollout_command])
    return command


def load_rollout_records(metadata_path: Path) -> list[RolloutRecord]:
    records: list[RolloutRecord] = []
    base_dir = metadata_path.parent
    with metadata_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            image_path = Path(row["image_path"])
            if not image_path.is_absolute():
                image_path = base_dir / image_path
            records.append(
                RolloutRecord(
                    prompt_id=int(row.get("prompt_id", len(records))),
                    sample_id=int(row.get("sample_id", 0)),
                    prompt=str(row.get("prompt", "")),
                    image_path=image_path,
                    defect_type=_record_defect_type(row),
                    metadata=row,
                )
            )
    return records


def validate_rollout_records(metadata_path: Path) -> ValidationReport:
    if not metadata_path.is_file():
        return ValidationReport(False, [f"metadata not found: {metadata_path}"])
    records = load_rollout_records(metadata_path)
    errors = [f"missing rollout image: {record.image_path}" for record in records if not record.image_path.is_file()]
    return ValidationReport(
        ok=not errors and bool(records),
        errors=errors if records else [f"metadata contains no records: {metadata_path}"],
        num_records=len(records),
        num_missing_images=len(errors),
    )


def _record_defect_type(row: dict[str, Any]) -> str:
    if row.get("defect_type"):
        return str(row["defect_type"])
    if row.get("operation"):
        return str(row["operation"])
    family_id = row.get("family_id")
    if family_id is not None:
        try:
            return DEFECT_TYPE_BY_FAMILY_ID.get(int(family_id), "unknown")
        except (TypeError, ValueError):
            return "unknown"
    return "unknown"


def load_grayscale_image(path: Path, size: tuple[int, int] | None = None) -> np.ndarray:
    image = Image.open(path).convert("L")
    if size is not None:
        image = image.resize((size[1], size[0]), Image.BILINEAR)
    return np.asarray(image, dtype=np.uint8)


def load_color_image(path: Path, size: tuple[int, int] | None = None) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    if size is not None:
        image = image.resize((size[1], size[0]), Image.BILINEAR)
    return np.asarray(image, dtype=np.uint8)


def load_normal_images(normal_root: Path, *, size: tuple[int, int], limit: int) -> list[NormalSample]:
    if not normal_root.is_dir():
        raise ValueError(f"normal-root does not exist or is not a directory: {normal_root}")
    image_paths = sorted(
        path
        for path in normal_root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES and "mask" not in path.stem.lower()
    )
    if not image_paths:
        raise ValueError(f"normal-root contains no images: {normal_root}")
    samples = [
        NormalSample(image=load_grayscale_image(path, size=size), source_path=path)
        for path in image_paths[: max(1, int(limit))]
    ]
    return samples


def pseudo_mask_from_difference(
    candidate: np.ndarray,
    reference: np.ndarray,
    *,
    quantile: float = 0.92,
) -> np.ndarray:
    if candidate.shape != reference.shape:
        raise ValueError(f"shape mismatch: candidate={candidate.shape}, reference={reference.shape}")
    if not 0.0 <= quantile < 1.0:
        raise ValueError("quantile must be in [0, 1).")

    diff = np.abs(candidate.astype(np.float32) - reference.astype(np.float32))
    threshold = float(np.quantile(diff, quantile))
    mask = diff > threshold
    return (mask.astype(np.uint8) * 255)


def summarize_detection(heatmap: np.ndarray, pseudo_mask: np.ndarray, *, threshold: float = 0.55) -> dict[str, float]:
    pred = heatmap > threshold
    target = pseudo_mask > 0
    tp = int((pred & target).sum())
    fp = int((pred & ~target).sum())
    fn = int((~pred & target).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {
        "threshold": float(threshold),
        "pseudo_area_fraction": float(target.mean()),
        "peak_score": round(float(heatmap.max()), 6),
        "mean_score": round(float(heatmap.mean()), 6),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def aggregate_metric_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {
            "num_samples": 0,
            "mean_f1": 0.0,
            "best_f1": 0.0,
            "worst_f1": 0.0,
            "mean_pseudo_area_fraction": 0.0,
            "by_defect_type": {},
        }
    f1s = [float(row.get("f1", 0.0)) for row in rows]
    areas = [float(row.get("pseudo_area_fraction", 0.0)) for row in rows]
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row.get("defect_type", "unknown")), []).append(row)
    return {
        "num_samples": len(rows),
        "mean_f1": round(float(np.mean(f1s)), 6),
        "best_f1": round(float(np.max(f1s)), 6),
        "worst_f1": round(float(np.min(f1s)), 6),
        "mean_pseudo_area_fraction": round(float(np.mean(areas)), 6),
        "by_defect_type": {
            defect_type: {
                "count": len(items),
                "mean_f1": round(float(np.mean([float(item.get("f1", 0.0)) for item in items])), 6),
                "mean_pseudo_area_fraction": round(
                    float(np.mean([float(item.get("pseudo_area_fraction", 0.0)) for item in items])), 6
                ),
            }
            for defect_type, items in sorted(grouped.items())
        },
    }


class _ImageSourceParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.sources: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "img":
            return
        attrs_dict = dict(attrs)
        src = attrs_dict.get("src")
        if src:
            self.sources.append(src)


def collect_html_image_sources(html_path: Path) -> list[str]:
    parser = _ImageSourceParser()
    parser.feed(html_path.read_text(encoding="utf-8"))
    return parser.sources


def validate_report_assets(html_path: Path) -> ValidationReport:
    if not html_path.is_file():
        return ValidationReport(False, [f"report html not found: {html_path}"])
    sources = collect_html_image_sources(html_path)
    errors: list[str] = []
    for src in sources:
        if src.startswith(("http://", "https://", "data:")):
            continue
        candidate = html_path.parent / src
        if not candidate.is_file():
            errors.append(f"missing report asset: {src}")
    return ValidationReport(
        ok=not errors,
        errors=errors,
        num_assets=len(sources),
        num_missing_assets=len(errors),
    )
