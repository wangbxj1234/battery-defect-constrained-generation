import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.deprecated

import numpy as np
from PIL import Image

from battery_defect_lab.infinity_adapter import (
    build_gpu_guard_command,
    build_infinity_rollout_command,
    build_default_prompt_rows,
    aggregate_metric_rows,
    collect_html_image_sources,
    load_color_image,
    load_grayscale_image,
    load_normal_images,
    load_rollout_records,
    pseudo_mask_from_difference,
    validate_report_assets,
    validate_rollout_records,
    summarize_detection,
)


def _write_image(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array.astype(np.uint8)).save(path)


def test_build_default_prompt_rows_include_battery_constraints() -> None:
    rows = build_default_prompt_rows(samples_per_type=2)

    assert len(rows) == 12
    assert rows[0]["family_id"] == 0
    assert rows[1]["sample_index"] == 1
    assert "single battery electrode surface" in rows[0]["prompt"]
    assert "no text" in rows[0]["negative_constraints"]
    assert {row["defect_type"] for row in rows} >= {"coating_scratch", "pinholes", "wrinkle"}


def test_load_rollout_records_resolves_relative_paths(tmp_path: Path) -> None:
    image_path = tmp_path / "prompt_00000" / "sample_00.jpg"
    _write_image(image_path, np.full((8, 8, 3), 120, dtype=np.uint8))
    metadata_path = tmp_path / "metadata.jsonl"
    metadata_path.write_text(
        json.dumps(
            {
                "prompt_id": 0,
                "sample_id": 0,
                "prompt": "industrial battery coating scratch",
                "image_path": "prompt_00000/sample_00.jpg",
                "defect_type": "coating_scratch",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    records = load_rollout_records(metadata_path)

    assert len(records) == 1
    assert records[0].image_path == image_path
    assert records[0].defect_type == "coating_scratch"
    assert "scratch" in records[0].prompt


def test_load_rollout_records_infers_defect_type_from_family_id(tmp_path: Path) -> None:
    image_path = tmp_path / "prompt_00001" / "sample_00.jpg"
    _write_image(image_path, np.full((8, 8, 3), 120, dtype=np.uint8))
    metadata_path = tmp_path / "metadata.jsonl"
    metadata_path.write_text(
        json.dumps(
            {
                "prompt_id": 1,
                "sample_id": 0,
                "prompt": "small dark pinholes on battery electrode coating",
                "image_path": str(image_path),
                "family_id": 1,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    records = load_rollout_records(metadata_path)

    assert records[0].defect_type == "pinholes"


def test_build_infinity_rollout_command_uses_families_jsonl_and_batch_knobs(tmp_path: Path) -> None:
    prompts = tmp_path / "prompts.jsonl"
    output = tmp_path / "rollouts"

    command = build_infinity_rollout_command(
        prompts,
        output,
        python_executable=Path("/venv/bin/python"),
        generator_script=Path("/ctf/generate_rollouts.py"),
        num_samples=1,
        infer_batch=12,
    )

    assert command[:2] == ["/venv/bin/python", "/ctf/generate_rollouts.py"]
    assert "--families_jsonl" in command
    assert str(prompts) in command
    assert "--output_dir" in command
    assert str(output) in command
    assert command[command.index("--infer_batch") + 1] == "12"


def test_build_gpu_guard_command_wraps_rollout_command(tmp_path: Path) -> None:
    rollout_command = ["python", "generate_rollouts.py", "--infer_batch", "12"]

    command = build_gpu_guard_command(
        rollout_command,
        log_path=tmp_path / "rollout.log",
        guard_script=Path("/project/scripts/run_with_gpu_guard.py"),
        project_python=Path("/project/.venv/bin/python"),
        minimum_used_mb=100_000,
        check_after_seconds=5,
    )

    assert command[:2] == ["/project/.venv/bin/python", "/project/scripts/run_with_gpu_guard.py"]
    assert "--minimum-used-mb" in command
    assert "100000" in command
    assert "--" in command
    assert command[-4:] == ["python", "generate_rollouts.py", "--infer_batch", "12"]


def test_pseudo_mask_from_difference_marks_local_change() -> None:
    reference = np.full((32, 32), 100, dtype=np.uint8)
    candidate = reference.copy()
    candidate[12:20, 14:22] = 220

    mask = pseudo_mask_from_difference(candidate, reference, quantile=0.9)

    assert mask.dtype == np.uint8
    assert mask[16, 18] == 255
    assert mask[2, 2] == 0


def test_load_grayscale_image_resizes_rgb_rollout(tmp_path: Path) -> None:
    image_path = tmp_path / "sample.jpg"
    rgb = np.zeros((12, 20, 3), dtype=np.uint8)
    rgb[:, :, 0] = 200
    _write_image(image_path, rgb)

    gray = load_grayscale_image(image_path, size=(6, 10))

    assert gray.shape == (6, 10)
    assert gray.dtype == np.uint8
    assert gray.mean() > 50


def test_load_color_image_resizes_rollout_without_grayscale(tmp_path: Path) -> None:
    image_path = tmp_path / "sample.jpg"
    rgb = np.zeros((12, 20, 3), dtype=np.uint8)
    rgb[:, :, 0] = 200
    rgb[:, :, 1] = 40
    _write_image(image_path, rgb)

    color = load_color_image(image_path, size=(6, 10))

    assert color.shape == (6, 10, 3)
    assert color[:, :, 0].mean() > color[:, :, 1].mean()


def test_load_normal_images_reads_real_normal_root(tmp_path: Path) -> None:
    normal_root = tmp_path / "train" / "good"
    _write_image(normal_root / "normal_a.png", np.full((16, 20, 3), 80, dtype=np.uint8))
    _write_image(normal_root / "normal_b.jpg", np.full((16, 20, 3), 120, dtype=np.uint8))

    normals = load_normal_images(normal_root, size=(8, 10), limit=2)

    assert len(normals) == 2
    assert normals[0].image.shape == (8, 10)
    assert normals[0].source_path.name == "normal_a.png"


def test_validate_rollout_records_reports_missing_jpeg(tmp_path: Path) -> None:
    image_path = tmp_path / "prompt_00000" / "sample_00.jpg"
    metadata_path = tmp_path / "metadata.jsonl"
    metadata_path.write_text(
        json.dumps(
            {
                "prompt_id": 0,
                "sample_id": 0,
                "prompt": "scratch",
                "image_path": str(image_path),
                "defect_type": "coating_scratch",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    validation = validate_rollout_records(metadata_path)

    assert not validation.ok
    assert validation.num_records == 1
    assert validation.num_missing_images == 1
    assert str(image_path) in validation.errors[0]


def test_validate_report_assets_checks_html_image_sources(tmp_path: Path) -> None:
    report = tmp_path / "report"
    _write_image(report / "present.png", np.zeros((8, 8), dtype=np.uint8))
    html_path = report / "index.html"
    html_path.write_text(
        '<html><body><img src="present.png" /><img src="missing.png" /></body></html>',
        encoding="utf-8",
    )

    sources = collect_html_image_sources(html_path)
    validation = validate_report_assets(html_path)

    assert sources == ["present.png", "missing.png"]
    assert not validation.ok
    assert validation.num_missing_assets == 1
    assert "missing.png" in validation.errors[0]


def test_aggregate_metric_rows_summarizes_by_defect_type() -> None:
    rows = [
        {"defect_type": "scratch", "f1": 0.2, "pseudo_area_fraction": 0.1},
        {"defect_type": "scratch", "f1": 0.4, "pseudo_area_fraction": 0.2},
        {"defect_type": "pinholes", "f1": 0.9, "pseudo_area_fraction": 0.3},
    ]

    summary = aggregate_metric_rows(rows)

    assert summary["num_samples"] == 3
    assert summary["mean_f1"] == 0.5
    assert summary["by_defect_type"]["scratch"]["count"] == 2
    assert summary["by_defect_type"]["scratch"]["mean_f1"] == 0.3


def test_summarize_detection_reports_pseudo_mask_metrics() -> None:
    heatmap = np.zeros((16, 16), dtype=np.float32)
    heatmap[4:8, 5:9] = 0.9
    pseudo_mask = np.zeros((16, 16), dtype=np.uint8)
    pseudo_mask[4:8, 5:9] = 255

    summary = summarize_detection(heatmap, pseudo_mask, threshold=0.55)

    assert summary["pseudo_area_fraction"] == 16 / 256
    assert summary["peak_score"] == 0.9
    assert summary["precision"] == 1.0
    assert summary["recall"] == 1.0
    assert summary["f1"] == 1.0
