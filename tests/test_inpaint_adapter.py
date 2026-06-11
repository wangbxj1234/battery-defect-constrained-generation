from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from battery_defect_lab.inpaint_adapter import (
    DEFECT_TYPE_NAMES,
    InpaintBackend,
    InpaintBackendName,
    BACKEND_MODEL_IDS,
    dilate_mask,
    _flux_aligned_size,
    build_inpaint_requests,
    build_real_mask_requests,
    prompt_for_defect_type,
    resolve_defect_types,
    resolve_real_defect_pair_for_record,
    resize_mask_to_image,
)
from battery_defect_lab.inpaint_evaluation import (
    build_quality_report,
    compute_mask_iou,
    compute_outside_mae,
    compute_outside_ssim,
    evaluate_inpaint_sample,
)
from battery_defect_lab.lightweight_detector import LightweightPatchDetector


def _write(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if array.ndim == 2:
        Image.fromarray(array.astype(np.uint8), mode="L").save(path)
    else:
        Image.fromarray(array.astype(np.uint8), mode="RGB").save(path)


def test_resolve_defect_types_all_and_single() -> None:
    assert resolve_defect_types("all") == list(DEFECT_TYPE_NAMES)
    assert resolve_defect_types("coating_scratch") == ["coating_scratch"]


def test_resolve_defect_types_rejects_unknown() -> None:
    with pytest.raises(ValueError):
        resolve_defect_types("unknown_defect")


def test_prompt_for_defect_type_is_local_edit_instruction() -> None:
    prompt = prompt_for_defect_type("coating_scratch")
    assert "masked region" in prompt
    assert "unchanged" in prompt


def test_prompt_for_defect_type_supports_industrial_style() -> None:
    prompt = prompt_for_defect_type("pinholes", prompt_style="industrial")
    assert "electrode coating" in prompt
    assert "real inspection photo" in prompt
    assert "masked region" in prompt


def test_prompt_for_defect_type_supports_visible_industrial_style() -> None:
    prompt = prompt_for_defect_type("coating_gap", prompt_style="visible_industrial")
    assert "clearly visible" in prompt
    assert "inspection photo" in prompt
    assert "masked region" in prompt


def test_dilate_mask_expands_white_region() -> None:
    mask = Image.new("L", (9, 9), 0)
    mask.putpixel((4, 4), 255)

    dilated = dilate_mask(mask, pixels=1)

    assert np.asarray(dilated).sum() > np.asarray(mask).sum()
    assert dilated.getpixel((4, 4)) == 255


def test_build_inpaint_requests_cycles_masks_and_defect_types(tmp_path: Path) -> None:
    normal_a = tmp_path / "normal_a.png"
    normal_b = tmp_path / "normal_b.png"
    mask_a = tmp_path / "mask_a.png"
    mask_b = tmp_path / "mask_b.png"
    _write(normal_a, np.full((32, 32, 3), 120, dtype=np.uint8))
    _write(normal_b, np.full((32, 32, 3), 130, dtype=np.uint8))
    _write(mask_a, np.pad(np.ones((8, 8), dtype=np.uint8) * 255, ((8, 16), (10, 14))))
    _write(mask_b, np.pad(np.ones((6, 10), dtype=np.uint8) * 255, ((10, 16), (12, 12))))

    requests = build_inpaint_requests(
        [normal_a, normal_b],
        [mask_a, mask_b],
        defect_types=["coating_scratch", "pinholes"],
        seed=7,
    )

    assert len(requests) == 2
    assert requests[0].mask_path == mask_a
    assert requests[1].mask_path == mask_b
    assert requests[0].defect_type == "coating_scratch"
    assert requests[1].defect_type == "pinholes"


def test_build_inpaint_requests_uses_prompt_style(tmp_path: Path) -> None:
    normal = tmp_path / "normal.png"
    mask = tmp_path / "mask.png"
    _write(normal, np.full((32, 32, 3), 120, dtype=np.uint8))
    _write(mask, np.pad(np.ones((8, 8), dtype=np.uint8) * 255, ((8, 16), (10, 14))))

    requests = build_inpaint_requests(
        [normal],
        [mask],
        defect_types=["pinholes"],
        seed=7,
        prompt_style="industrial",
    )

    assert "real inspection photo" in requests[0].prompt


def test_build_real_mask_requests_pairs_normals_and_masks(tmp_path: Path) -> None:
    normal_root = tmp_path / "normals"
    mask_root = tmp_path / "masks"
    normal_root.mkdir()
    mask_root.mkdir()
    _write(normal_root / "n1.png", np.full((24, 24, 3), 100, dtype=np.uint8))
    _write(normal_root / "n2.png", np.full((24, 24, 3), 110, dtype=np.uint8))
    _write(mask_root / "m1.png", np.ones((24, 24), dtype=np.uint8) * 255)

    requests = build_real_mask_requests(
        normal_root,
        mask_root,
        defect_types=["wrinkle"],
        limit=2,
        seed=0,
    )
    assert len(requests) == 2
    assert all(request.defect_type == "wrinkle" for request in requests)


def test_resolve_real_defect_pair_for_record_maps_aligned_mask_to_source(tmp_path: Path) -> None:
    normal_root = tmp_path / "normals"
    mask_root = tmp_path / "masks"
    defect_root = tmp_path / "defects"
    for directory in (normal_root, mask_root, defect_root):
        directory.mkdir()
    _write(normal_root / "n1.png", np.full((24, 24, 3), 100, dtype=np.uint8))
    _write(mask_root / "img_a_mask.png", np.pad(np.ones((8, 8), dtype=np.uint8) * 255, ((4, 12), (6, 10))))
    _write(defect_root / "img_a.png", np.full((24, 24, 3), 50, dtype=np.uint8))

    record = {
        "mask": "aligned/mask_0000.png",
        "seed": 0,
    }
    defect_path, mask_path = resolve_real_defect_pair_for_record(
        record,
        real_mask_root=mask_root,
        real_defect_root=defect_root,
        normal_root=normal_root,
        limit=1,
    )
    assert defect_path.name == "img_a.png"
    assert mask_path.name == "img_a_mask.png"


def test_resize_mask_to_image_uses_nearest_neighbor() -> None:
    mask = Image.fromarray(np.array([[0, 255], [255, 0]], dtype=np.uint8), mode="L")
    resized = resize_mask_to_image(mask, (4, 4))
    assert resized.size == (4, 4)
    assert resized.mode == "L"


def test_flux_aligned_size_snaps_to_multiples_of_sixteen() -> None:
    assert _flux_aligned_size((640, 480)) == (640, 480)
    assert _flux_aligned_size((641, 481)) == (640, 480)


def test_flux_generate_passes_height_and_width(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    class FakeOutput:
        images = [Image.new("RGB", (640, 480), color=(120, 130, 140))]

    class FluxFillPipeline:
        def __call__(self, **kwargs):
            captured.update(kwargs)
            return FakeOutput()

    backend = InpaintBackend(InpaintBackendName.FLUX)
    monkeypatch.setattr(backend, "_load_pipeline", lambda: FluxFillPipeline())
    normal = Image.new("RGB", (640, 480), color=(100, 110, 120))
    mask = Image.new("L", (640, 480), 0)
    mask.paste(255, (280, 200, 360, 280))

    result = backend.generate(normal, mask, prompt="test prompt", seed=1)

    assert captured["height"] == 480
    assert captured["width"] == 640
    assert result.size == (640, 480)


def test_backend_model_ids_cover_all_backends() -> None:
    for backend in InpaintBackendName:
        assert backend in BACKEND_MODEL_IDS


def test_structure_preservation_metrics_on_synthetic_arrays() -> None:
    normal = np.full((32, 32), 100, dtype=np.uint8)
    generated = normal.copy()
    generated[10:14, 10:14] = 200
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[10:14, 10:14] = 255

    outside_mae = compute_outside_mae(normal, generated, mask)
    outside_ssim = compute_outside_ssim(normal, generated, mask)
    assert outside_mae == 0.0
    assert outside_ssim == pytest.approx(1.0, abs=1e-3)


def test_mask_iou_perfect_and_zero_overlap() -> None:
    a = np.zeros((16, 16), dtype=np.uint8)
    b = np.zeros((16, 16), dtype=np.uint8)
    a[2:6, 2:6] = 255
    b[2:6, 2:6] = 255
    assert compute_mask_iou(a, b) == 1.0

    c = np.zeros((16, 16), dtype=np.uint8)
    c[10:14, 10:14] = 255
    assert compute_mask_iou(a, c) == 0.0


def test_evaluate_inpaint_sample_returns_three_metric_groups() -> None:
    normal = np.full((48, 48), 90, dtype=np.uint8)
    generated = normal.copy()
    generated[20:28, 20:28] = 220
    mask = np.zeros((48, 48), dtype=np.uint8)
    mask[20:28, 20:28] = 255
    detector = LightweightPatchDetector(window=7).fit([normal])

    sample = evaluate_inpaint_sample(
        normal=normal,
        generated=generated,
        input_mask=mask,
        detector=detector,
        source_image="normal.png",
        mask_path="mask.png",
        synthetic_image="generated.png",
        defect_type="coating_scratch",
        backend="sd2-inpaint",
    )

    assert sample.structure.outside_mae == 0.0
    assert sample.detectability.inside_peak_score >= sample.detectability.inside_mean_score
    assert 0.0 <= sample.alignment.iou <= 1.0


def test_build_quality_report_groups_by_defect_type_and_backend() -> None:
    normal = np.full((32, 32), 80, dtype=np.uint8)
    generated = normal.copy()
    generated[8:12, 8:12] = 200
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[8:12, 8:12] = 255
    detector = LightweightPatchDetector(window=7).fit([normal])
    sample_a = evaluate_inpaint_sample(
        normal=normal,
        generated=generated,
        input_mask=mask,
        detector=detector,
        source_image="a.png",
        mask_path="m.png",
        synthetic_image="g.png",
        defect_type="coating_scratch",
        backend="flux-fill",
    )
    sample_b = evaluate_inpaint_sample(
        normal=normal,
        generated=generated,
        input_mask=mask,
        detector=detector,
        source_image="b.png",
        mask_path="m.png",
        synthetic_image="g2.png",
        defect_type="pinholes",
        backend="sd2-inpaint",
    )

    report = build_quality_report([sample_a, sample_b])
    assert report.num_samples == 2
    assert "coating_scratch" in report.by_defect_type
    assert "pinholes" in report.by_defect_type
    assert "flux-fill" in report.by_backend
    assert "sd2-inpaint" in report.by_backend
