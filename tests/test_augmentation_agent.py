from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from battery_defect_lab.augmentation.agent_runner import (
    AugmentationConfig,
    run_augmentation,
    select_clean_images,
)
from battery_defect_lab.augmentation.dataset_writer import (
    AugmentationWriter,
    final_label_mask,
    mask_to_bbox,
    primary_class,
    yolo_line,
)
from battery_defect_lab.augmentation.placement import (
    MaskPlacementSampler,
    PlacementError,
    placement_diversity_ok,
)
from battery_defect_lab.augmentation.realism_gate import RealismGate
from battery_defect_lab.augmentation.template_library import TemplateLibrary, load_template_assets
from battery_defect_lab.lightweight_detector import LightweightPatchDetector
from battery_defect_lab.prompt_agent import AdaptivePromptPolicy, PromptOptimizationAgent

IMG_H, IMG_W = 40, 50


def _clean_rgb(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.full((IMG_H, IMG_W, 3), 180, dtype=np.int16)
    noise = rng.integers(-6, 7, size=(IMG_H, IMG_W, 1))
    return np.clip(base + noise, 0, 255).astype(np.uint8)


def _crop_and_mask() -> tuple[np.ndarray, np.ndarray]:
    crop = np.full((8, 6, 3), 20, dtype=np.uint8)  # dark defect texture
    mask = np.full((8, 6), 255, dtype=np.uint8)
    return crop, mask


# ---------------------------------------------------------------------------
# Placement
# ---------------------------------------------------------------------------
def test_placement_stays_in_bounds_and_pastes_defect() -> None:
    clean = _clean_rgb()
    crop, mask = _crop_and_mask()
    sampler = MaskPlacementSampler(enable_rotation=False, enable_flip=False)
    rng = np.random.default_rng(1)
    for _ in range(50):
        placed = sampler.sample(
            clean_rgb=clean, defect_crop=crop, mask_crop=mask, types=("unclassified",), rng=rng
        )
        x0, y0, w, h = placed.bbox
        assert 0 <= x0 and x0 + w <= IMG_W
        assert 0 <= y0 and y0 + h <= IMG_H
        assert placed.placed_mask.shape == (IMG_H, IMG_W)
        region = placed.placed_reference[y0 : y0 + h, x0 : x0 + w]
        assert np.all(region == 20)


def test_placement_rotation_keeps_mask_in_bounds() -> None:
    clean = _clean_rgb()
    crop, mask = _crop_and_mask()
    sampler = MaskPlacementSampler(enable_rotation=True, enable_flip=True)
    rng = np.random.default_rng(7)
    for _ in range(50):
        placed = sampler.sample(
            clean_rgb=clean, defect_crop=crop, mask_crop=mask, types=("unclassified",), rng=rng
        )
        ys, xs = np.where(placed.placed_mask > 0)
        assert ys.min() >= 0 and ys.max() < IMG_H
        assert xs.min() >= 0 and xs.max() < IMG_W


def test_placement_raises_when_template_too_large() -> None:
    clean = _clean_rgb()
    big_crop = np.zeros((IMG_H + 5, 6, 3), dtype=np.uint8)
    big_mask = np.full((IMG_H + 5, 6), 255, dtype=np.uint8)
    sampler = MaskPlacementSampler(enable_rotation=False, enable_flip=False, max_tries=5)
    with pytest.raises(PlacementError):
        sampler.sample(
            clean_rgb=clean, defect_crop=big_crop, mask_crop=big_mask, types=("x",), rng=np.random.default_rng(0)
        )


def test_diversity_rejects_overlap_accepts_distance() -> None:
    clean = _clean_rgb()
    crop, mask = _crop_and_mask()
    sampler = MaskPlacementSampler(enable_rotation=False, enable_flip=False)

    def place_at(x0: int, y0: int):
        rng = np.random.default_rng(0)
        # brute force until sampler lands a placement, then override deterministically
        placed = sampler.sample(clean_rgb=clean, defect_crop=crop, mask_crop=mask, types=("x",), rng=rng)
        pm = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
        pm[y0 : y0 + 8, x0 : x0 + 6] = 255
        return type(placed)(pm, placed.placed_reference, (x0, y0, 6, 8), placed.transform, placed.types)

    first = place_at(0, 0)
    overlap = place_at(1, 1)
    far = place_at(40, 30)
    assert placement_diversity_ok(far, [first], min_center_distance=20.0, max_mask_iou=0.3)
    assert not placement_diversity_ok(overlap, [first], min_center_distance=20.0, max_mask_iou=0.3)


# ---------------------------------------------------------------------------
# Label writer
# ---------------------------------------------------------------------------
def test_final_label_mask_is_tight_and_within_placed() -> None:
    normal = np.full((IMG_H, IMG_W), 180, dtype=np.uint8)
    generated = normal.copy()
    generated[10:18, 8:14] = 20  # strong defect inside the placed region
    placed_mask = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
    placed_mask[10:18, 8:14] = 255
    label = final_label_mask(normal=normal, generated=generated, placed_mask=placed_mask, placed_dilation=3)
    assert label.dtype == np.uint8
    assert (label > 0).any()
    # label must not leak far outside the dilated placed region
    outside = label.copy()
    outside[7:21, 5:17] = 0
    assert not (outside > 0).any()


def test_mask_to_bbox_and_yolo_line() -> None:
    mask = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
    mask[10:18, 8:14] = 255
    bbox = mask_to_bbox(mask)
    assert bbox == (8, 10, 6, 8)
    line = yolo_line(0, bbox, img_w=IMG_W, img_h=IMG_H)
    parts = line.split()
    assert parts[0] == "0"
    assert 0.0 < float(parts[1]) < 1.0
    assert mask_to_bbox(np.zeros((4, 4), dtype=np.uint8)) is None


def test_primary_class_prefers_known_type() -> None:
    class_id, name = primary_class(("unclassified", "Surface_Crack"))
    assert name == "Surface_Crack"
    assert class_id == 0


# ---------------------------------------------------------------------------
# Realism gate
# ---------------------------------------------------------------------------
def _fit_detector() -> LightweightPatchDetector:
    rng = np.random.default_rng(0)
    normals = [
        np.clip(np.full((IMG_H, IMG_W), 180) + rng.integers(-6, 7, (IMG_H, IMG_W)), 0, 255).astype(np.uint8)
        for _ in range(30)
    ]
    return LightweightPatchDetector(window=7).fit(normals)


def test_realism_gate_passes_visible_defect_and_fails_noop() -> None:
    detector = _fit_detector()
    gate = RealismGate(detector, min_inside_peak_score=0.3, min_contrast_ratio=1.3, max_seam_mae=20.0)
    normal = _clean_rgb(5)  # in-distribution noisy clean image
    mask = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
    mask[12:22, 16:26] = 255

    defect = normal.copy()
    defect[12:22, 16:26] = 20
    assert gate.evaluate(normal=normal, generated=defect, mask=mask).passed

    # A different in-distribution clean image has no anomalous region -> rejected.
    noop = _clean_rgb(6)
    assert not gate.evaluate(normal=normal, generated=noop, mask=mask).passed


# ---------------------------------------------------------------------------
# Template library
# ---------------------------------------------------------------------------
def _build_template_dataset(root: Path) -> tuple[Path, Path]:
    mask_root = root / "ground_truth"
    defect_root = root / "defects"
    mask_root.mkdir(parents=True)
    defect_root.mkdir(parents=True)
    defect = np.full((IMG_H, IMG_W, 3), 30, dtype=np.uint8)
    mask = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
    mask[14:22, 18:26] = 255  # 64 px / 2000 = 0.032 area fraction
    Image.fromarray(defect, mode="RGB").save(defect_root / "deftest.png")
    Image.fromarray(mask, mode="L").save(mask_root / "deftest_mask.png")
    return mask_root, defect_root


def test_template_library_and_assets(tmp_path: Path) -> None:
    mask_root, defect_root = _build_template_dataset(tmp_path)
    library = TemplateLibrary.from_roots(
        mask_root=mask_root, defect_root=defect_root, labels_csv=tmp_path / "missing.csv"
    )
    assert len(library) == 1
    template = library.sample(np.random.default_rng(0))
    assets = load_template_assets(template, (IMG_W, IMG_H))
    assert assets.mask_crop.shape == (8, 8)
    assert assets.defect_crop.shape == (8, 8, 3)
    assert assets.types == ("unclassified",)


# ---------------------------------------------------------------------------
# End-to-end (stubbed generate, no GPU)
# ---------------------------------------------------------------------------
def _build_full_dataset(root: Path) -> tuple[Path, Path, Path]:
    mask_root, defect_root = _build_template_dataset(root)
    normal_root = root / "normals"
    normal_root.mkdir()
    for index in range(2):
        Image.fromarray(_clean_rgb(index), mode="RGB").save(normal_root / f"normal_{index}.png")
    return normal_root, defect_root, mask_root


def test_run_augmentation_end_to_end_stub(tmp_path: Path) -> None:
    normal_root, defect_root, mask_root = _build_full_dataset(tmp_path)
    output_root = tmp_path / "out"

    library = TemplateLibrary.from_roots(
        mask_root=mask_root, defect_root=defect_root, labels_csv=tmp_path / "missing.csv"
    )
    clean_paths = select_clean_images(normal_root)
    assert len(clean_paths) == 2

    detector = _fit_detector()
    gate = RealismGate(detector, min_inside_peak_score=0.2, min_contrast_ratio=1.2, max_seam_mae=40.0)
    sampler = MaskPlacementSampler(enable_rotation=True, enable_flip=True)
    agent = PromptOptimizationAgent(policy=AdaptivePromptPolicy())
    writer = AugmentationWriter(output_root=output_root)
    config = AugmentationConfig(variants_per_image=2, max_attempts=2, min_center_distance=8.0, max_placement_iou=0.4)

    def generate_factory(normal_pil, placed_reference_pil, placed_mask):
        # Stub generator: "generate" returns the real-pasted reference, so the defect is
        # clearly present inside the placed mask without loading any diffusion pipeline.
        reference_arr = np.asarray(placed_reference_pil.convert("RGB"), dtype=np.uint8)

        def generate(prompt, params, plan):
            return reference_arr

        return generate

    run_augmentation(
        clean_paths=clean_paths,
        library=library,
        sampler=sampler,
        agent=agent,
        gate=gate,
        writer=writer,
        generate_factory=generate_factory,
        config=config,
        rng=np.random.default_rng(0),
    )
    summary = writer.finalize(config={"paradigm": "test"})

    assert summary["num_variants"] >= 1
    assert summary["num_source_images"] >= 1
    for record in writer.records:
        assert Path(record["image"]).is_file()
        assert Path(record["mask"]).is_file()
        assert Path(record["label"]).is_file()
        assert record["bbox_xywh"] is not None
    assert (output_root / "manifest.json").is_file()
    assert (output_root / "summary.json").is_file()
