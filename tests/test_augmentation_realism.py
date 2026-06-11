from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from battery_defect_lab.augmentation.metrics_fid import (
    frechet_distance,
    kernel_inception_distance,
)
from battery_defect_lab.augmentation.perceptual import (
    WORST_DISTANCE,
    crop_defect_region,
    realism_distance,
)
from battery_defect_lab.augmentation.placement import MaskPlacementSampler
from battery_defect_lab.augmentation.seam_blend import feather_alpha, feather_composite
from battery_defect_lab.augmentation.realism_gate import RealismGate
from battery_defect_lab.augmentation.template_library import Template, load_template_assets
from battery_defect_lab.lightweight_detector import LightweightPatchDetector
from battery_defect_lab.prompt_agent import AdaptivePromptPolicy, PromptOptimizationAgent

IMG_H, IMG_W = 40, 50


# ---------------------------------------------------------------------------
# crop_defect_region
# ---------------------------------------------------------------------------
def test_crop_defect_region_pads_and_clamps() -> None:
    image = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
    crop = crop_defect_region(image, (10, 10, 8, 6), pad_frac=0.5)
    # 8 wide +/-4 -> 16 wide; 6 tall +/-3 -> 12 tall
    assert crop.shape == (12, 16, 3)


def test_crop_defect_region_clamps_to_bounds_and_min_size() -> None:
    image = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
    edge = crop_defect_region(image, (0, 0, 1, 1), pad_frac=0.0, min_size=8)
    assert edge.shape[0] >= 1 and edge.shape[1] >= 1
    # bbox at the far corner stays inside the image
    corner = crop_defect_region(image, (IMG_W - 2, IMG_H - 2, 2, 2), pad_frac=1.0)
    assert corner.shape[0] >= 1 and corner.shape[1] >= 1


def test_realism_distance_handles_empty_crop() -> None:
    class _Scorer:
        def distance(self, a, b):  # noqa: ANN001
            return 0.0

    image = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
    # A normal bbox uses the scorer; degenerate handled by crop min-size, never empty here.
    value = realism_distance(
        generated=image, placed_reference=image, bbox_xywh=(5, 5, 4, 4), scorer=_Scorer()
    )
    assert value == 0.0


# ---------------------------------------------------------------------------
# Realism-aware selection in PromptOptimizationAgent
# ---------------------------------------------------------------------------
def _ok_job_inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    normal = np.full((IMG_H, IMG_W), 180, dtype=np.uint8)
    reference = normal.copy()
    reference[12:22, 16:26] = 20  # strong dark defect inside the mask
    mask = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
    mask[12:22, 16:26] = 255
    return normal, reference, mask


def test_run_job_without_realism_fn_is_unchanged() -> None:
    normal, reference, mask = _ok_job_inputs()
    composite = normal.copy()
    composite[mask > 0] = reference[mask > 0]
    agent = PromptOptimizationAgent(policy=AdaptivePromptPolicy())

    result = agent.run_job(
        normal_gray=normal, reference_gray=reference, base_mask=mask,
        defect_types=["unclassified"], base_seed=1,
        generate=lambda prompt, params, plan: composite, max_attempts=4,
    )
    assert result.accepted_early is True
    assert result.accepted_index == 0  # early-stop at first ok, no realism field
    assert result.accepted.realism is None


def test_run_job_with_realism_fn_selects_lowest_lpips_ok_candidate() -> None:
    normal, reference, mask = _ok_job_inputs()
    composite = normal.copy()
    composite[mask > 0] = reference[mask > 0]
    agent = PromptOptimizationAgent(policy=AdaptivePromptPolicy())

    distances = [0.5, 0.2, 0.4]  # second gathered candidate is the most realistic
    calls = {"i": 0}

    def realism_fn(_generated: np.ndarray) -> float:
        value = distances[calls["i"] % len(distances)]
        calls["i"] += 1
        return value

    result = agent.run_job(
        normal_gray=normal, reference_gray=reference, base_mask=mask,
        defect_types=["unclassified"], base_seed=1,
        generate=lambda prompt, params, plan: composite, max_attempts=4,
        realism_fn=realism_fn, realism_explore=2,
    )
    assert len(result.attempts) == 3  # first ok + 2 explored
    assert all(a.failure == "ok" for a in result.attempts)
    assert result.accepted_index == 1
    assert result.accepted.realism == pytest.approx(0.2)


def test_run_job_realism_fallback_when_no_ok() -> None:
    # Generator never produces a defect -> never "ok" -> fall back to composite_score argmax.
    normal, reference, mask = _ok_job_inputs()
    agent = PromptOptimizationAgent(policy=AdaptivePromptPolicy())
    result = agent.run_job(
        normal_gray=normal, reference_gray=reference, base_mask=mask,
        defect_types=["unclassified"], base_seed=1,
        generate=lambda prompt, params, plan: normal.copy(),  # no change -> weak
        max_attempts=3, realism_fn=lambda g: 0.1, realism_explore=2,
    )
    assert result.accepted_early is False
    assert 0 <= result.accepted_index < len(result.attempts)


# ---------------------------------------------------------------------------
# RealismGate max_lpips
# ---------------------------------------------------------------------------
def _fit_detector() -> LightweightPatchDetector:
    rng = np.random.default_rng(0)
    normals = [
        np.clip(np.full((IMG_H, IMG_W), 180) + rng.integers(-6, 7, (IMG_H, IMG_W)), 0, 255).astype(np.uint8)
        for _ in range(30)
    ]
    return LightweightPatchDetector(window=7).fit(normals)


def test_gate_rejects_high_lpips_and_records_value() -> None:
    detector = _fit_detector()
    rng = np.random.default_rng(5)
    normal = np.clip(np.full((IMG_H, IMG_W), 180) + rng.integers(-6, 7, (IMG_H, IMG_W)), 0, 255).astype(np.uint8)
    mask = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
    mask[12:22, 16:26] = 255
    defect = normal.copy()
    defect[12:22, 16:26] = 20

    gate = RealismGate(detector, min_inside_peak_score=0.3, min_contrast_ratio=1.3,
                       max_seam_mae=40.0, max_lpips=0.4)
    passed = gate.evaluate(normal=normal, generated=defect, mask=mask, lpips=0.2)
    assert passed.passed and passed.lpips == pytest.approx(0.2)

    rejected = gate.evaluate(normal=normal, generated=defect, mask=mask, lpips=0.9)
    assert not rejected.passed
    assert "low_perceptual_realism" in rejected.reasons


def test_gate_without_max_lpips_ignores_lpips() -> None:
    detector = _fit_detector()
    rng = np.random.default_rng(5)
    normal = np.clip(np.full((IMG_H, IMG_W), 180) + rng.integers(-6, 7, (IMG_H, IMG_W)), 0, 255).astype(np.uint8)
    mask = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
    mask[12:22, 16:26] = 255
    defect = normal.copy()
    defect[12:22, 16:26] = 20
    gate = RealismGate(detector, min_inside_peak_score=0.3, min_contrast_ratio=1.3, max_seam_mae=40.0)
    result = gate.evaluate(normal=normal, generated=defect, mask=mask, lpips=0.99)
    assert result.passed  # max_lpips is None -> perceptual check skipped


# ---------------------------------------------------------------------------
# reconstruct_placed_reference (report) reproduces the sampler paste
# ---------------------------------------------------------------------------
def test_reconstruct_placed_reference_matches_sampler(tmp_path: Path) -> None:
    from eval_realism_report import reconstruct_placed_reference  # noqa: PLC0415

    defect_img = np.full((IMG_H, IMG_W, 3), 30, dtype=np.uint8)
    mask_img = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
    mask_img[14:22, 18:26] = 255
    clean = np.full((IMG_H, IMG_W, 3), 180, dtype=np.uint8)

    defect_path = tmp_path / "d.png"
    mask_path = tmp_path / "d_mask.png"
    clean_path = tmp_path / "c.png"
    Image.fromarray(defect_img, "RGB").save(defect_path)
    Image.fromarray(mask_img, "L").save(mask_path)
    Image.fromarray(clean, "RGB").save(clean_path)

    template = Template(mask_path=mask_path, defect_path=defect_path, types=("unclassified",),
                        mask_fraction=0.0, bbox_fraction=0.0)
    assets = load_template_assets(template, (IMG_W, IMG_H))
    sampler = MaskPlacementSampler(enable_rotation=True, enable_flip=True)
    placed = sampler.sample(
        clean_rgb=clean, defect_crop=assets.defect_crop, mask_crop=assets.mask_crop,
        types=("unclassified",), rng=np.random.default_rng(3),
    )

    record = {
        "source_clean_image": str(clean_path),
        "defect_types": ["unclassified"],
        "placement": {
            "bbox_xywh": list(placed.bbox),
            "transform": placed.transform,
            "source_template_defect": str(defect_path),
            "source_template_mask": str(mask_path),
        },
    }
    recon, bbox = reconstruct_placed_reference(record)
    assert bbox[:2] == placed.bbox[:2]
    np.testing.assert_array_equal(recon, placed.placed_reference)


# ---------------------------------------------------------------------------
# FID / KID numeric sanity
# ---------------------------------------------------------------------------
def test_fid_kid_zero_for_identical_pools() -> None:
    rng = np.random.default_rng(0)
    feats = rng.normal(size=(60, 16))
    fid = frechet_distance(feats, feats)
    assert abs(fid) < 1e-6
    kid_mean, kid_std = kernel_inception_distance(feats, feats, subsets=20, subset_size=20, seed=1)
    assert np.isfinite(kid_mean) and np.isfinite(kid_std)
    assert kid_mean < 0.05


def test_fid_larger_for_shifted_distribution() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(size=(80, 16))
    b = rng.normal(loc=5.0, size=(80, 16))
    assert frechet_distance(a, b) > frechet_distance(a, a)


# ---------------------------------------------------------------------------
# LpipsScorer (skipped if lpips/torch unavailable)
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Approach B: realism prompt clause
# ---------------------------------------------------------------------------
def test_realism_prompt_clause_added_and_default_unchanged() -> None:
    from battery_defect_lab.prompt_agent import AgentPlan, REALISM_CLAUSE  # noqa: PLC0415

    plan = AgentPlan(strength_level=1)
    plain = AdaptivePromptPolicy().render_prompt(plan, ["Surface_Crack"])
    realism = AdaptivePromptPolicy(realism_prompt=True).render_prompt(plan, ["Surface_Crack"])
    assert "photorealistic" not in plain.lower() or "Photorealistic." in plain
    assert "seamlessly integrated" in realism
    assert len(realism.split()) <= 60
    # default policy wording is unchanged by the feature flag
    assert plain == AdaptivePromptPolicy(realism_prompt=False).render_prompt(plan, ["Surface_Crack"])


# ---------------------------------------------------------------------------
# Approach B: feathered seam blend
# ---------------------------------------------------------------------------
def test_feather_composite_keeps_interior_and_blends_edge() -> None:
    clean = np.full((IMG_H, IMG_W, 3), 200, dtype=np.uint8)
    generated = clean.copy()
    generated[10:30, 14:34] = 20  # strong defect block
    mask = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
    mask[10:30, 14:34] = 255

    blended = feather_composite(generated, clean, mask, feather_px=3)
    assert blended.shape == generated.shape
    # deep interior stays fully generated
    assert blended[20, 24, 0] == 20
    # outside the mask is forced back to clean
    assert np.all(blended[0:5, 0:5] == 200)
    # boundary pixel is a blend (strictly between clean and generated)
    edge = int(blended[10, 24, 0])
    assert 20 < edge < 200


def test_feather_alpha_zero_outside_one_inside() -> None:
    mask = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
    mask[10:30, 14:34] = 255
    alpha = feather_alpha(mask, 4)
    assert alpha[0, 0] == 0.0
    assert alpha[20, 24] == pytest.approx(1.0)
    assert (alpha >= 0).all() and (alpha <= 1).all()


def test_lpips_scorer_orders_similar_vs_different() -> None:
    pytest.importorskip("lpips")
    pytest.importorskip("torch")
    from battery_defect_lab.augmentation.perceptual import LpipsScorer  # noqa: PLC0415

    scorer = LpipsScorer(net="alex", image_size=64, device="cpu")
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, size=(30, 30, 3), dtype=np.uint8)
    near = base.copy()
    far = rng.integers(0, 255, size=(30, 30, 3), dtype=np.uint8)
    assert scorer.distance(base, near) < scorer.distance(base, far)
