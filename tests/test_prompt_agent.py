from __future__ import annotations

import numpy as np

from battery_defect_lab.prompt_agent import (
    BASE_MASK_DILATION,
    GUIDANCE_LADDER,
    AdaptivePromptPolicy,
    AgentPlan,
    AttemptMetrics,
    PromptOptimizationAgent,
    advance_plan,
    classify_failure,
    composite_score,
    measure_iou_ceiling,
)


def _block_mask(size: int, top: int, bottom: int, left: int, right: int) -> np.ndarray:
    mask = np.zeros((size, size), dtype=np.uint8)
    mask[top:bottom, left:right] = 255
    return mask


def test_measure_iou_ceiling_full_coverage() -> None:
    size = 20
    normal = np.full((size, size), 100, dtype=np.uint8)
    mask = _block_mask(size, 8, 12, 8, 12)
    reference = normal.copy()
    reference[mask > 0] = 200

    ceiling = measure_iou_ceiling(normal_gray=normal, reference_gray=reference, mask=mask)

    assert ceiling == 1.0


def test_measure_iou_ceiling_partial_coverage() -> None:
    size = 20
    normal = np.full((size, size), 100, dtype=np.uint8)
    mask = _block_mask(size, 8, 12, 8, 12)
    reference = normal.copy()
    # Only the left half of the mask actually differs from normal.
    reference[8:12, 8:10] = 200

    ceiling = measure_iou_ceiling(normal_gray=normal, reference_gray=reference, mask=mask)

    assert abs(ceiling - 0.5) < 1e-6


def _metrics(*, iou: float, inside_mae: float, outside_mae: float, outside_ssim: float, pseudo: float, mask: float) -> AttemptMetrics:
    return AttemptMetrics(
        iou=iou,
        inside_mae=inside_mae,
        outside_mae=outside_mae,
        outside_ssim=outside_ssim,
        pseudo_area_fraction=pseudo,
        mask_fraction=mask,
    )


def test_classify_failure_ok() -> None:
    metrics = _metrics(iou=0.8, inside_mae=20, outside_mae=0.1, outside_ssim=0.999, pseudo=0.05, mask=0.05)
    assert classify_failure(metrics, target_iou=0.7) == "ok"


def test_classify_failure_overflow_by_area() -> None:
    metrics = _metrics(iou=0.3, inside_mae=20, outside_mae=1.0, outside_ssim=0.999, pseudo=0.20, mask=0.05)
    assert classify_failure(metrics, target_iou=0.7) == "overflow"


def test_classify_failure_overflow_by_ssim() -> None:
    metrics = _metrics(iou=0.3, inside_mae=20, outside_mae=5.0, outside_ssim=0.90, pseudo=0.05, mask=0.05)
    assert classify_failure(metrics, target_iou=0.7) == "overflow"


def test_classify_failure_weak() -> None:
    metrics = _metrics(iou=0.3, inside_mae=2.0, outside_mae=0.1, outside_ssim=0.999, pseudo=0.05, mask=0.05)
    assert classify_failure(metrics, target_iou=0.7) == "weak"


def test_classify_failure_mislocated() -> None:
    metrics = _metrics(iou=0.3, inside_mae=20.0, outside_mae=0.1, outside_ssim=0.999, pseudo=0.05, mask=0.05)
    assert classify_failure(metrics, target_iou=0.7) == "mislocated"


def test_advance_plan_weak_raises_strength() -> None:
    plan = AgentPlan(strength_level=1, containment_level=0, seed_offset=0)
    nxt = advance_plan(plan, "weak")
    assert nxt.strength_level == 2
    assert nxt.seed_offset == 1
    assert nxt.containment_level == 0


def test_advance_plan_overflow_tightens_containment_keeps_strength() -> None:
    plan = AgentPlan(strength_level=2, containment_level=0, seed_offset=0)
    nxt = advance_plan(plan, "overflow")
    assert nxt.containment_level == 1
    assert nxt.strength_level == 2
    assert nxt.seed_offset == 1


def test_advance_plan_mislocated_tightens_containment() -> None:
    plan = AgentPlan(strength_level=1, containment_level=0, seed_offset=0)
    nxt = advance_plan(plan, "mislocated")
    assert nxt.containment_level == 1
    assert nxt.strength_level == 1
    assert nxt.seed_offset == 1


def test_advance_plan_clamps_levels() -> None:
    plan = AgentPlan(strength_level=len(GUIDANCE_LADDER) - 1, containment_level=BASE_MASK_DILATION, seed_offset=0)
    weak = advance_plan(plan, "weak")
    assert weak.strength_level == len(GUIDANCE_LADDER) - 1
    overflow = advance_plan(plan, "overflow")
    assert overflow.containment_level == BASE_MASK_DILATION


def test_composite_score_prefers_higher_iou() -> None:
    low = _metrics(iou=0.3, inside_mae=20, outside_mae=0.1, outside_ssim=0.999, pseudo=0.05, mask=0.05)
    high = _metrics(iou=0.6, inside_mae=20, outside_mae=0.1, outside_ssim=0.999, pseudo=0.05, mask=0.05)
    assert composite_score(high) > composite_score(low)


def test_composite_score_penalizes_structural_damage() -> None:
    clean = _metrics(iou=0.5, inside_mae=20, outside_mae=0.1, outside_ssim=0.999, pseudo=0.05, mask=0.05)
    damaged = _metrics(iou=0.5, inside_mae=20, outside_mae=5.0, outside_ssim=0.90, pseudo=0.05, mask=0.05)
    assert composite_score(clean) > composite_score(damaged)


def test_policy_params_escalate_with_strength_and_containment() -> None:
    policy = AdaptivePromptPolicy()
    low = policy.params_for(AgentPlan(strength_level=0, containment_level=0, seed_offset=0), base_seed=10)
    high = policy.params_for(AgentPlan(strength_level=2, containment_level=2, seed_offset=1), base_seed=10)
    assert high.guidance_scale > low.guidance_scale
    assert high.num_inference_steps >= low.num_inference_steps
    assert high.mask_dilation_pixels < low.mask_dilation_pixels
    assert high.seed != low.seed


def test_policy_uses_clean_negative_prompt_above_baseline() -> None:
    from battery_defect_lab.inpaint_adapter import DEFAULT_NEGATIVE_PROMPT
    from battery_defect_lab.prompt_agent import CLEAN_NEGATIVE_PROMPT

    policy = AdaptivePromptPolicy()
    baseline = policy.params_for(AgentPlan(strength_level=0), base_seed=10)
    escalated = policy.params_for(AgentPlan(strength_level=2), base_seed=10)
    assert baseline.negative_prompt == DEFAULT_NEGATIVE_PROMPT
    assert baseline.true_cfg_scale == 1.0
    assert escalated.negative_prompt == CLEAN_NEGATIVE_PROMPT
    assert escalated.true_cfg_scale > 1.0


def test_policy_prompt_mentions_type_and_grows_with_strength() -> None:
    policy = AdaptivePromptPolicy()
    weak = policy.render_prompt(AgentPlan(strength_level=0), ["Surface_Crack"])
    strong = policy.render_prompt(AgentPlan(strength_level=3, containment_level=1), ["Surface_Crack"])
    assert "Surface_Crack" in weak
    assert "Maximize visibility" in strong
    assert "inside the mask only" in strong
    assert len(strong.split()) <= 45


class _RampGenerator:
    """Mock generator: attempt i fills a growing fraction of the mask."""

    def __init__(self, normal: np.ndarray, mask: np.ndarray, fractions: list[float]) -> None:
        self.normal = normal
        self.mask_indices = np.argwhere(mask > 0)
        self.fractions = fractions
        self.calls = 0

    def __call__(self, prompt, params, plan) -> np.ndarray:
        fraction = self.fractions[min(self.calls, len(self.fractions) - 1)]
        self.calls += 1
        generated = self.normal.copy()
        count = int(round(fraction * len(self.mask_indices)))
        for row, col in self.mask_indices[:count]:
            generated[row, col] = 150
        return generated


def _ceiling_one_setup() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    size = 20
    normal = np.full((size, size), 100, dtype=np.uint8)
    mask = _block_mask(size, 8, 12, 8, 12)
    reference = normal.copy()
    reference[mask > 0] = 200
    return normal, reference, mask


def test_agent_stops_early_when_target_reached() -> None:
    normal, reference, mask = _ceiling_one_setup()
    generator = _RampGenerator(normal, mask, fractions=[0.3, 0.6, 1.0])
    agent = PromptOptimizationAgent()

    result = agent.run_job(
        normal_gray=normal,
        reference_gray=reference,
        base_mask=mask,
        defect_types=["Surface_Crack"],
        base_seed=5252,
        generate=generator,
        max_attempts=5,
        ceiling_ratio=0.9,
    )

    assert result.ceiling == 1.0
    assert abs(result.target_iou - 0.9) < 1e-6
    assert result.accepted_early is True
    assert result.accepted_index == 2
    assert len(result.attempts) == 3
    assert result.accepted.metrics.iou >= result.target_iou


def test_agent_returns_best_attempt_when_target_not_reached() -> None:
    normal, reference, mask = _ceiling_one_setup()
    generator = _RampGenerator(normal, mask, fractions=[0.3, 0.6])
    agent = PromptOptimizationAgent()

    result = agent.run_job(
        normal_gray=normal,
        reference_gray=reference,
        base_mask=mask,
        defect_types=["Surface_Crack"],
        base_seed=5252,
        generate=generator,
        max_attempts=2,
        ceiling_ratio=0.9,
    )

    assert result.accepted_early is False
    assert result.accepted_index == 1
    assert result.accepted.metrics.iou > result.attempts[0].metrics.iou
