"""Compound prompt-optimization agent for FLUX Kontext reference inpainting.

The agent treats each (normal, reference, mask) job as an optimization problem:

1. Measure an IoU *ceiling* by compositing the real reference defect into the mask
   and scoring it with the exact same diff-based metric used for generated images.
2. Set a per-job ``target_iou = ceiling_ratio * ceiling``.
3. Generate with an adaptive prompt tier (text wording + generation parameters),
   evaluate the result, and -- when the defect metric is poor -- classify the
   failure and escalate to a more suitable prompt/parameters, regenerating until
   the target is met or the attempt budget is exhausted.

Generation is injected as a callback so the controller is fully unit-testable
without loading a diffusion pipeline. All metrics are computed on numpy arrays
and reuse the project's existing diff-mask / SSIM helpers so the numbers stay
comparable with the historical evaluation pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable, Protocol

import numpy as np

from battery_defect_lab.infinity_adapter import pseudo_mask_from_difference
from battery_defect_lab.inpaint_adapter import DEFAULT_NEGATIVE_PROMPT
from battery_defect_lab.inpaint_evaluation import compute_mask_iou, compute_outside_ssim
from battery_defect_lab.kontext_prompts import COATINGVISION_DEFECT_TYPES, TYPE_MORPHOLOGY

DIFF_QUANTILE = 0.92
MAX_PROMPT_WORDS = 45
MAX_PROMPT_WORDS_REALISM = 60

# Approach B generation-side lever: a realism-oriented closing clause that steers the
# edit toward natural, seamlessly integrated defect texture rather than a painted overlay.
REALISM_CLAUSE = (
    "Photorealistic defect with natural micro-texture, matching the surrounding coating's "
    "grain, lighting and color; seamlessly integrated, no painterly or cartoonish overlay, "
    "no halo or visible paste edge."
)

# Failure thresholds (inside/outside MAE are on the 0-255 gray scale).
WEAK_INSIDE_MAE = 8.0
OVERFLOW_AREA_RATIO = 1.6
OUTSIDE_SSIM_FLOOR = 0.985

# Escalation ladders. Index = strength_level; values clamp at the last entry.
#
# The dominant lever for unlocking a stronger FLUX Kontext edit is *contrastive*
# negative prompting: from level 1 we point the negative prompt at a pristine,
# defect-free coating and turn on real CFG (true_cfg_scale > 1) so guidance pushes
# the generation AWAY from "clean" and TOWARD a visible defect. Plain guidance_scale
# is kept near the FLUX-dev sweet spot because cranking it does not strengthen edits.
GUIDANCE_LADDER = (3.5, 3.5, 4.0, 4.5)
TRUE_CFG_LADDER = (1.0, 2.0, 3.0, 4.0)
STEPS_LADDER = (28, 32, 40, 48)
BASE_MASK_DILATION = 3
SEED_STRIDE = 1000

# Negative prompt that describes the *normal* coating, so CFG steers toward defects.
CLEAN_NEGATIVE_PROMPT = (
    "clean pristine defect-free intact smooth uniform battery electrode coating, "
    "no defect, no crack, no scratch, no hole, no stain, unchanged surface"
)


@dataclass(frozen=True)
class GenParams:
    """Concrete generation parameters for a single attempt."""

    guidance_scale: float
    true_cfg_scale: float
    num_inference_steps: int
    strength: float
    mask_dilation_pixels: int
    seed: int
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT


@dataclass(frozen=True)
class AgentPlan:
    """Mutable-by-copy escalation state driving prompt wording and parameters."""

    strength_level: int = 1
    containment_level: int = 0
    seed_offset: int = 0


@dataclass(frozen=True)
class AttemptMetrics:
    iou: float
    inside_mae: float
    outside_mae: float
    outside_ssim: float
    pseudo_area_fraction: float
    mask_fraction: float

    def to_dict(self) -> dict[str, float]:
        return {
            "iou": round(float(self.iou), 6),
            "inside_mae": round(float(self.inside_mae), 6),
            "outside_mae": round(float(self.outside_mae), 6),
            "outside_ssim": round(float(self.outside_ssim), 6),
            "pseudo_area_fraction": round(float(self.pseudo_area_fraction), 6),
            "mask_fraction": round(float(self.mask_fraction), 6),
        }


@dataclass
class AttemptResult:
    index: int
    prompt: str
    params: GenParams
    plan: AgentPlan
    metrics: AttemptMetrics
    failure: str
    score: float
    used_vlm: bool = False
    realism: float | None = None
    image: np.ndarray | None = field(default=None, repr=False)


@dataclass
class JobResult:
    ceiling: float
    target_iou: float
    accepted_index: int
    accepted_early: bool
    attempts: list[AttemptResult]

    @property
    def accepted(self) -> AttemptResult:
        return self.attempts[self.accepted_index]


class PromptCritic(Protocol):
    """Optional vision-language critic that rewrites a prompt from feedback."""

    def suggest(
        self,
        *,
        prompt: str,
        generated: np.ndarray,
        reference: np.ndarray,
        mask: np.ndarray,
        metrics: AttemptMetrics,
        failure: str,
    ) -> str | None: ...


def _binary(mask: np.ndarray) -> np.ndarray:
    array = np.asarray(mask)
    if array.ndim == 3:
        array = array.max(axis=2)
    return array > 0


def _to_gray(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim == 3:
        gray = 0.299 * array[:, :, 0] + 0.587 * array[:, :, 1] + 0.114 * array[:, :, 2]
        return gray.astype(np.float32)
    return array.astype(np.float32)


def evaluate_attempt(
    *,
    normal_gray: np.ndarray,
    generated_gray: np.ndarray,
    mask: np.ndarray,
    diff_quantile: float = DIFF_QUANTILE,
) -> AttemptMetrics:
    """Score a generated image with the historical diff-based IoU metric."""
    normal_arr = _to_gray(normal_gray)
    generated_arr = _to_gray(generated_gray)
    if normal_arr.shape != generated_arr.shape:
        raise ValueError("normal and generated must share the same shape")
    mask_bool = _binary(mask)

    diff = np.abs(generated_arr - normal_arr)
    pseudo = pseudo_mask_from_difference(
        generated_arr.astype(np.uint8), normal_arr.astype(np.uint8), quantile=diff_quantile
    )
    iou = compute_mask_iou(mask_bool.astype(np.uint8), pseudo)
    inside_mae = float(diff[mask_bool].mean()) if mask_bool.any() else 0.0
    outside = ~mask_bool
    outside_mae = float(diff[outside].mean()) if outside.any() else 0.0
    outside_ssim = compute_outside_ssim(normal_arr, generated_arr, mask_bool.astype(np.uint8))
    return AttemptMetrics(
        iou=float(iou),
        inside_mae=inside_mae,
        outside_mae=outside_mae,
        outside_ssim=float(outside_ssim),
        pseudo_area_fraction=float((pseudo > 0).mean()),
        mask_fraction=float(mask_bool.mean()),
    )


def measure_iou_ceiling(
    *,
    normal_gray: np.ndarray,
    reference_gray: np.ndarray,
    mask: np.ndarray,
    diff_quantile: float = DIFF_QUANTILE,
) -> float:
    """Upper bound on diff-IoU: paste the real reference defect into the mask.

    This simulates a "perfect" inpaint that copies the reference pixels exactly,
    then scores it with the same metric used on generated images. The result is
    the highest IoU this metric can award for the given (normal, reference, mask)
    triple, so a per-job target can be set relative to what is actually reachable.
    """
    normal_arr = _to_gray(normal_gray)
    reference_arr = _to_gray(reference_gray)
    if normal_arr.shape != reference_arr.shape:
        raise ValueError("normal and reference must share the same shape")
    mask_bool = _binary(mask)
    composite = normal_arr.copy()
    composite[mask_bool] = reference_arr[mask_bool]
    metrics = evaluate_attempt(
        normal_gray=normal_arr,
        generated_gray=composite,
        mask=mask_bool.astype(np.uint8),
        diff_quantile=diff_quantile,
    )
    return metrics.iou


def classify_failure(metrics: AttemptMetrics, target_iou: float) -> str:
    """Categorize why an attempt fell short, to choose the escalation direction.

    Returns one of: ``"ok"``, ``"overflow"``, ``"weak"``, ``"mislocated"``.
    """
    if metrics.iou >= target_iou and metrics.outside_ssim >= OUTSIDE_SSIM_FLOOR:
        return "ok"
    overflow = (
        metrics.pseudo_area_fraction > metrics.mask_fraction * OVERFLOW_AREA_RATIO
        or metrics.outside_ssim < OUTSIDE_SSIM_FLOOR
    )
    if overflow:
        return "overflow"
    if metrics.inside_mae < WEAK_INSIDE_MAE:
        return "weak"
    return "mislocated"


def advance_plan(plan: AgentPlan, failure: str) -> AgentPlan:
    """Escalate the plan based on the diagnosed failure mode."""
    max_strength = len(GUIDANCE_LADDER) - 1
    max_containment = BASE_MASK_DILATION
    if failure == "overflow":
        # Overflow often comes *with* a strong, high-IoU defect, so keep the
        # strength that produced it and only tighten the edit region.
        return replace(
            plan,
            containment_level=min(plan.containment_level + 1, max_containment),
            seed_offset=plan.seed_offset + 1,
        )
    if failure == "weak":
        return replace(
            plan,
            strength_level=min(plan.strength_level + 1, max_strength),
            seed_offset=plan.seed_offset + 1,
        )
    # mislocated (or ok, which never reaches here): nudge containment + reseed.
    return replace(
        plan,
        containment_level=min(plan.containment_level + 1, max_containment),
        seed_offset=plan.seed_offset + 1,
    )


def composite_score(metrics: AttemptMetrics) -> float:
    """IoU-dominant score that penalizes attempts which damaged unmasked content."""
    score = metrics.iou
    if metrics.outside_ssim < OUTSIDE_SSIM_FLOOR:
        score -= (OUTSIDE_SSIM_FLOOR - metrics.outside_ssim) * 2.0
    return float(score)


class AdaptivePromptPolicy:
    """Turns an :class:`AgentPlan` into concrete parameters + a prompt string.

    ``realism_prompt`` (Approach B) appends a realism-oriented clause so the generator
    favors natural, seamlessly integrated defect texture. Default ``False`` keeps the
    historical prompt wording byte-identical.
    """

    def __init__(self, *, realism_prompt: bool = False) -> None:
        self.realism_prompt = realism_prompt

    def params_for(self, plan: AgentPlan, *, base_seed: int) -> GenParams:
        strength_idx = min(plan.strength_level, len(GUIDANCE_LADDER) - 1)
        dilation = max(0, BASE_MASK_DILATION - plan.containment_level)
        negative = DEFAULT_NEGATIVE_PROMPT if strength_idx == 0 else CLEAN_NEGATIVE_PROMPT
        return GenParams(
            guidance_scale=GUIDANCE_LADDER[strength_idx],
            true_cfg_scale=TRUE_CFG_LADDER[strength_idx],
            num_inference_steps=STEPS_LADDER[strength_idx],
            strength=1.0,
            mask_dilation_pixels=dilation,
            seed=base_seed + plan.seed_offset * SEED_STRIDE,
            negative_prompt=negative,
        )

    def render_prompt(self, plan: AgentPlan, defect_types: list[str]) -> str:
        active = [name for name in COATINGVISION_DEFECT_TYPES if name in defect_types]
        if not active:
            active = ["unclassified"]
        type_label = "+".join(active)
        morphology = "; ".join(TYPE_MORPHOLOGY[name] for name in active)

        clauses = [
            f"Copy {type_label} defect from reference into the masked battery coating.",
            f"Morphology: {morphology}.",
        ]
        visibility = {
            0: "Match reference contrast and width.",
            1: "Make it clearly visible with strong local contrast.",
            2: "Make it clearly visible: high local contrast and a sharp defect boundary.",
            3: "Maximize visibility: very high contrast, sharp boundary, deep texture disruption.",
        }
        clauses.append(visibility[min(plan.strength_level, max(visibility))])
        if plan.containment_level >= 1:
            clauses.append(
                "Edit strictly inside the mask only; keep surrounding coating texture, "
                "illumination, and geometry unchanged."
            )
        else:
            clauses.append("Mask-only edit. Photorealistic.")

        if self.realism_prompt:
            clauses.append(REALISM_CLAUSE)
            prompt = " ".join(clauses)
            return _trim_prompt(prompt, max_words=MAX_PROMPT_WORDS_REALISM)

        prompt = " ".join(clauses)
        return _trim_prompt(prompt)


def _trim_prompt(prompt: str, *, max_words: int = MAX_PROMPT_WORDS) -> str:
    words = prompt.split()
    if len(words) <= max_words:
        return prompt
    return " ".join(words[:max_words])


class PromptOptimizationAgent:
    """Per-job generate -> evaluate -> re-prompt -> regenerate controller."""

    def __init__(
        self,
        *,
        policy: AdaptivePromptPolicy | None = None,
        critic: PromptCritic | None = None,
    ) -> None:
        self.policy = policy or AdaptivePromptPolicy()
        self.critic = critic

    def run_job(
        self,
        *,
        normal_gray: np.ndarray,
        reference_gray: np.ndarray,
        base_mask: np.ndarray,
        defect_types: list[str],
        base_seed: int,
        generate: Callable[[str, GenParams, AgentPlan], np.ndarray],
        max_attempts: int = 5,
        ceiling_ratio: float = 0.7,
        diff_quantile: float = DIFF_QUANTILE,
        realism_fn: Callable[[np.ndarray], float] | None = None,
        realism_explore: int = 0,
    ) -> JobResult:
        """Run the adaptive loop for one job.

        ``generate(prompt, params, plan)`` must return the generated image as an
        ``(H, W, 3)`` uint8 RGB array (or grayscale). IoU is always measured
        against ``base_mask`` so results stay comparable across attempts and with
        the historical pipeline; ``params.mask_dilation_pixels`` only changes the
        mask actually fed to the generator.

        Realism-aware selection (opt-in, fully backward compatible):

        - ``realism_fn`` -- if given, called on each generated image to produce a
          perceptual distance (lower = more realistic). When set, the loop does **not**
          stop at the first ruler-passing ("ok") attempt; instead it reseeds at the
          *same* strength tier (no extra escalation) up to ``realism_explore`` more times
          to gather alternative "ok" candidates, then accepts the **lowest-realism** one.
          If no attempt passes the rulers, it falls back to the historical
          ``composite_score`` argmax. When ``realism_fn is None`` the behavior is identical
          to the original IoU-only loop (early-stop at first "ok").
        """
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        ceiling = measure_iou_ceiling(
            normal_gray=normal_gray,
            reference_gray=reference_gray,
            mask=base_mask,
            diff_quantile=diff_quantile,
        )
        target_iou = ceiling_ratio * ceiling

        attempts: list[AttemptResult] = []
        plan = AgentPlan()
        accepted_early = False
        last_failure = "init"
        ok_collected = 0
        for index in range(max_attempts):
            params = self.policy.params_for(plan, base_seed=base_seed)
            prompt = self.policy.render_prompt(plan, defect_types)
            used_vlm = False
            if self.critic is not None and attempts:
                prev = attempts[-1]
                suggestion = self.critic.suggest(
                    prompt=prompt,
                    generated=prev.image if prev.image is not None else np.zeros_like(normal_gray),
                    reference=reference_gray,
                    mask=base_mask,
                    metrics=prev.metrics,
                    failure=last_failure,
                )
                if suggestion:
                    prompt = _trim_prompt(suggestion)
                    used_vlm = True

            generated = np.asarray(generate(prompt, params, plan))
            metrics = evaluate_attempt(
                normal_gray=normal_gray,
                generated_gray=generated,
                mask=base_mask,
                diff_quantile=diff_quantile,
            )
            failure = classify_failure(metrics, target_iou)
            realism_value = float(realism_fn(generated)) if realism_fn is not None else None
            attempts.append(
                AttemptResult(
                    index=index,
                    prompt=prompt,
                    params=params,
                    plan=plan,
                    metrics=metrics,
                    failure=failure,
                    score=composite_score(metrics),
                    used_vlm=used_vlm,
                    realism=realism_value,
                    image=generated,
                )
            )
            if failure == "ok":
                accepted_early = True
                if realism_fn is None:
                    break
                # Realism-aware: keep gathering alternative "ok" candidates by reseeding
                # at the SAME strength tier (no extra escalation), bounded by the budget.
                ok_collected += 1
                if ok_collected > realism_explore:
                    break
                plan = replace(plan, seed_offset=plan.seed_offset + 1)
                continue
            last_failure = failure
            plan = advance_plan(plan, failure)

        if realism_fn is not None:
            ok_indices = [i for i, a in enumerate(attempts) if a.failure == "ok"]
            if ok_indices:
                accepted_index = min(
                    ok_indices,
                    key=lambda i: (
                        attempts[i].realism if attempts[i].realism is not None else float("inf")
                    ),
                )
            else:
                accepted_early = False
                accepted_index = max(range(len(attempts)), key=lambda i: attempts[i].score)
        elif accepted_early:
            accepted_index = len(attempts) - 1
        else:
            accepted_index = max(range(len(attempts)), key=lambda i: attempts[i].score)
        return JobResult(
            ceiling=ceiling,
            target_iou=target_iou,
            accepted_index=accepted_index,
            accepted_early=accepted_early,
            attempts=attempts,
        )
