"""Orchestration for the defect-placement augmentation agent.

This module is intentionally free of any diffusion / torch dependency: generation is
injected as a ``generate_factory`` callback, so the whole closed loop is unit-testable
on CPU with a stubbed generator. The concrete FLUX Kontext factory lives in
``scripts/run_augmentation_agent.py``.

Per clean image we repeat until ``variants`` accepted slots are filled: sample a real
defect template, relocate it to a new in-bounds position/shape, run the existing
``PromptOptimizationAgent`` (ceiling-calibrated three-ruler loop) to repaint it, gate the
result on realism/detectability and spatial diversity, then write the labeled variant.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

from battery_defect_lab.augmentation.dataset_writer import AugmentationWriter
from battery_defect_lab.augmentation.perceptual import PerceptualScorer, realism_distance
from battery_defect_lab.augmentation.placement import (
    MaskPlacementSampler,
    PlacedDefect,
    PlacementError,
    placement_diversity_ok,
)
from battery_defect_lab.augmentation.realism_gate import RealismGate
from battery_defect_lab.augmentation.seam_blend import feather_composite
from battery_defect_lab.augmentation.template_library import TemplateLibrary, load_template_assets
from battery_defect_lab.inpaint_adapter import dilate_mask, list_image_paths
from battery_defect_lab.prompt_agent import AgentPlan, GenParams, PromptOptimizationAgent

# generate_factory(normal_pil, placed_reference_pil, placed_mask) -> generate(prompt, params, plan) -> np.ndarray
GenerateFn = Callable[[str, GenParams, AgentPlan], np.ndarray]
GenerateFactory = Callable[[Image.Image, Image.Image, np.ndarray], GenerateFn]

SLOT_SEED_STRIDE = 101


@dataclass
class AugmentationConfig:
    variants_per_image: int = 5
    max_attempts: int = 5
    ceiling_ratio: float = 0.7
    base_mask_dilation: int = 3
    label_diff_quantile: float = 0.92
    label_dilation: int = 3
    min_center_distance: float = 24.0
    max_placement_iou: float = 0.30
    max_slot_tries: int = 40
    base_seed: int = 5252
    realism_explore: int = 0
    max_lpips: float | None = None
    lpips_pad_frac: float = 0.25
    lpips_ref_feather: int = 0


@dataclass
class SlotOutcome:
    accepted: int
    tries: int
    rejected_realism: int = 0
    rejected_diversity: int = 0
    placement_errors: int = 0


def select_clean_images(
    normal_root: Path,
    *,
    limit: int = 0,
    indices: list[int] | None = None,
) -> list[Path]:
    paths = list_image_paths(normal_root)
    if not paths:
        raise SystemExit(f"No clean images found under {normal_root}")
    if indices is not None:
        selected = []
        for index in indices:
            if index < 0 or index >= len(paths):
                raise SystemExit(f"Clean index {index} out of range (have {len(paths)})")
            selected.append(paths[index])
        return selected
    if limit and limit > 0:
        return paths[:limit]
    return paths


def _dilate_arr(mask: np.ndarray, pixels: int) -> np.ndarray:
    if pixels <= 0:
        return mask
    dilated = dilate_mask(Image.fromarray(mask, mode="L"), pixels=pixels)
    return np.asarray(dilated, dtype=np.uint8)


def process_clean_image(
    *,
    normal_path: Path,
    variant_offset: int,
    library: TemplateLibrary,
    sampler: MaskPlacementSampler,
    agent: PromptOptimizationAgent,
    gate: RealismGate,
    writer: AugmentationWriter,
    generate_factory: GenerateFactory,
    config: AugmentationConfig,
    rng: np.random.Generator,
    scorer: PerceptualScorer | None = None,
) -> SlotOutcome:
    normal_pil = Image.open(normal_path).convert("RGB")
    normal_rgb = np.asarray(normal_pil, dtype=np.uint8)
    normal_gray = np.asarray(normal_pil.convert("L"), dtype=np.uint8)

    accepted_placements: list[PlacedDefect] = []
    outcome = SlotOutcome(accepted=0, tries=0)

    while outcome.accepted < config.variants_per_image and outcome.tries < config.max_slot_tries:
        outcome.tries += 1
        template = library.sample(rng)
        assets = load_template_assets(template, normal_pil.size)
        try:
            placed = sampler.sample(
                clean_rgb=normal_rgb,
                defect_crop=assets.defect_crop,
                mask_crop=assets.mask_crop,
                types=assets.types,
                rng=rng,
            )
        except PlacementError:
            outcome.placement_errors += 1
            continue

        if not placement_diversity_ok(
            placed,
            accepted_placements,
            min_center_distance=config.min_center_distance,
            max_mask_iou=config.max_placement_iou,
        ):
            outcome.rejected_diversity += 1
            continue

        placed_reference_pil = Image.fromarray(placed.placed_reference, mode="RGB")
        placed_reference_gray = np.asarray(placed_reference_pil.convert("L"), dtype=np.uint8)
        base_mask = _dilate_arr(placed.placed_mask, config.base_mask_dilation)

        slot_seed = config.base_seed + (variant_offset + outcome.tries) * SLOT_SEED_STRIDE
        generate_fn = generate_factory(normal_pil, placed_reference_pil, placed.placed_mask)

        realism_fn = None
        if scorer is not None:
            # When the output is seam-blended, feather the *reference* the same way so the
            # LPIPS objective rewards a naturally integrated defect instead of a hard paste.
            if config.lpips_ref_feather > 0:
                placed_reference_arr = feather_composite(
                    placed.placed_reference, normal_rgb, placed.placed_mask,
                    feather_px=config.lpips_ref_feather,
                )
            else:
                placed_reference_arr = placed.placed_reference
            placed_bbox = placed.bbox

            def realism_fn(generated_img: np.ndarray) -> float:
                return realism_distance(
                    generated=generated_img,
                    placed_reference=placed_reference_arr,
                    bbox_xywh=placed_bbox,
                    scorer=scorer,
                    pad_frac=config.lpips_pad_frac,
                )

        result = agent.run_job(
            normal_gray=normal_gray,
            reference_gray=placed_reference_gray,
            base_mask=base_mask,
            defect_types=list(assets.types),
            base_seed=slot_seed,
            generate=generate_fn,
            max_attempts=config.max_attempts,
            ceiling_ratio=config.ceiling_ratio,
            realism_fn=realism_fn,
            realism_explore=config.realism_explore,
        )
        generated = np.asarray(result.accepted.image, dtype=np.uint8)

        accepted_lpips = result.accepted.realism
        realism = gate.evaluate(
            normal=normal_rgb, generated=generated, mask=base_mask, lpips=accepted_lpips
        )
        if not realism.passed:
            outcome.rejected_realism += 1
            continue

        writer.write_variant(
            clean_stem=normal_path.stem,
            variant_index=outcome.accepted,
            normal=normal_rgb,
            generated=generated,
            placed=placed,
            agent_result=result,
            realism=realism,
            clean_path=str(normal_path),
            base_seed=slot_seed,
            source_template=assets,
        )
        accepted_placements.append(placed)
        outcome.accepted += 1

    return outcome


def run_augmentation(
    *,
    clean_paths: list[Path],
    library: TemplateLibrary,
    sampler: MaskPlacementSampler,
    agent: PromptOptimizationAgent,
    gate: RealismGate,
    writer: AugmentationWriter,
    generate_factory: GenerateFactory,
    config: AugmentationConfig,
    rng: np.random.Generator,
    scorer: PerceptualScorer | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    for image_index, normal_path in enumerate(clean_paths):
        outcome = process_clean_image(
            normal_path=normal_path,
            variant_offset=image_index * config.variants_per_image,
            library=library,
            sampler=sampler,
            agent=agent,
            gate=gate,
            writer=writer,
            generate_factory=generate_factory,
            config=config,
            rng=rng,
            scorer=scorer,
        )
        if progress is not None:
            progress(
                f"[{image_index + 1}/{len(clean_paths)}] {normal_path.name} "
                f"accepted={outcome.accepted}/{config.variants_per_image} tries={outcome.tries} "
                f"reject_realism={outcome.rejected_realism} reject_diversity={outcome.rejected_diversity}"
            )
    return writer.records and writer._summary() or {"num_variants": 0, "num_source_images": 0}
