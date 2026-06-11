#!/usr/bin/env python
"""Generate extra Delamination (image_460) variants for the hero montage."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from battery_defect_lab.augmentation.agent_runner import AugmentationConfig, run_augmentation
from battery_defect_lab.augmentation.dataset_writer import AugmentationWriter
from battery_defect_lab.augmentation.perceptual import LpipsScorer
from battery_defect_lab.augmentation.placement import MaskPlacementSampler
from battery_defect_lab.augmentation.realism_gate import RealismGate
from battery_defect_lab.augmentation.seam_blend import feather_composite
from battery_defect_lab.augmentation.template_library import TemplateLibrary
from battery_defect_lab.inpaint_adapter import dilate_mask
from battery_defect_lab.inpaint_evaluation import fit_detector_from_normals
from battery_defect_lab.prompt_agent import AdaptivePromptPolicy, PromptOptimizationAgent
from battery_defect_lab.runtime import PROJECT_ROOT

from run_flux_kontext_reference_inpaint import (
    KONTEXT_MODEL_ID,
    build_kontext_inpaint_kwargs,
    load_kontext_pipeline,
    normalize_generated_size,
    run_kontext_inpaint,
)

TEMPLATE_STEM = "image_460"
CLEAN_STEMS = ("image_1095", "image_1205")
OUTPUT_ROOT = PROJECT_ROOT / "data/generated/delamination_hero_extra"


def _delamination_library() -> TemplateLibrary:
    library = TemplateLibrary.from_roots(
        mask_root=PROJECT_ROOT / "data/processed/coatingvision_mvtec/ground_truth/coating_defect",
        defect_root=PROJECT_ROOT / "data/processed/coatingvision_mvtec/test/coating_defect",
    )
    templates = [template for template in library.templates if template.defect_path.stem == TEMPLATE_STEM]
    if not templates:
        raise SystemExit(f"No template found for {TEMPLATE_STEM}")
    return TemplateLibrary(templates)


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    normal_root = PROJECT_ROOT / "data/processed/coatingvision_mvtec/train/good"
    clean_paths = [normal_root / f"{stem}.jpg" for stem in CLEAN_STEMS]
    for path in clean_paths:
        if not path.is_file():
            raise SystemExit(f"Missing clean image: {path}")

    library = _delamination_library()
    detector = fit_detector_from_normals(normal_root, limit=36)
    sampler = MaskPlacementSampler()
    agent = PromptOptimizationAgent(policy=AdaptivePromptPolicy(realism_prompt=False))
    scorer = LpipsScorer(net="alex")
    gate = RealismGate(detector, max_lpips=0.2)
    writer = AugmentationWriter(output_root=OUTPUT_ROOT)
    config = AugmentationConfig(
        variants_per_image=1,
        max_attempts=5,
        ceiling_ratio=0.7,
        base_mask_dilation=3,
        base_seed=8600,
        max_lpips=0.2,
        lpips_pad_frac=0.25,
    )

    pipe = load_kontext_pipeline(KONTEXT_MODEL_ID)

    def generate_factory(normal_pil, placed_reference_pil, placed_mask):
        normal_rgb_arr = np.asarray(normal_pil.convert("RGB"), dtype=np.uint8)

        def generate(prompt, params, plan):
            gen_mask = dilate_mask(Image.fromarray(placed_mask, mode="L"), pixels=params.mask_dilation_pixels)
            kwargs = build_kontext_inpaint_kwargs(
                normal=normal_pil,
                reference=placed_reference_pil,
                mask=gen_mask,
                prompt=prompt,
                seed=params.seed,
                num_inference_steps=params.num_inference_steps,
                guidance_scale=params.guidance_scale,
                true_cfg_scale=params.true_cfg_scale,
                strength=params.strength,
                negative_prompt=params.negative_prompt,
            )
            generated = normalize_generated_size(run_kontext_inpaint(pipe, kwargs), target_size=normal_pil.size)
            return np.asarray(generated.convert("RGB"))

        return generate

    rng = np.random.default_rng(config.base_seed)
    run_augmentation(
        clean_paths=clean_paths,
        library=library,
        sampler=sampler,
        agent=agent,
        gate=gate,
        writer=writer,
        generate_factory=generate_factory,
        config=config,
        rng=rng,
        scorer=scorer,
        progress=lambda message: print(message, flush=True),
    )

    summary = writer.finalize(config={"template": TEMPLATE_STEM, "clean_stems": CLEAN_STEMS})
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
