#!/usr/bin/env python
"""Defect-placement data-augmentation agent over FLUX Kontext reference inpainting.

Turns each clean (good) coating image into ``--variants-per-image`` labeled defective
variants by relocating real defect templates to new, randomly sampled positions/shapes
and driving the existing ceiling-calibrated prompt-optimization agent to repaint them so
they blend natively. Each accepted variant is gated on realism/detectability and spatial
diversity, then written as an MVTec-compatible (image + mask + YOLO bbox + type) sample.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from battery_defect_lab.augmentation.agent_runner import (
    AugmentationConfig,
    run_augmentation,
    select_clean_images,
)
from battery_defect_lab.augmentation.dataset_writer import AugmentationWriter
from battery_defect_lab.augmentation.perceptual import LpipsScorer
from battery_defect_lab.augmentation.placement import MaskPlacementSampler
from battery_defect_lab.augmentation.realism_gate import RealismGate
from battery_defect_lab.augmentation.seam_blend import feather_composite
from battery_defect_lab.augmentation.template_library import TemplateLibrary
from battery_defect_lab.inpaint_adapter import dilate_mask
from battery_defect_lab.inpaint_evaluation import fit_detector_from_normals
from battery_defect_lab.kontext_prompts import DEFAULT_LABELS_CSV
from battery_defect_lab.prompt_agent import AdaptivePromptPolicy, PromptOptimizationAgent

from run_flux_kontext_reference_inpaint import (
    KONTEXT_MODEL_ID,
    build_kontext_inpaint_kwargs,
    load_kontext_pipeline,
    normalize_generated_size,
    run_kontext_inpaint,
)


def _parse_indices(value: str | None) -> list[int] | None:
    if not value:
        return None
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=KONTEXT_MODEL_ID)
    parser.add_argument("--normal-root", type=Path, default=Path("data/processed/coatingvision_mvtec/train/good"))
    parser.add_argument("--real-defect-root", type=Path, default=Path("data/processed/coatingvision_mvtec/test/coating_defect"))
    parser.add_argument("--real-mask-root", type=Path, default=Path("data/processed/coatingvision_mvtec/ground_truth/coating_defect"))
    parser.add_argument("--output-root", type=Path, default=Path("data/generated/flux_kontext_augmented"))
    parser.add_argument("--labels-csv", type=Path, default=DEFAULT_LABELS_CSV)
    parser.add_argument("--variants-per-image", type=int, default=5)
    parser.add_argument("--limit", type=int, default=0, help="Number of clean images (0 = all).")
    parser.add_argument("--clean-indices", help="Comma-separated clean-image indices to process (for sharding).")
    parser.add_argument("--seed", type=int, default=5252)
    parser.add_argument("--min-mask-fraction", type=float, default=0.002)
    parser.add_argument("--max-mask-fraction", type=float, default=0.08)
    parser.add_argument("--max-bbox-fraction", type=float, default=0.5)
    parser.add_argument("--max-attempts", type=int, default=5)
    parser.add_argument("--ceiling-ratio", type=float, default=0.7)
    parser.add_argument("--base-mask-dilation", type=int, default=3)
    parser.add_argument("--label-diff-quantile", type=float, default=0.92)
    parser.add_argument("--label-dilation", type=int, default=3)
    parser.add_argument("--min-center-distance", type=float, default=24.0)
    parser.add_argument("--max-placement-iou", type=float, default=0.30)
    parser.add_argument("--max-slot-tries", type=int, default=40)
    parser.add_argument("--train-limit", type=int, default=36, help="Normals used to fit the realism detector.")
    parser.add_argument("--min-inside-peak-score", type=float, default=0.45)
    parser.add_argument("--min-contrast-ratio", type=float, default=1.5)
    parser.add_argument("--max-seam-mae", type=float, default=14.0)
    parser.add_argument("--realism-explore", type=int, default=0,
                        help="Extra reseeded 'ok' candidates per slot to rerank by LPIPS (0 = off).")
    parser.add_argument("--max-lpips", type=float, default=None,
                        help="Reject variants whose accepted-attempt LPIPS exceeds this (None = off).")
    parser.add_argument("--lpips-pad-frac", type=float, default=0.25)
    parser.add_argument("--lpips-net", default="alex", choices=["alex", "vgg", "squeeze"])
    parser.add_argument("--no-lpips", action="store_true",
                        help="Disable perceptual scoring entirely (legacy IoU-only behavior).")
    parser.add_argument("--realism-prompt", action="store_true",
                        help="Approach B: append a realism-oriented clause to the prompt.")
    parser.add_argument("--seam-blend", action="store_true",
                        help="Approach B: feathered seam blend of the generated mask region into the clean image.")
    parser.add_argument("--seam-feather", type=int, default=5)
    parser.add_argument("--lpips-ref-feather", type=int, default=0,
                        help="Feather the real reference by this many px for the LPIPS target (align metric with seam-blend).")
    parser.add_argument("--no-rotation", action="store_true")
    parser.add_argument("--no-flip", action="store_true")
    parser.add_argument("--negative-prompt", default=None, help="Manual override of the adaptive negative prompt.")
    parser.add_argument("--manifest-name", default="manifest.json")
    args = parser.parse_args()

    args.output_root.mkdir(parents=True, exist_ok=True)

    library = TemplateLibrary.from_roots(
        mask_root=args.real_mask_root,
        defect_root=args.real_defect_root,
        labels_csv=args.labels_csv,
        min_fraction=args.min_mask_fraction,
        max_fraction=args.max_mask_fraction,
        max_bbox_fraction=args.max_bbox_fraction,
    )
    clean_paths = select_clean_images(args.normal_root, limit=args.limit, indices=_parse_indices(args.clean_indices))
    print(f"Templates={len(library)} clean_images={len(clean_paths)}", flush=True)

    detector = fit_detector_from_normals(args.normal_root, limit=args.train_limit)
    sampler = MaskPlacementSampler(
        enable_rotation=not args.no_rotation,
        enable_flip=not args.no_flip,
    )
    agent = PromptOptimizationAgent(policy=AdaptivePromptPolicy(realism_prompt=args.realism_prompt))
    scorer = None if args.no_lpips else LpipsScorer(net=args.lpips_net)
    gate = RealismGate(
        detector,
        min_inside_peak_score=args.min_inside_peak_score,
        min_contrast_ratio=args.min_contrast_ratio,
        max_seam_mae=args.max_seam_mae,
        max_lpips=args.max_lpips,
    )
    writer = AugmentationWriter(
        output_root=args.output_root,
        diff_quantile=args.label_diff_quantile,
        placed_dilation=args.label_dilation,
    )
    config = AugmentationConfig(
        variants_per_image=args.variants_per_image,
        max_attempts=args.max_attempts,
        ceiling_ratio=args.ceiling_ratio,
        base_mask_dilation=args.base_mask_dilation,
        label_diff_quantile=args.label_diff_quantile,
        label_dilation=args.label_dilation,
        min_center_distance=args.min_center_distance,
        max_placement_iou=args.max_placement_iou,
        max_slot_tries=args.max_slot_tries,
        base_seed=args.seed,
        realism_explore=args.realism_explore,
        max_lpips=args.max_lpips,
        lpips_pad_frac=args.lpips_pad_frac,
        lpips_ref_feather=args.lpips_ref_feather,
    )

    pipe = load_kontext_pipeline(args.model)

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
                negative_prompt=args.negative_prompt or params.negative_prompt,
            )
            generated = normalize_generated_size(run_kontext_inpaint(pipe, kwargs), target_size=normal_pil.size)
            generated_arr = np.asarray(generated.convert("RGB"))
            if args.seam_blend:
                generated_arr = feather_composite(
                    generated_arr, normal_rgb_arr, placed_mask, feather_px=args.seam_feather
                )
            return generated_arr

        return generate

    rng = np.random.default_rng(args.seed)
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

    run_config = {
        "paradigm": "defect-placement data augmentation over FLUX Kontext reference inpainting",
        "model": args.model,
        "normal_root": str(args.normal_root),
        "real_defect_root": str(args.real_defect_root),
        "real_mask_root": str(args.real_mask_root),
        "output_root": str(args.output_root),
        "variants_per_image": args.variants_per_image,
        "num_clean_images": len(clean_paths),
        "num_templates": len(library),
        "seed": args.seed,
        "min_mask_fraction": args.min_mask_fraction,
        "max_mask_fraction": args.max_mask_fraction,
        "max_bbox_fraction": args.max_bbox_fraction,
        "max_attempts": args.max_attempts,
        "ceiling_ratio": args.ceiling_ratio,
        "base_mask_dilation": args.base_mask_dilation,
        "label_diff_quantile": args.label_diff_quantile,
        "label_dilation": args.label_dilation,
        "min_center_distance": args.min_center_distance,
        "max_placement_iou": args.max_placement_iou,
        "realism": {
            "min_inside_peak_score": args.min_inside_peak_score,
            "min_contrast_ratio": args.min_contrast_ratio,
            "max_seam_mae": args.max_seam_mae,
            "max_lpips": args.max_lpips,
            "realism_explore": args.realism_explore,
            "lpips_net": None if args.no_lpips else args.lpips_net,
            "lpips_pad_frac": args.lpips_pad_frac,
        },
        "generation_levers_B": {
            "realism_prompt": args.realism_prompt,
            "seam_blend": args.seam_blend,
            "seam_feather": args.seam_feather,
            "lpips_ref_feather": args.lpips_ref_feather,
        },
        "rotation": not args.no_rotation,
        "flip": not args.no_flip,
    }
    summary = writer.finalize(config=run_config)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Wrote {summary.get('num_variants', 0)} augmented variants under {args.output_root}", flush=True)


if __name__ == "__main__":
    main()
