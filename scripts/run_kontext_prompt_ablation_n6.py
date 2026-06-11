#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from PIL import Image

from battery_defect_lab.inpaint_adapter import (
    DEFAULT_NEGATIVE_PROMPT,
    dilate_mask,
    resize_mask_to_image,
)
from battery_defect_lab.kontext_prompts import TYPE_MORPHOLOGY, lookup_reference_defect_types
from run_flux_kontext_reference_inpaint import (
    KONTEXT_MODEL_ID,
    _assert_prompt_length,
    _make_asset_dirs,
    _render_gallery,
    _sample_metrics,
    _save_sample_assets,
    _write_summary,
    build_kontext_inpaint_kwargs,
    load_kontext_pipeline,
    normalize_generated_size,
    run_kontext_inpaint,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay the n=6 Kontext pairs with prompt ablations.")
    parser.add_argument(
        "--replay-manifest",
        type=Path,
        default=Path("data/generated/flux_kontext_reference_inpaint_seed5252_n6/manifest.json"),
    )
    parser.add_argument(
        "--output-base",
        type=Path,
        default=Path("data/generated/flux_kontext_prompt_ablation_replay_n6"),
    )
    parser.add_argument("--model", default=KONTEXT_MODEL_ID)
    parser.add_argument("--num-inference-steps", type=int, default=28)
    parser.add_argument("--guidance-scale", type=float, default=3.5)
    parser.add_argument("--true-cfg-scale", type=float, default=1.0)
    parser.add_argument("--strength", type=float, default=1.0)
    parser.add_argument("--mask-dilation-pixels", type=int, default=3)
    parser.add_argument("--negative-prompt", default=DEFAULT_NEGATIVE_PROMPT)
    args = parser.parse_args()

    manifest_records = json.loads(args.replay_manifest.read_text(encoding="utf-8"))
    variants = ("strong_edit", "typed_preserve", "typed_density")
    pipe = load_kontext_pipeline(args.model)

    comparison: dict[str, Any] = {
        "replay_manifest": str(args.replay_manifest),
        "variants": {},
    }
    for variant in variants:
        output_root = args.output_base / variant
        records = run_variant(pipe=pipe, args=args, variant=variant, output_root=output_root, manifest_records=manifest_records)
        summary = _write_summary(output_root, records)
        comparison["variants"][variant] = summary

    args.output_base.mkdir(parents=True, exist_ok=True)
    comparison_path = args.output_base / "comparison_summary.json"
    comparison_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print(f"Wrote comparison summary to {comparison_path}", flush=True)


def run_variant(
    *,
    pipe,
    args: argparse.Namespace,
    variant: str,
    output_root: Path,
    manifest_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    output_root.mkdir(parents=True, exist_ok=True)
    asset_dirs = _make_asset_dirs(output_root)
    records: list[dict[str, Any]] = []
    gallery_rows: list[dict[str, Any]] = []

    for index, source_record in enumerate(manifest_records):
        normal_path = Path(source_record["source_image"])
        reference_defect_path = Path(source_record["reference_defect_image"])
        reference_mask_path = Path(source_record["reference_mask"])
        sample_seed = int(source_record.get("seed", 5252 + index))

        normal = Image.open(normal_path).convert("RGB")
        reference_defect = Image.open(reference_defect_path).convert("RGB").resize(normal.size, Image.BICUBIC)
        reference_mask = resize_mask_to_image(Image.open(reference_mask_path).convert("L"), normal.size)
        target_mask = dilate_mask(reference_mask, pixels=args.mask_dilation_pixels)

        defect_types = lookup_reference_defect_types(reference_defect_path)
        prompt = build_ablation_prompt(variant, defect_types)
        _assert_prompt_length(prompt, sample_index=index)

        kwargs = build_kontext_inpaint_kwargs(
            normal=normal,
            reference=reference_defect,
            mask=target_mask,
            prompt=prompt,
            seed=sample_seed,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            true_cfg_scale=args.true_cfg_scale,
            strength=args.strength,
            negative_prompt=args.negative_prompt,
        )
        generated = normalize_generated_size(run_kontext_inpaint(pipe, kwargs), target_size=normal.size)
        paths = _save_sample_assets(
            index=index,
            dirs=asset_dirs,
            normal=normal,
            reference_defect=reference_defect,
            reference_mask=reference_mask,
            target_mask=target_mask,
            generated=generated,
        )
        metrics = _sample_metrics(normal=normal, generated=generated, mask=target_mask, reference=reference_defect)
        record = {
            "source_image": str(normal_path),
            "reference_defect_image": str(reference_defect_path),
            "reference_mask": str(reference_mask_path),
            "mask": str(paths["target_mask"]),
            "synthetic_image": str(paths["generated"]),
            "defect_type": "kontext_reference_inpaint",
            "backend": "flux-kontext-inpaint",
            "model": args.model,
            "prompt_profile": variant,
            "reference_defect_types": defect_types,
            "prompt": prompt,
            "seed": sample_seed,
            "metrics": metrics,
        }
        records.append(record)
        gallery_rows.append({**record, **metrics, "paths": paths})
        print(
            f"[{variant} {index + 1}/{len(manifest_records)}] sample_{index:03d} "
            f"inside_mae={metrics['inside_mae']:.4f} iou={metrics['mask_iou_with_diff']:.4f}",
            flush=True,
        )

    manifest_path = output_root / "manifest.json"
    manifest_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    summary = _write_summary(output_root, records)
    (output_root / "kontext_reference_gallery.html").write_text(_render_gallery(gallery_rows, summary), encoding="utf-8")
    return records


def build_ablation_prompt(variant: str, defect_types: list[str]) -> str:
    if variant == "strong_edit":
        return (
            "Copy reference defect morphology into the masked battery coating. "
            "Make it clearly visible: match crack lines, scratches, coating breaks, contrast, and width. "
            "Edit only inside mask. Photorealistic industrial texture. No text/cartoon artifacts."
        )

    active_types = defect_types or ["unclassified"]
    type_label = "+".join(active_types)
    morphology = "; ".join(TYPE_MORPHOLOGY.get(name, TYPE_MORPHOLOGY["unclassified"]) for name in active_types)

    if variant == "typed_preserve":
        return (
            f"Copy {type_label} defect morphology from reference into mask: {morphology}. "
            "Preserve unmasked coating texture, stripe direction, illumination, geometry, and camera noise. "
            "Match reference contrast; no text/artifacts."
        )
    if variant == "typed_density":
        return (
            f"Copy {type_label} defect from reference into mask: {morphology}. "
            "Match reference coverage, density, contrast, and width. "
            "Preserve unmasked coating texture, stripe direction, illumination, geometry, camera noise. No artifacts."
        )
    raise ValueError(f"Unknown variant: {variant}")


if __name__ == "__main__":
    main()
