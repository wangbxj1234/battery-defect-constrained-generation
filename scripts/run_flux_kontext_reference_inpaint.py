#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from battery_defect_lab.infinity_adapter import pseudo_mask_from_difference
from battery_defect_lab.kontext_prompts import (
    DEFAULT_LABELS_CSV,
    build_reference_calibrated_kontext_prompt,
    build_typed_kontext_prompt,
    estimate_reference_prompt_features,
    lookup_reference_defect_types,
)
from battery_defect_lab.inpaint_adapter import (
    DEFAULT_NEGATIVE_PROMPT,
    defect_image_path_for_mask,
    dilate_mask,
    ensure_hf_authenticated,
    list_image_paths,
    list_mask_paths,
    resize_mask_to_image,
)

KONTEXT_MODEL_ID = "black-forest-labs/FLUX.1-Kontext-dev"

REFERENCE_KONTEXT_PROMPT = (
    "Use the reference defect image as visual guidance. Add the same realistic battery electrode coating defect "
    "appearance to the masked region of the normal target image. Preserve all unmasked coating texture, illumination, "
    "stripe direction, camera noise, and geometry. No text or cartoon artifacts."
)

STRONG_EDIT_KONTEXT_PROMPT = (
    "Copy the reference defect morphology into the masked region of the normal battery electrode coating image. "
    "Make the defect clearly visible: match the reference crack lines, scratches, coating breaks, contrast, and width. "
    "Edit only inside the mask. Photorealistic industrial coating texture. No text or cartoon artifacts."
)

PROMPT_PROFILES = {
    "default": REFERENCE_KONTEXT_PROMPT,
    "strong_edit": STRONG_EDIT_KONTEXT_PROMPT,
    "typed": "per-reference CoatingVision defect-type prompt",
    "reference_calibrated": "reference-statistics calibrated prompt",
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate defects with FLUX Kontext inpaint using a true reference image condition."
    )
    parser.add_argument("--model", default=KONTEXT_MODEL_ID)
    parser.add_argument("--normal-root", type=Path, default=Path("data/processed/coatingvision_mvtec/train/good"))
    parser.add_argument("--real-defect-root", type=Path, default=Path("data/processed/coatingvision_mvtec/test/coating_defect"))
    parser.add_argument("--real-mask-root", type=Path, default=Path("data/processed/coatingvision_mvtec/ground_truth/coating_defect"))
    parser.add_argument("--output-root", type=Path, default=Path("data/generated/flux_kontext_reference_inpaint"))
    parser.add_argument("--limit", type=int, default=6)
    parser.add_argument("--seed", type=int, default=5252)
    parser.add_argument("--num-inference-steps", type=int, default=28)
    parser.add_argument("--guidance-scale", type=float, default=3.5)
    parser.add_argument("--true-cfg-scale", type=float, default=1.0)
    parser.add_argument("--strength", type=float, default=1.0)
    parser.add_argument("--mask-dilation-pixels", type=int, default=3)
    parser.add_argument("--min-mask-fraction", type=float, default=0.002)
    parser.add_argument("--max-mask-fraction", type=float, default=0.08)
    parser.add_argument(
        "--prompt-profile",
        choices=sorted(PROMPT_PROFILES),
        default="default",
        help="Named prompt preset. Use typed to build a prompt from CoatingVision defect labels per reference mask.",
    )
    parser.add_argument("--prompt", help="Override prompt text. Takes precedence over --prompt-profile.")
    parser.add_argument(
        "--labels-csv",
        type=Path,
        default=DEFAULT_LABELS_CSV,
        help="CoatingVision classification labels.csv used by --prompt-profile typed.",
    )
    parser.add_argument("--negative-prompt", default=DEFAULT_NEGATIVE_PROMPT)
    parser.add_argument(
        "--replay-manifest",
        type=Path,
        help="Replay exact normal/reference pairs from an existing manifest instead of random sampling.",
    )
    parser.add_argument(
        "--sample-indices",
        help="Comma-separated manifest indices to replay, e.g. 2,4. Only used with --replay-manifest.",
    )
    parser.add_argument(
        "--disable-ip-adapter-image",
        action="store_true",
        help="Only pass image_reference. Useful when the selected checkpoint has no IP-Adapter projection loaded.",
    )
    args = parser.parse_args()

    args.output_root.mkdir(parents=True, exist_ok=True)
    asset_dirs = _make_asset_dirs(args.output_root)

    jobs = _build_jobs(args)
    pipe = load_kontext_pipeline(args.model)
    records: list[dict[str, Any]] = []
    gallery_rows: list[dict[str, Any]] = []

    for job_index, job in enumerate(jobs):
        normal_path = job["normal_path"]
        reference_mask_path = job["reference_mask_path"]
        reference_defect_path = job["reference_defect_path"]
        sample_index = int(job["sample_index"])
        sample_seed = int(job["seed"])

        normal = Image.open(normal_path).convert("RGB")
        reference_defect = Image.open(reference_defect_path).convert("RGB").resize(normal.size, Image.BICUBIC)
        reference_mask = resize_mask_to_image(Image.open(reference_mask_path).convert("L"), normal.size)
        target_mask = dilate_mask(reference_mask, pixels=args.mask_dilation_pixels)
        prompt, reference_defect_types, prompt_features = resolve_prompt_for_loaded_sample(
            prompt_profile=args.prompt_profile,
            prompt_override=args.prompt,
            reference_defect_path=reference_defect_path,
            labels_csv=args.labels_csv,
            normal=normal,
            reference_defect=reference_defect,
            target_mask=target_mask,
        )
        _assert_prompt_length(prompt, sample_index=sample_index)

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
        if args.disable_ip_adapter_image:
            kwargs.pop("ip_adapter_image", None)
        generated = normalize_generated_size(run_kontext_inpaint(pipe, kwargs), target_size=normal.size)

        paths = _save_sample_assets(
            index=sample_index,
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
            "prompt_profile": args.prompt_profile,
            "reference_defect_types": reference_defect_types,
            "prompt_features": prompt_features,
            "prompt": prompt,
            "seed": sample_seed,
            "metrics": metrics,
        }
        records.append(record)
        gallery_rows.append({**record, **metrics, "paths": paths})
        type_label = "+".join(reference_defect_types) if reference_defect_types else "-"
        print(
            f"[{job_index + 1}/{len(jobs)}] sample_{sample_index:03d} types={type_label} wrote {paths['generated']} "
            f"outside_mae={metrics['outside_mae']:.4f} inside_mae={metrics['inside_mae']:.4f}",
            flush=True,
        )

    manifest_path = args.output_root / "manifest.json"
    manifest_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    summary = _write_summary(args.output_root, records)
    (args.output_root / "kontext_reference_gallery.html").write_text(_render_gallery(gallery_rows, summary), encoding="utf-8")
    config = {
        "paradigm": "true reference-conditioned FLUX Kontext inpainting",
        "formula": "I_abnormal = G_kontext(image=I_normal, image_reference=I_reference_defect, mask=M, prompt)",
        "model": args.model,
        "normal_root": str(args.normal_root),
        "real_defect_root": str(args.real_defect_root),
        "real_mask_root": str(args.real_mask_root),
        "output_root": str(args.output_root),
        "limit": args.limit,
        "seed": args.seed,
        "num_inference_steps": args.num_inference_steps,
        "guidance_scale": args.guidance_scale,
        "true_cfg_scale": args.true_cfg_scale,
        "strength": args.strength,
        "mask_dilation_pixels": args.mask_dilation_pixels,
        "min_mask_fraction": args.min_mask_fraction,
        "max_mask_fraction": args.max_mask_fraction,
        "prompt_profile": args.prompt_profile,
        "labels_csv": str(args.labels_csv),
        "prompt": args.prompt,
        "replay_manifest": str(args.replay_manifest) if args.replay_manifest else None,
        "sample_indices": args.sample_indices,
        "disable_ip_adapter_image": args.disable_ip_adapter_image,
    }
    (args.output_root / "inference_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Generated {len(records)} Kontext reference-inpaint defects under {args.output_root}")


def resolve_prompt(prompt_profile: str, prompt_override: str | None) -> str:
    prompt, _ = resolve_prompt_for_sample(
        prompt_profile=prompt_profile,
        prompt_override=prompt_override,
        reference_defect_path=None,
    )
    return prompt


MAX_PROMPT_WORDS = 45


def _assert_prompt_length(prompt: str, *, sample_index: int) -> None:
    word_count = len(prompt.split())
    if word_count > MAX_PROMPT_WORDS:
        raise ValueError(
            f"Prompt for sample_{sample_index:03d} has {word_count} words (> {MAX_PROMPT_WORDS}); "
            "shorten typed prompts to avoid CLIP truncation."
        )


def resolve_prompt_for_sample(
    *,
    prompt_profile: str,
    prompt_override: str | None,
    reference_defect_path: Path | None,
    labels_csv: Path | None = None,
) -> tuple[str, list[str]]:
    if prompt_override:
        return prompt_override, []
    if prompt_profile == "typed":
        types = lookup_reference_defect_types(
            reference_defect_path or Path("missing.jpg"),
            labels_csv=labels_csv or DEFAULT_LABELS_CSV,
        )
        return build_typed_kontext_prompt(types), types
    if prompt_profile == "reference_calibrated":
        return str(PROMPT_PROFILES[prompt_profile]), []
    return str(PROMPT_PROFILES[prompt_profile]), []


def resolve_prompt_for_loaded_sample(
    *,
    prompt_profile: str,
    prompt_override: str | None,
    reference_defect_path: Path | None,
    labels_csv: Path | None,
    normal: Image.Image,
    reference_defect: Image.Image,
    target_mask: Image.Image,
) -> tuple[str, list[str], dict[str, float | str] | None]:
    if prompt_override or prompt_profile != "reference_calibrated":
        prompt, types = resolve_prompt_for_sample(
            prompt_profile=prompt_profile,
            prompt_override=prompt_override,
            reference_defect_path=reference_defect_path,
            labels_csv=labels_csv,
        )
        return prompt, types, None

    types = lookup_reference_defect_types(
        reference_defect_path or Path("missing.jpg"),
        labels_csv=labels_csv or DEFAULT_LABELS_CSV,
    )
    features = estimate_reference_prompt_features(
        normal_gray=np.asarray(normal.convert("L")),
        reference_gray=np.asarray(reference_defect.convert("L")),
        mask=np.asarray(target_mask.convert("L")),
    )
    prompt = build_reference_calibrated_kontext_prompt(
        defect_types=types,
        mask_fraction=float((np.asarray(target_mask.convert("L")) > 0).mean()),
        reference_inside_mae=features.reference_inside_mae,
        reference_coverage_fraction=features.reference_coverage_fraction,
        polarity=features.polarity,
        structure=features.structure,
    )
    return prompt, (types or ["unclassified"]), {
        "reference_inside_mae": features.reference_inside_mae,
        "reference_coverage_fraction": features.reference_coverage_fraction,
        "polarity": features.polarity,
        "structure": features.structure,
    }


def _parse_sample_indices(value: str | None) -> list[int] | None:
    if not value:
        return None
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def _build_jobs(args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.replay_manifest:
        manifest_records = json.loads(args.replay_manifest.read_text(encoding="utf-8"))
        sample_indices = _parse_sample_indices(args.sample_indices)
        if sample_indices is None:
            sample_indices = list(range(len(manifest_records)))
        jobs = []
        for sample_index in sample_indices:
            if sample_index < 0 or sample_index >= len(manifest_records):
                raise SystemExit(f"Sample index {sample_index} out of range for {args.replay_manifest}")
            record = manifest_records[sample_index]
            jobs.append(
                {
                    "sample_index": sample_index,
                    "normal_path": Path(record["source_image"]),
                    "reference_mask_path": Path(record["reference_mask"]),
                    "reference_defect_path": Path(record["reference_defect_image"]),
                    "seed": int(record.get("seed", args.seed + sample_index)),
                }
            )
        return jobs

    normals = list_image_paths(args.normal_root)
    masks = _filtered_masks(
        args.real_mask_root,
        min_fraction=args.min_mask_fraction,
        max_fraction=args.max_mask_fraction,
    )
    if not normals:
        raise SystemExit(f"No normal images found under {args.normal_root}")
    if not masks:
        raise SystemExit(f"No usable reference masks found under {args.real_mask_root}")

    rng = np.random.default_rng(args.seed)
    normal_indices = rng.choice(len(normals), size=args.limit, replace=args.limit > len(normals))
    mask_indices = rng.choice(len(masks), size=args.limit, replace=args.limit > len(masks))
    jobs = []
    for index, (normal_index, mask_index) in enumerate(zip(normal_indices, mask_indices, strict=True)):
        reference_mask_path = masks[int(mask_index)]
        jobs.append(
            {
                "sample_index": index,
                "normal_path": normals[int(normal_index)],
                "reference_mask_path": reference_mask_path,
                "reference_defect_path": defect_image_path_for_mask(reference_mask_path, args.real_defect_root),
                "seed": args.seed + index,
            }
        )
    return jobs


def build_kontext_inpaint_kwargs(
    *,
    normal: Image.Image,
    reference: Image.Image,
    mask: Image.Image,
    prompt: str,
    seed: int,
    num_inference_steps: int,
    guidance_scale: float,
    true_cfg_scale: float,
    strength: float = 1.0,
    negative_prompt: str | None = None,
) -> dict[str, Any]:
    width, height = normal.size
    return {
        "image": normal,
        "image_reference": reference,
        "ip_adapter_image": reference,
        "mask_image": mask,
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "height": height,
        "width": width,
        "strength": strength,
        "num_inference_steps": num_inference_steps,
        "guidance_scale": guidance_scale,
        "true_cfg_scale": true_cfg_scale,
        "seed": seed,
    }


def load_kontext_pipeline(model_id: str):
    ensure_hf_authenticated()
    import torch
    from diffusers import FluxKontextInpaintPipeline

    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        dtype = torch.bfloat16
    else:
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    pipe = FluxKontextInpaintPipeline.from_pretrained(model_id, torch_dtype=dtype)
    if torch.cuda.is_available():
        pipe = pipe.to("cuda")
    return pipe


def run_kontext_inpaint(pipe, kwargs: dict[str, Any]) -> Image.Image:
    import torch

    call_kwargs = dict(kwargs)
    seed = int(call_kwargs.pop("seed"))
    generator_device = "cuda" if torch.cuda.is_available() else "cpu"
    call_kwargs["generator"] = torch.Generator(device=generator_device).manual_seed(seed)
    try:
        result = pipe(**call_kwargs).images[0]
    except (AttributeError, ValueError) as exc:
        message = str(exc)
        if "IP Adapter" not in message and "ip_adapter" not in message and "encoder_hid_proj" not in message:
            raise
        call_kwargs.pop("ip_adapter_image", None)
        call_kwargs.pop("negative_ip_adapter_image", None)
        result = pipe(**call_kwargs).images[0]
    _assert_nonblank_image(result)
    return result


def normalize_generated_size(generated: Image.Image, *, target_size: tuple[int, int]) -> Image.Image:
    if generated.size == target_size:
        return generated
    return generated.resize(target_size, Image.BICUBIC)


def _assert_nonblank_image(image: Image.Image) -> None:
    array = np.asarray(image.convert("RGB"))
    if array.size == 0 or float(array.max()) <= 1.0 or float(array.std()) <= 0.0:
        raise RuntimeError("Kontext returned a blank image.")


def _make_asset_dirs(output_root: Path) -> dict[str, Path]:
    names = (
        "normals",
        "reference_defects",
        "reference_masks",
        "target_masks",
        "generated",
        "diff_masks",
    )
    dirs = {name: output_root / name for name in names}
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    return dirs


def _filtered_masks(root: Path, *, min_fraction: float, max_fraction: float) -> list[Path]:
    masks = []
    for path in list_mask_paths(root):
        mask = np.asarray(Image.open(path).convert("L"))
        fraction = float((mask > 0).mean())
        if min_fraction <= fraction <= max_fraction:
            masks.append(path)
    return masks


def _save_sample_assets(
    *,
    index: int,
    dirs: dict[str, Path],
    normal: Image.Image,
    reference_defect: Image.Image,
    reference_mask: Image.Image,
    target_mask: Image.Image,
    generated: Image.Image,
) -> dict[str, Path]:
    stem = f"sample_{index:03d}"
    paths = {
        "normal": dirs["normals"] / f"{stem}_normal.png",
        "reference_defect": dirs["reference_defects"] / f"{stem}_reference_defect.png",
        "reference_mask": dirs["reference_masks"] / f"{stem}_reference_mask.png",
        "target_mask": dirs["target_masks"] / f"{stem}_target_mask.png",
        "generated": dirs["generated"] / f"{stem}_generated.png",
    }
    normal.save(paths["normal"])
    reference_defect.save(paths["reference_defect"])
    reference_mask.save(paths["reference_mask"])
    target_mask.save(paths["target_mask"])
    generated.save(paths["generated"])

    normal_gray = np.asarray(normal.convert("L"))
    generated_gray = np.asarray(generated.convert("L"))
    diff_mask = pseudo_mask_from_difference(generated_gray, normal_gray, quantile=0.92)
    diff_path = dirs["diff_masks"] / f"{stem}_diff_mask.png"
    Image.fromarray((diff_mask > 0).astype(np.uint8) * 255, mode="L").save(diff_path)
    paths["diff_mask"] = diff_path
    return paths


def _sample_metrics(
    *,
    normal: Image.Image,
    generated: Image.Image,
    mask: Image.Image,
    reference: Image.Image,
) -> dict[str, float]:
    normal_arr = np.asarray(normal.convert("L"), dtype=np.float32)
    generated_arr = np.asarray(generated.convert("L"), dtype=np.float32)
    reference_arr = np.asarray(reference.convert("L"), dtype=np.float32)
    mask_arr = np.asarray(mask.convert("L")) > 0
    outside = ~mask_arr
    diff = np.abs(generated_arr - normal_arr)
    ref_diff = np.abs(reference_arr - normal_arr)
    pseudo = pseudo_mask_from_difference(generated_arr.astype(np.uint8), normal_arr.astype(np.uint8), quantile=0.92) > 0
    intersection = float(np.logical_and(mask_arr, pseudo).sum())
    union = float(np.logical_or(mask_arr, pseudo).sum())
    return {
        "mask_fraction": float(mask_arr.mean()),
        "outside_mae": float(diff[outside].mean()) if outside.any() else 0.0,
        "inside_mae": float(diff[mask_arr].mean()) if mask_arr.any() else 0.0,
        "reference_inside_mae": float(ref_diff[mask_arr].mean()) if mask_arr.any() else 0.0,
        "mask_iou_with_diff": intersection / union if union > 0 else 0.0,
        "generated_min": float(np.asarray(generated.convert("RGB")).min()),
        "generated_max": float(np.asarray(generated.convert("RGB")).max()),
    }


def _write_summary(output_root: Path, records: list[dict[str, Any]]) -> dict[str, float | int | str]:
    keys = ("outside_mae", "inside_mae", "reference_inside_mae", "mask_iou_with_diff", "mask_fraction")
    summary: dict[str, float | int | str] = {
        "num_samples": len(records),
        "manifest": str(output_root / "manifest.json"),
        "gallery": str(output_root / "kontext_reference_gallery.html"),
    }
    for key in keys:
        values = [float(record["metrics"][key]) for record in records]
        summary[f"mean_{key}"] = float(np.mean(values)) if values else 0.0
    (output_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _render_gallery(rows: list[dict[str, Any]], summary: dict[str, Any]) -> str:
    cards = []
    for index, row in enumerate(rows):
        paths = row["paths"]
        cards.append(
            f"""
            <article class="card">
              <h2>Sample {index:03d}</h2>
              <p>
                outside_mae={row['outside_mae']:.4f},
                inside_mae={row['inside_mae']:.4f},
                reference_inside_mae={row['reference_inside_mae']:.4f},
                mask_iou_with_diff={row['mask_iou_with_diff']:.4f}
              </p>
              <div class="grid">
                <figure><img src="{_rel(paths['normal'])}"><figcaption>Target normal</figcaption></figure>
                <figure><img src="{_rel(paths['reference_defect'])}"><figcaption>Reference defect condition</figcaption></figure>
                <figure><img src="{_rel(paths['target_mask'])}"><figcaption>Target edit mask</figcaption></figure>
                <figure><img src="{_rel(paths['generated'])}"><figcaption>Kontext generated</figcaption></figure>
                <figure><img src="{_rel(paths['diff_mask'])}"><figcaption>Generated-vs-normal pseudo diff</figcaption></figure>
                <figure><img src="{_rel(paths['reference_mask'])}"><figcaption>Original reference mask</figcaption></figure>
              </div>
            </article>
            """
        )
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>FLUX Kontext Reference Inpaint</title>
  <style>
    body {{ font-family: sans-serif; margin: 24px; background: #111; color: #eee; }}
    .grid {{ display: grid; grid-template-columns: repeat(3, minmax(180px, 1fr)); gap: 12px; }}
    img {{ width: 100%; border: 1px solid #333; background: #000; }}
    figure {{ margin: 0; }}
    figcaption {{ font-size: 12px; color: #aaa; margin-top: 4px; }}
    .card {{ margin-bottom: 32px; padding-bottom: 24px; border-bottom: 1px solid #333; }}
  </style>
</head>
<body>
  <h1>FLUX Kontext Reference Inpaint</h1>
  <p>
    Samples={summary['num_samples']},
    mean_outside_mae={summary['mean_outside_mae']:.4f},
    mean_inside_mae={summary['mean_inside_mae']:.4f},
    mean_mask_iou_with_diff={summary['mean_mask_iou_with_diff']:.4f}
  </p>
  {''.join(cards)}
</body>
</html>
"""


def _rel(path: Path) -> str:
    return str(path.relative_to(path.parents[1]))


if __name__ == "__main__":
    main()
