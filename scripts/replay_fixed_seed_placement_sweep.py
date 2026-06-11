#!/usr/bin/env python
"""Replay one prompt+seed with different defect mask placements on the same clean image."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from battery_defect_lab.augmentation.perceptual import LpipsScorer, crop_defect_region, realism_distance
from battery_defect_lab.augmentation.placement import (
    MaskPlacementSampler,
    PlacedDefect,
    placement_diversity_ok,
)
from battery_defect_lab.augmentation.template_library import Template, load_template_assets
from battery_defect_lab.inpaint_adapter import dilate_mask
from battery_defect_lab.prompt_agent import AgentPlan, AdaptivePromptPolicy, GenParams
from battery_defect_lab.runtime import PROJECT_ROOT

from eval_realism_report import reconstruct_placed_reference
from run_flux_kontext_reference_inpaint import (
    KONTEXT_MODEL_ID,
    build_kontext_inpaint_kwargs,
    load_kontext_pipeline,
    normalize_generated_size,
    run_kontext_inpaint,
)

DEFAULT_MANIFEST = PROJECT_ROOT / "data/generated/flux_kontext_augmented_n36x5_realism/manifest.json"
DEFAULT_PLACEMENT_SEEDS = [101, 202, 303, 404, 505, 606, 707, 808]

HERO_GROUPS = {
    "Surface_Crack": "image_579.jpg",
    "Pinhole": "image_1465.jpg",
    "unclassified": "image_2168.jpg",
}

CLASS_EN = {
    "Surface_Crack": "Surface Crack",
    "Pinhole": "Pinhole",
    "unclassified": "Unclassified Defect",
}


def _font_cjk(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    path = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"
    if Path(path).is_file():
        return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _font_latin(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"] if bold else []
    ) + [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _draw_centered_text(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    text: str,
    *,
    font,
    fill: tuple[int, int, int],
) -> None:
    x0, y0, x1, y1 = box
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = x0 + max(0, (x1 - x0 - tw) // 2)
    y = y0 + max(0, (y1 - y0 - th) // 2)
    draw.text((x, y), text, fill=fill, font=font)


def _template_mask_path(template_defect: str | Path) -> Path:
    text = str(template_defect)
    return Path(
        text.replace("/test/coating_defect/", "/ground_truth/coating_defect/").replace(".jpg", "_mask.png")
    )


def _template_corner_panel(defect_path: Path, mask_path: Path, panel_w: int, panel_h: int) -> Image.Image:
    """Top-left inset: source template defect + its GT mask."""
    defect = Image.open(defect_path).convert("RGB")
    mask = Image.open(mask_path).convert("L")
    half_h = panel_h // 2
    top, _, _, _ = _letterbox_tile(defect, panel_w, half_h)
    mask_rgb = Image.merge("RGB", (mask, mask, mask))
    bottom, _, _, _ = _letterbox_tile(mask_rgb, panel_w, panel_h - half_h)

    panel = Image.new("RGB", (panel_w, panel_h), (248, 248, 248))
    panel.paste(top, (0, 0))
    panel.paste(bottom, (0, half_h))
    draw = ImageDraw.Draw(panel)
    draw.line((0, half_h, panel_w, half_h), fill=(210, 210, 210), width=1)
    return panel


def _load_records(manifest: Path) -> list[dict]:
    return json.loads(manifest.read_text(encoding="utf-8"))


def _load_record(manifest: Path, image_name: str) -> dict:
    matches = [record for record in _load_records(manifest) if Path(record["image"]).name == image_name]
    if not matches:
        raise SystemExit(f"Record not found for {image_name} in {manifest}")
    return matches[0]


def find_best_record_for_template(manifest: Path, template_name: str) -> dict:
    template_path = f"data/processed/coatingvision_mvtec/test/coating_defect/{template_name}"
    group = [
        record
        for record in _load_records(manifest)
        if record.get("placement", {}).get("source_template_defect") == template_path
    ]
    if not group:
        raise SystemExit(f"No records for template {template_name} in {manifest}")
    return min(group, key=lambda record: float((record.get("realism") or {}).get("lpips", 999.0)))


def _params_for_record(record: dict, seed: int) -> GenParams:
    policy = AdaptivePromptPolicy(realism_prompt=False)
    plan = AgentPlan(strength_level=1, containment_level=0, seed_offset=0)
    params = policy.params_for(plan, base_seed=seed)
    return GenParams(
        guidance_scale=params.guidance_scale,
        true_cfg_scale=params.true_cfg_scale,
        num_inference_steps=params.num_inference_steps,
        strength=params.strength,
        mask_dilation_pixels=params.mask_dilation_pixels,
        seed=seed,
        negative_prompt=params.negative_prompt,
    )


def _placed_from_record(record: dict) -> PlacedDefect:
    recon = reconstruct_placed_reference(record)
    if recon is None:
        raise SystemExit("Could not reconstruct original placement from manifest record")
    placed_reference, bbox = recon
    placement = record["placement"]
    clean_path = PROJECT_ROOT / record["source_clean_image"]
    clean = np.asarray(Image.open(clean_path).convert("RGB"), dtype=np.uint8)
    mask_path = PROJECT_ROOT / record["mask"]
    placed_mask = np.asarray(
        Image.open(mask_path).convert("L").resize(clean.shape[1::-1], Image.NEAREST),
        dtype=np.uint8,
    )
    transform = placement["transform"]
    return PlacedDefect(
        placed_mask=placed_mask,
        placed_reference=placed_reference,
        bbox=bbox,
        transform={
            "rot_k": int(transform["rot_k"]),
            "flip_h": bool(transform["flip_h"]),
            "flip_v": bool(transform["flip_v"]),
        },
        types=tuple(record.get("defect_types", ())),
    )


def _template_from_record(record: dict) -> Template:
    placement = record["placement"]
    return Template(
        mask_path=Path(placement["source_template_mask"]),
        defect_path=Path(placement["source_template_defect"]),
        types=tuple(record.get("defect_types", ())),
        mask_fraction=0.0,
        bbox_fraction=0.0,
    )


def _sample_diverse_placements(
    *,
    clean_rgb: np.ndarray,
    template: Template,
    placement_seeds: list[int],
    min_center_distance: float,
    max_mask_iou: float,
    enable_rotation: bool = True,
    enable_flip: bool = True,
) -> list[tuple[int, PlacedDefect]]:
    normal_size = (clean_rgb.shape[1], clean_rgb.shape[0])
    assets = load_template_assets(template, normal_size)
    sampler = MaskPlacementSampler(
        enable_rotation=enable_rotation,
        enable_flip=enable_flip,
        max_tries=40,
    )
    accepted: list[PlacedDefect] = []
    results: list[tuple[int, PlacedDefect]] = []

    for seed in placement_seeds:
        rng = np.random.default_rng(seed)
        for _ in range(80):
            try:
                placed = sampler.sample(
                    clean_rgb=clean_rgb,
                    defect_crop=assets.defect_crop,
                    mask_crop=assets.mask_crop,
                    types=assets.types,
                    rng=rng,
                )
            except Exception:
                continue
            if placement_diversity_ok(
                placed,
                accepted,
                min_center_distance=min_center_distance,
                max_mask_iou=max_mask_iou,
            ):
                accepted.append(placed)
                results.append((seed, placed))
                break
    return results


def _placement_label(placed: PlacedDefect) -> str:
    x0, y0, cw, ch = placed.bbox
    transform = placed.transform
    return (
        f"({x0},{y0}) "
        f"r{transform['rot_k']} "
        f"{'H' if transform['flip_h'] else ''}{'V' if transform['flip_v'] else ''}"
    )


def _letterbox_tile(image: Image.Image, cell_w: int, cell_h: int) -> tuple[Image.Image, float, int, int]:
    """Fit ``image`` into a fixed cell; return tile plus letterbox scale/offset."""
    scale = min(cell_w / image.width, cell_h / image.height)
    resized = image.resize(
        (max(1, int(image.width * scale)), max(1, int(image.height * scale))),
        Image.BICUBIC,
    )
    tile = Image.new("RGB", (cell_w, cell_h), (248, 248, 248))
    off_x = (cell_w - resized.width) // 2
    off_y = (cell_h - resized.height) // 2
    tile.paste(resized, (off_x, off_y))
    return tile, scale, off_x, off_y


def _overlay_mask(
    rgb: np.ndarray,
    mask: np.ndarray,
    *,
    color: tuple[int, int, int] = (255, 48, 48),
    alpha: float = 0.42,
) -> np.ndarray:
    """Tint mask pixels on a full-size image; background orientation unchanged."""
    out = rgb.astype(np.float32)
    region = mask > 0
    for channel, value in enumerate(color):
        out[..., channel][region] = out[..., channel][region] * (1.0 - alpha) + value * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def _compose_mask_cell(
    clean_rgb: np.ndarray,
    generated_rgb: np.ndarray,
    mask: np.ndarray,
    cell_w: int,
    cell_h: int,
) -> Image.Image:
    """Top: fixed-orientation clean + red mask. Bottom: generated (canvas never rotated)."""
    half_h = cell_h // 2
    mask_view = _overlay_mask(clean_rgb, mask)
    top, _, _, _ = _letterbox_tile(Image.fromarray(mask_view), cell_w, half_h)
    bottom, _, _, _ = _letterbox_tile(Image.fromarray(generated_rgb), cell_w, cell_h - half_h)

    tile = Image.new("RGB", (cell_w, cell_h), (248, 248, 248))
    tile.paste(top, (0, 0))
    tile.paste(bottom, (0, half_h))
    draw = ImageDraw.Draw(tile)
    draw.line((0, half_h, cell_w, half_h), fill=(210, 210, 210), width=1)
    return tile


def montage_placement_sweep(
    results: list[dict],
    out_path: Path,
    *,
    fixed_seed: int,
    title: str = "",
    subtitle: str = "",
    show_header: bool = True,
    clean_image: str | Path | None = None,
    template_defect: str | Path | None = None,
    template_mask: str | Path | None = None,
    exclude_tags: list[str] | None = None,
) -> None:
    """3x3 grid: top-left = template defect+mask; other cells = placement variants."""
    exclude = set(exclude_tags or [])
    filtered = [item for item in results if item.get("tag") not in exclude]
    max_variants = 8 if template_defect is not None else 9
    filtered = filtered[:max_variants]

    cols = rows = 3
    if show_header:
        cell_w, cell_h = 296, 268
        label_h = 44
        pad = 12
        header_h = 64
        label_font = _font_latin(12)
        metric_font = _font_latin(11)
    else:
        pad = 12
        label_h = 48
        header_h = 0
        grid_w_target = 1920
        grid_h_target = 1080
        cell_w = (grid_w_target - (cols + 1) * pad) // cols
        cell_h = (grid_h_target - (rows + 1) * pad) // rows - label_h
        grid_w = cols * cell_w + (cols + 1) * pad
        grid_h = rows * (cell_h + label_h) + (rows + 1) * pad
        label_font = _font_latin(18)
        metric_font = _font_latin(16)
    if show_header:
        grid_w = cols * cell_w + (cols + 1) * pad
        grid_h = rows * (cell_h + label_h) + (rows + 1) * pad
    canvas = Image.new("RGB", (grid_w, header_h + grid_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    if show_header:
        title_font = _font_latin(15, bold=True)
        subtitle_font = _font_latin(10)
        _draw_centered_text(
            draw,
            (pad, 8, grid_w - pad, 34),
            title,
            font=title_font,
            fill=(20, 20, 20),
        )
        sub = subtitle or (
            f"Fixed prompt & seed {fixed_seed} | same template & clean coating | mask position/rotation only"
        )
        _draw_centered_text(
            draw,
            (pad, 36, grid_w - pad, header_h - 6),
            sub,
            font=subtitle_font,
            fill=(90, 90, 90),
        )

    clean_rgb = None
    if clean_image is not None:
        clean_rgb = np.asarray(Image.open(clean_image).convert("RGB"), dtype=np.uint8)

    grid_origin_y = header_h + pad
    variant_idx = 0
    for grid_idx in range(cols * rows):
        row, col = divmod(grid_idx, cols)
        origin_x = pad + col * (cell_w + pad)
        origin_y = grid_origin_y + row * (cell_h + label_h + pad)
        label_top = origin_y + cell_h + 2
        label_box = (origin_x, label_top, origin_x + cell_w, label_top + label_h)

        if grid_idx == 0 and template_defect is not None:
            mask_path = Path(template_mask) if template_mask else _template_mask_path(template_defect)
            tile = _template_corner_panel(Path(template_defect), mask_path, cell_w, cell_h)
            canvas.paste(tile, (origin_x, origin_y))
            _draw_centered_text(draw, (label_box[0], label_box[1], label_box[2], label_box[1] + 20), "Source template", font=label_font, fill=(40, 40, 40))
            _draw_centered_text(
                draw,
                (label_box[0], label_box[1] + 20, label_box[2], label_box[3]),
                "Defect image / GT mask",
                font=metric_font,
                fill=(100, 100, 100),
            )
            continue

        item_idx = grid_idx - (1 if template_defect is not None else 0)
        if item_idx >= len(filtered):
            placeholder = Image.new("RGB", (cell_w, cell_h), (250, 250, 250))
            canvas.paste(placeholder, (origin_x, origin_y))
            continue
        item = filtered[item_idx]

        generated = np.asarray(Image.open(item["image"]).convert("RGB"), dtype=np.uint8)
        mask = np.asarray(Image.open(item["mask"]).convert("L"), dtype=np.uint8)
        if mask.shape[:2] != generated.shape[:2]:
            mask = np.asarray(
                Image.fromarray(mask).resize((generated.shape[1], generated.shape[0]), Image.NEAREST),
                dtype=np.uint8,
            )
        if clean_rgb is None:
            clean_rgb = generated.copy()
        tile = _compose_mask_cell(clean_rgb, generated, mask, cell_w, cell_h)
        canvas.paste(tile, (origin_x, origin_y))

        if item["tag"] == "original":
            caption = "Reference placement"
            caption_font = label_font
        else:
            variant_idx += 1
            caption = f"Variant {variant_idx}"
            caption_font = label_font

        lpips = item["lpips"]
        lpips_color = (30, 30, 30) if lpips <= 0.1 else ((180, 50, 50) if lpips > 0.2 else (120, 90, 20))
        _draw_centered_text(
            draw,
            (label_box[0], label_box[1], label_box[2], label_box[1] + 20),
            caption,
            font=caption_font,
            fill=(40, 40, 40),
        )
        _draw_centered_text(
            draw,
            (label_box[0], label_box[1] + 20, label_box[2], label_box[3]),
            f"LPIPS {lpips:.3f}",
            font=metric_font,
            fill=lpips_color,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def run_placement_sweep(
    record: dict,
    *,
    output_root: Path,
    fixed_seed: int | None = None,
    placement_seeds: list[int] | None = None,
    include_original_placement: bool = True,
    montage_path: Path | None = None,
    montage_title: str | None = None,
    enable_rotation: bool = True,
    enable_flip: bool = True,
    pipe=None,
    scorer: LpipsScorer | None = None,
) -> dict:
    prompt = record["agent"]["prompt"]
    fixed_seed = int(fixed_seed if fixed_seed is not None else record["agent"]["seed"])
    placement_seeds = list(placement_seeds or DEFAULT_PLACEMENT_SEEDS)

    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "images").mkdir(exist_ok=True)
    (output_root / "masks").mkdir(exist_ok=True)
    (output_root / "references").mkdir(exist_ok=True)

    clean_path = PROJECT_ROOT / record["source_clean_image"]
    normal = Image.open(clean_path).convert("RGB")
    clean_rgb = np.asarray(normal, dtype=np.uint8)
    template = _template_from_record(record)

    placements: list[tuple[str, PlacedDefect]] = []
    if include_original_placement:
        placements.append(("original", _placed_from_record(record)))

    sampled = _sample_diverse_placements(
        clean_rgb=clean_rgb,
        template=template,
        placement_seeds=placement_seeds,
        min_center_distance=24.0,
        max_mask_iou=0.15,
        enable_rotation=enable_rotation,
        enable_flip=enable_flip,
    )
    for seed, placed in sampled:
        placements.append((f"pseed_{seed}", placed))

    if len(placements) < 2:
        raise SystemExit("Need at least two distinct placements")

    params = _params_for_record(record, fixed_seed)
    scorer = scorer or LpipsScorer(net="alex")
    owns_pipe = pipe is None
    if owns_pipe:
        pipe = load_kontext_pipeline(KONTEXT_MODEL_ID)

    results: list[dict] = []
    for tag, placed in placements:
        placed_reference_pil = Image.fromarray(placed.placed_reference, mode="RGB")
        gen_mask = dilate_mask(Image.fromarray(placed.placed_mask, mode="L"), pixels=params.mask_dilation_pixels)
        kwargs = build_kontext_inpaint_kwargs(
            normal=normal,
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
        generated = normalize_generated_size(run_kontext_inpaint(pipe, kwargs), target_size=normal.size)
        generated_arr = np.asarray(generated.convert("RGB"), dtype=np.uint8)
        lpips = realism_distance(
            generated=generated_arr,
            placed_reference=placed.placed_reference,
            bbox_xywh=placed.bbox,
            scorer=scorer,
            pad_frac=0.25,
        )

        out_image = output_root / "images" / f"{tag}_seed{fixed_seed}.png"
        out_mask = output_root / "masks" / f"{tag}_mask.png"
        out_ref = output_root / "references" / f"{tag}_placed_reference.png"
        Image.fromarray(generated_arr).save(out_image)
        Image.fromarray(placed.placed_mask, mode="L").save(out_mask)
        placed_reference_pil.save(out_ref)

        results.append(
            {
                "tag": tag,
                "label": "original" if tag == "original" else _placement_label(placed),
                "placement_seed": None if tag == "original" else int(tag.split("_", 1)[1]),
                "bbox_xywh": list(placed.bbox),
                "transform": placed.transform,
                "center": list(placed.center),
                "fixed_seed": fixed_seed,
                "lpips": float(lpips),
                "image": str(out_image),
                "mask": str(out_mask),
                "placed_reference": str(out_ref),
            }
        )

    template_name = Path(record["placement"]["source_template_defect"]).name
    clean_name = Path(record["source_clean_image"]).name
    summary = {
        "class_name": record.get("class_name"),
        "source_record": record["image"],
        "source_record_name": Path(record["image"]).name,
        "source_lpips": float((record.get("realism") or {}).get("lpips", 0.0)),
        "template": record["placement"]["source_template_defect"],
        "template_name": template_name,
        "clean_image": record["source_clean_image"],
        "clean_name": clean_name,
        "accepted_prompt": prompt,
        "fixed_seed": fixed_seed,
        "placement_seeds": placement_seeds,
        "enable_rotation": enable_rotation,
        "enable_flip": enable_flip,
        "placements": results,
    }
    (output_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if montage_path is not None:
        title = montage_title or (
            f"Fixed seed {fixed_seed} + fixed prompt | vary placement | "
            f"{template_name} on {clean_name}"
        )
        placement = record["placement"]
        montage_placement_sweep(
            results,
            montage_path,
            fixed_seed=fixed_seed,
            title=title,
            clean_image=clean_path,
            template_defect=PROJECT_ROOT / placement["source_template_defect"],
            template_mask=PROJECT_ROOT / placement["source_template_mask"],
        )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--image-name", default=None)
    parser.add_argument("--template", default=None, help="Template basename, e.g. image_579.jpg")
    parser.add_argument("--fixed-seed", type=int, default=None)
    parser.add_argument(
        "--placement-seeds",
        default=",".join(str(seed) for seed in DEFAULT_PLACEMENT_SEEDS),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "data/generated/fixed_seed_placement_sweep_2085_1475",
    )
    parser.add_argument("--include-original-placement", action="store_true", default=True)
    parser.add_argument("--montage-path", type=Path, default=None)
    parser.add_argument("--translation-only", action="store_true", help="Only translate mask; no rot90/flip.")
    args = parser.parse_args()

    if args.image_name:
        record = _load_record(args.manifest, args.image_name)
    elif args.template:
        record = find_best_record_for_template(args.manifest, args.template)
    else:
        record = _load_record(args.manifest, "image_1475_aug2.png")

    placement_seeds = [int(part.strip()) for part in args.placement_seeds.split(",") if part.strip()]
    template_slug = Path(record["placement"]["source_template_defect"]).stem
    clean_slug = Path(record["source_clean_image"]).stem
    montage_path = args.montage_path or (
        PROJECT_ROOT
        / "reports/augmentation/realism_beforeafter/realism_report_zh_assets"
        / f"replay_{template_slug}_{clean_slug}_fixed_seed_placements.png"
    )

    summary = run_placement_sweep(
        record,
        output_root=args.output_root,
        fixed_seed=args.fixed_seed,
        placement_seeds=placement_seeds,
        include_original_placement=args.include_original_placement,
        montage_path=montage_path,
        enable_rotation=not args.translation_only,
        enable_flip=not args.translation_only,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
