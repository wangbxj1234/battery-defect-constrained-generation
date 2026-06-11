#!/usr/bin/env python
"""Replay one augmentation slot with a fixed prompt across multiple seeds."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from battery_defect_lab.augmentation.perceptual import LpipsScorer, crop_defect_region, realism_distance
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


def _font(size: int):
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _load_record(manifest: Path, image_name: str) -> dict:
    records = json.loads(manifest.read_text(encoding="utf-8"))
    matches = [record for record in records if Path(record["image"]).name == image_name]
    if not matches:
        raise SystemExit(f"Record not found for {image_name} in {manifest}")
    return matches[0]


def _placed_mask_from_record(record: dict) -> np.ndarray:
    mask_path = PROJECT_ROOT / record["mask"]
    clean_path = PROJECT_ROOT / record["source_clean_image"]
    clean = Image.open(clean_path).convert("RGB")
    mask = Image.open(mask_path).convert("L").resize(clean.size, Image.NEAREST)
    return np.asarray(mask, dtype=np.uint8)


def _params_for_record(record: dict, seed: int) -> GenParams:
    policy = AdaptivePromptPolicy(realism_prompt=False)
    strength_level = 1
    containment_level = 0
    if "trajectory" in (record.get("agent") or {}):
        # Same default plan used unless escalation happened before acceptance.
        accepted_index = int(record["agent"].get("accepted_index", 0))
        if accepted_index > 0 and len(record["agent"]["trajectory"]) > 1:
            first = record["agent"]["trajectory"][0]
            second = record["agent"]["trajectory"][1]
            if first.get("failure") == "ok" and second.get("failure") == "ok":
                strength_level = 1
    plan = AgentPlan(strength_level=strength_level, containment_level=containment_level, seed_offset=0)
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


def _montage(record: dict, results: list[dict], out_path: Path) -> None:
    recon = reconstruct_placed_reference(record)
    if recon is None:
        return
    placed_reference, bbox = recon
    donor = crop_defect_region(placed_reference, bbox, pad_frac=0.45)

    cell = 220
    cols = 1 + len(results)
    header_h = 34
    canvas = Image.new("RGB", (cell * cols, header_h + cell + 40), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font = _font(14)
    draw.text((8, 8), f"Fixed prompt replay | {Path(record['image']).name}", fill=(30, 30, 30), font=font)

    def letterbox(arr: np.ndarray) -> Image.Image:
        image = Image.fromarray(arr)
        scale = min(cell / image.width, cell / image.height)
        resized = image.resize((max(1, int(image.width * scale)), max(1, int(image.height * scale))), Image.BICUBIC)
        tile = Image.new("RGB", (cell, cell), (245, 245, 245))
        tile.paste(resized, ((cell - resized.width) // 2, (cell - resized.height) // 2))
        return tile

    canvas.paste(letterbox(donor), (0, header_h + 20))
    draw.text((8, header_h + 2), "Original", fill=(60, 60, 60), font=font)

    for idx, item in enumerate(results, start=1):
        generated = np.asarray(Image.open(item["image"]).convert("RGB"))
        crop = crop_defect_region(generated, bbox, pad_frac=0.45)
        canvas.paste(letterbox(crop), (idx * cell, header_h + 20))
        draw.text((idx * cell + 8, header_h + 2), f"seed {item['seed']}", fill=(60, 60, 60), font=font)
        draw.text((idx * cell + 8, header_h + cell + 4), f"LPIPS {item['lpips']:.4f}", fill=(90, 90, 90), font=font)

    canvas.save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT / "data/generated/flux_kontext_augmented_n36x5_realism/manifest.json",
    )
    parser.add_argument("--image-name", default="image_1475_aug2.png")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "data/generated/fixed_prompt_replay_2085_1475",
    )
    parser.add_argument(
        "--seeds",
        default="7071,8071,9071,10071,11071,12071",
        help="Comma-separated FLUX seeds to replay with the accepted prompt.",
    )
    args = parser.parse_args()

    record = _load_record(args.manifest, args.image_name)
    prompt = record["agent"]["prompt"]
    base_seed = int(record["agent"].get("base_seed", record["agent"].get("seed", 7071)))
    seeds = [int(part.strip()) for part in args.seeds.split(",") if part.strip()]

    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "images").mkdir(exist_ok=True)

    clean_path = PROJECT_ROOT / record["source_clean_image"]
    normal = Image.open(clean_path).convert("RGB")
    recon = reconstruct_placed_reference(record)
    if recon is None:
        raise SystemExit("Could not reconstruct placed reference")
    placed_reference, bbox = recon
    placed_reference_pil = Image.fromarray(placed_reference, mode="RGB")
    placed_mask = _placed_mask_from_record(record)

    scorer = LpipsScorer(net="alex")
    pipe = load_kontext_pipeline(KONTEXT_MODEL_ID)

    results: list[dict] = []
    for seed in seeds:
        params = _params_for_record(record, seed)
        gen_mask = dilate_mask(Image.fromarray(placed_mask, mode="L"), pixels=params.mask_dilation_pixels)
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
            placed_reference=placed_reference,
            bbox_xywh=bbox,
            scorer=scorer,
            pad_frac=0.25,
        )
        out_image = args.output_root / "images" / f"seed_{seed}.png"
        Image.fromarray(generated_arr).save(out_image)
        results.append({"seed": seed, "lpips": float(lpips), "image": str(out_image)})

    summary = {
        "source_record": record["image"],
        "template": record["placement"]["source_template_defect"],
        "clean_image": record["source_clean_image"],
        "accepted_prompt": prompt,
        "accepted_seed": int(record["agent"]["seed"]),
        "base_seed": base_seed,
        "replayed_seeds": results,
    }
    (args.output_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    montage_path = PROJECT_ROOT / "reports/augmentation/realism_beforeafter/realism_report_zh_assets/replay_2085_fixed_prompt_seeds.png"
    montage_path.parent.mkdir(parents=True, exist_ok=True)
    _montage(record, results, montage_path)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
