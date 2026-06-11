#!/usr/bin/env python
"""Placement sweeps for PPT: one ultra-low-LPIPS Approach A group per defect type."""
from __future__ import annotations

import json
from pathlib import Path

from battery_defect_lab.augmentation.perceptual import LpipsScorer
from battery_defect_lab.runtime import PROJECT_ROOT

from replay_fixed_seed_placement_sweep import (
    CLASS_EN,
    DEFAULT_MANIFEST,
    DEFAULT_PLACEMENT_SEEDS,
    find_best_record_for_template,
    montage_placement_sweep,
    run_placement_sweep,
)
from run_flux_kontext_reference_inpaint import KONTEXT_MODEL_ID, load_kontext_pipeline

ASSETS = PROJECT_ROOT / "reports/augmentation/realism_beforeafter/realism_report_zh_assets"
OUTPUT_BASE = PROJECT_ROOT / "data/generated/fixed_seed_placement_sweeps_ppt"

# Surface Crack image_2085 already in fixed_seed_placement_sweep_2085_1475
PPT_GROUPS = [
    {
        "class_name": "Pinhole",
        "template": "image_1588.jpg",
        "note": "Approach A catalog-best Pinhole single record LPIPS 0.0064",
    },
    {
        "class_name": "unclassified",
        "template": "image_146.jpg",
        "note": "Approach A catalog group mean LPIPS 0.0075, min 0.0067",
    },
]


def _exclude_worst_tag(placements: list[dict], *, margin: float = 0.08) -> list[str]:
    """Drop the single worst placement if it is far worse than the median."""
    if len(placements) < 4:
        return []
    scored = sorted(
        [p for p in placements if p.get("tag") != "original"],
        key=lambda item: item["lpips"],
    )
    if not scored:
        return []
    worst = scored[-1]
    median = scored[len(scored) // 2]["lpips"]
    if worst["lpips"] > max(0.15, median + margin):
        return [worst["tag"]]
    return []


def main() -> None:
    OUTPUT_BASE.mkdir(parents=True, exist_ok=True)
    ASSETS.mkdir(parents=True, exist_ok=True)

    pipe = load_kontext_pipeline(KONTEXT_MODEL_ID)
    scorer = LpipsScorer(net="alex")

    summaries: list[dict] = []
    for spec in PPT_GROUPS:
        class_name = spec["class_name"]
        template_name = spec["template"]
        record = find_best_record_for_template(DEFAULT_MANIFEST, template_name)
        template_slug = Path(template_name).stem
        clean_slug = Path(record["source_clean_image"]).stem
        class_en = CLASS_EN.get(class_name, class_name)
        output_root = OUTPUT_BASE / f"{class_name}_{template_slug}_{clean_slug}"
        montage_path = ASSETS / f"ppt_{class_name}_{template_slug}_placement_grid.png"

        print(
            f"=== {class_name} | {template_name} | best {Path(record['image']).name} "
            f"LPIPS {record['realism']['lpips']:.4f} seed {record['agent']['seed']} ==="
        )
        summary = run_placement_sweep(
            record,
            output_root=output_root,
            placement_seeds=DEFAULT_PLACEMENT_SEEDS,
            pipe=pipe,
            scorer=scorer,
        )
        summary["class_name"] = class_name
        summary["ppt_note"] = spec["note"]

        exclude = _exclude_worst_tag(summary["placements"])
        template_defect = PROJECT_ROOT / summary["template"]
        template_mask = PROJECT_ROOT / (
            str(summary["template"])
            .replace("/test/coating_defect/", "/ground_truth/coating_defect/")
            .replace(".jpg", "_mask.png")
        )
        montage_placement_sweep(
            summary["placements"],
            montage_path,
            fixed_seed=summary["fixed_seed"],
            show_header=False,
            clean_image=PROJECT_ROOT / summary["clean_image"],
            template_defect=template_defect,
            template_mask=template_mask if template_mask.is_file() else None,
            exclude_tags=exclude,
        )
        summary["montage"] = str(montage_path)
        summary["excluded_tags"] = exclude
        summaries.append(summary)

    combined_path = OUTPUT_BASE / "ppt_placement_sweeps_summary.json"
    combined_path.write_text(json.dumps({"groups": summaries}, indent=2), encoding="utf-8")
    print(json.dumps({"groups": [s["montage"] for s in summaries]}, indent=2))


if __name__ == "__main__":
    main()
