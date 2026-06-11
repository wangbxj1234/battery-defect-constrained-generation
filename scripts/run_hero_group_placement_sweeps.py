#!/usr/bin/env python
"""Run fixed prompt+seed placement sweeps for all hero defect groups."""
from __future__ import annotations

import json
from pathlib import Path

from battery_defect_lab.augmentation.perceptual import LpipsScorer
from battery_defect_lab.runtime import PROJECT_ROOT

from replay_fixed_seed_placement_sweep import (
    DEFAULT_MANIFEST,
    DEFAULT_PLACEMENT_SEEDS,
    HERO_GROUPS,
    find_best_record_for_template,
    run_placement_sweep,
)
from run_flux_kontext_reference_inpaint import KONTEXT_MODEL_ID, load_kontext_pipeline

ASSETS_DIR = PROJECT_ROOT / "reports/augmentation/realism_beforeafter/realism_report_zh_assets"
OUTPUT_BASE = PROJECT_ROOT / "data/generated/fixed_seed_placement_sweeps"


def main() -> None:
    OUTPUT_BASE.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    pipe = load_kontext_pipeline(KONTEXT_MODEL_ID)
    scorer = LpipsScorer(net="alex")

    all_summaries: list[dict] = []
    for class_name, template_name in HERO_GROUPS.items():
        record = find_best_record_for_template(DEFAULT_MANIFEST, template_name)
        template_slug = Path(template_name).stem
        clean_slug = Path(record["source_clean_image"]).stem
        output_root = OUTPUT_BASE / f"{class_name}_{template_slug}_{clean_slug}"
        montage_path = ASSETS_DIR / f"replay_{template_slug}_{clean_slug}_fixed_seed_placements.png"

        print(f"=== {class_name} | template {template_name} | best {Path(record['image']).name} ===")
        summary = run_placement_sweep(
            record,
            output_root=output_root,
            placement_seeds=DEFAULT_PLACEMENT_SEEDS,
            montage_path=montage_path,
            montage_title=(
                f"{class_name} | fixed seed {record['agent']['seed']} | "
                f"{template_name} on {clean_slug} | vary placement"
            ),
            pipe=pipe,
            scorer=scorer,
        )
        summary["class_name"] = class_name
        all_summaries.append(summary)

    combined = {
        "groups": all_summaries,
        "placement_seeds": DEFAULT_PLACEMENT_SEEDS,
    }
    combined_path = OUTPUT_BASE / "all_hero_groups_summary.json"
    combined_path.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    print(json.dumps(combined, indent=2))


if __name__ == "__main__":
    main()
