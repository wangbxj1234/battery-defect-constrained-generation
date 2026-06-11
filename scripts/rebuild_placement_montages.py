#!/usr/bin/env python
"""Rebuild placement-sweep montages from saved summaries (no re-generation)."""
from __future__ import annotations

import json
from pathlib import Path

from battery_defect_lab.runtime import PROJECT_ROOT

from replay_fixed_seed_placement_sweep import montage_placement_sweep

ASSETS = PROJECT_ROOT / "reports/augmentation/realism_beforeafter/realism_report_zh_assets"

CLASS_EN = {
    "Surface_Crack": "Surface Crack",
    "Pinhole": "Pinhole",
    "unclassified": "Unclassified Defect",
}


def _formal_header(summary: dict) -> tuple[str, str]:
    class_name = summary.get("class_name")
    class_en = CLASS_EN.get(class_name, class_name or "Defect")
    seed = summary["fixed_seed"]
    title = f"Battery Coating Defect Augmentation: {class_en} Mask Placement Study"
    subtitle = (
        f"Fixed prompt & seed {seed} | same template & clean coating | "
        f"mask position/rotation only; top: mask overlay, bottom: generated"
    )
    return title, subtitle


def _rebuild_summary(
    summary: dict,
    montage_path: Path,
    *,
    title: str | None = None,
    subtitle: str | None = None,
    show_header: bool = True,
    exclude_tags: list[str] | None = None,
) -> None:
    default_title, default_subtitle = _formal_header(summary)
    clean_image = PROJECT_ROOT / summary["clean_image"]
    template_defect = PROJECT_ROOT / summary["template"]
    template_mask = PROJECT_ROOT / (
        str(summary["template"])
        .replace("/test/coating_defect/", "/ground_truth/coating_defect/")
        .replace(".jpg", "_mask.png")
    )
    if not template_mask.is_file():
        template_mask = None
    montage_placement_sweep(
        summary["placements"],
        montage_path,
        fixed_seed=summary["fixed_seed"],
        title=title or default_title,
        subtitle=subtitle or default_subtitle,
        show_header=show_header,
        clean_image=clean_image,
        template_defect=template_defect,
        template_mask=template_mask,
        exclude_tags=exclude_tags,
    )
    print("wrote", montage_path)


def _rebuild(
    summary_path: Path,
    montage_path: Path,
    *,
    title: str | None = None,
    subtitle: str | None = None,
    show_header: bool = True,
    exclude_tags: list[str] | None = None,
) -> None:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    _rebuild_summary(
        summary,
        montage_path,
        title=title,
        subtitle=subtitle,
        show_header=show_header,
        exclude_tags=exclude_tags,
    )


def main() -> None:
    ppt_summary = PROJECT_ROOT / "data/generated/fixed_seed_placement_sweeps_ppt/ppt_placement_sweeps_summary.json"
    jobs: list[dict] = [
        {
            "summary": PROJECT_ROOT / "data/generated/fixed_seed_placement_sweep_2085_1475/summary.json",
            "out": ASSETS / "ppt_Surface_Crack_image_2085_placement_grid.png",
            "show_header": False,
            "exclude_tags": ["pseed_202"],
        },
        {
            "summary": PROJECT_ROOT / "data/generated/fixed_seed_placement_sweep_2085_1475/summary.json",
            "out": ASSETS / "replay_2085_fixed_seed_placements.png",
            "title": "Battery Coating Defect Augmentation: Surface Crack Mask Placement Study",
            "subtitle": (
                "Fixed prompt & seed 8071 | same template & clean coating | "
                "mask position/rotation only; top: mask overlay, bottom: generated"
            ),
            "exclude_tags": ["pseed_202"],
        },
    ]
    if ppt_summary.is_file():
        ppt_data = json.loads(ppt_summary.read_text(encoding="utf-8"))
        for group in ppt_data["groups"]:
            template_slug = Path(group["template_name"]).stem
            jobs.append(
                {
                    "summary": ppt_summary,
                    "group": group,
                    "out": ASSETS / f"ppt_{group['class_name']}_{template_slug}_placement_grid.png",
                    "show_header": False,
                    "exclude_tags": group.get("excluded_tags"),
                }
            )

    hero_summary = PROJECT_ROOT / "data/generated/fixed_seed_placement_sweeps/all_hero_groups_summary.json"
    hero_base = PROJECT_ROOT / "data/generated/fixed_seed_placement_sweeps"
    if hero_summary.is_file():
        data = json.loads(hero_summary.read_text(encoding="utf-8"))
        for group in data["groups"]:
            template = Path(group["template_name"]).stem
            clean = Path(group["clean_name"]).stem
            class_name = group.get("class_name", "group")
            jobs.append(
                {
                    "summary": hero_base / f"{class_name}_{template}_{clean}" / "summary.json",
                    "out": ASSETS / f"replay_{template}_{clean}_fixed_seed_placements.png",
                    "exclude_tags": None,
                }
            )

    for job in jobs:
        if "group" in job:
            _rebuild_summary(
                job["group"],
                job["out"],
                show_header=job.get("show_header", True),
                exclude_tags=job.get("exclude_tags"),
            )
            continue
        if not job["summary"].is_file():
            print("skip missing", job["summary"])
            continue
        _rebuild(
            job["summary"],
            job["out"],
            title=job.get("title"),
            subtitle=job.get("subtitle"),
            show_header=job.get("show_header", True),
            exclude_tags=job.get("exclude_tags"),
        )


if __name__ == "__main__":
    main()
