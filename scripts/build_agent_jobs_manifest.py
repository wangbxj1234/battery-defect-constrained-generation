#!/usr/bin/env python
"""Build a replay-compatible manifest of (normal, reference, mask) jobs.

Reuses the exact sampling logic from ``run_flux_kontext_reference_inpaint._build_jobs``
so a larger agent run can be sharded across parallel workers via ``--sample-indices``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from run_flux_kontext_reference_inpaint import _build_jobs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--normal-root", type=Path, default=Path("data/processed/coatingvision_mvtec/train/good"))
    parser.add_argument("--real-defect-root", type=Path, default=Path("data/processed/coatingvision_mvtec/test/coating_defect"))
    parser.add_argument("--real-mask-root", type=Path, default=Path("data/processed/coatingvision_mvtec/ground_truth/coating_defect"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=48)
    parser.add_argument("--seed", type=int, default=4242)
    parser.add_argument("--min-mask-fraction", type=float, default=0.002)
    parser.add_argument("--max-mask-fraction", type=float, default=0.08)
    args = parser.parse_args()

    job_args = SimpleNamespace(
        replay_manifest=None,
        sample_indices=None,
        normal_root=args.normal_root,
        real_defect_root=args.real_defect_root,
        real_mask_root=args.real_mask_root,
        limit=args.limit,
        seed=args.seed,
        min_mask_fraction=args.min_mask_fraction,
        max_mask_fraction=args.max_mask_fraction,
    )
    jobs = _build_jobs(job_args)
    records = [
        {
            "source_image": str(job["normal_path"]),
            "reference_defect_image": str(job["reference_defect_path"]),
            "reference_mask": str(job["reference_mask_path"]),
            "seed": int(job["seed"]),
        }
        for job in jobs
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"Wrote {len(records)} jobs to {args.output}")


if __name__ == "__main__":
    main()
