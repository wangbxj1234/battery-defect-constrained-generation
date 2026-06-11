#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

from battery_defect_lab.dataset import convert_coatingvision_to_mvtec


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert CoatingVision into an Anomalib Folder/MVTec-style layout.")
    parser.add_argument("--source", type=Path, default=Path("data/raw/coatingvision/extracted/segmentation"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/coatingvision_mvtec"))
    parser.add_argument("--train-good-ratio", type=float, default=0.8)
    args = parser.parse_args()

    manifest = convert_coatingvision_to_mvtec(
        args.source,
        args.output,
        train_good_ratio=args.train_good_ratio,
    )
    print(f"Converted CoatingVision: {manifest}")


if __name__ == "__main__":
    main()
