#!/usr/bin/env python
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from battery_defect_lab.augmentation.perceptual import crop_defect_region
from battery_defect_lab.runtime import PROJECT_ROOT
from build_realism_report_pdf import _letterbox
from eval_realism_report import reconstruct_placed_reference

CELL_W, CELL_H = 260, 260
PAD_FRAC = 0.45
MAX_LPIPS = 0.2

MANIFESTS = {
    "A": PROJECT_ROOT / "data/generated/flux_kontext_augmented_n36x5_realism/manifest.json",
    "B": PROJECT_ROOT / "data/generated/flux_kontext_augmented_n36x5_realismB/manifest.json",
}


def _font(size: int):
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def get_padded_donor_crop(record: dict) -> np.ndarray | None:
    placement = record["placement"]
    defect_path = PROJECT_ROOT / placement.get("source_template_defect")
    mask_path = PROJECT_ROOT / placement.get("source_template_mask")

    if not (defect_path.is_file() and mask_path.is_file()):
        return None

    defect_img = np.asarray(Image.open(defect_path).convert("RGB"))
    mask_img = np.asarray(Image.open(mask_path).convert("L"))

    coords = cv2.findNonZero(mask_img)
    if coords is None:
        return None
    x, y, w, h = cv2.boundingRect(coords)
    bbox_xywh = [x, y, w, h]

    return crop_defect_region(defect_img, bbox_xywh, pad_frac=PAD_FRAC)


def _lpips(record: dict) -> float | None:
    value = (record.get("realism") or {}).get("lpips")
    return float(value) if value is not None else None


def main():
    rows = []
    header_font = _font(18)
    label_font = _font(14)
    num_cols = 4

    header_h = 40
    header = Image.new("RGB", (CELL_W * num_cols, header_h), (255, 255, 255))
    hd = ImageDraw.Draw(header)
    for i, text in enumerate(
        ["Original Defect", "Generated Variant 1", "Generated Variant 2", "Generated Variant 3"]
    ):
        bbox = hd.textbbox((0, 0), text, font=header_font)
        tw = bbox[2] - bbox[0]
        x = i * CELL_W + (CELL_W - tw) // 2
        hd.text((x, 10), text, fill=(20, 20, 20), font=header_font)
    rows.append(np.asarray(header))

    for approach, manifest_path in MANIFESTS.items():
        records = json.loads(manifest_path.read_text(encoding="utf-8"))
        by_template: dict[str, list[dict]] = defaultdict(list)
        for record in records:
            template = record.get("placement", {}).get("source_template_defect")
            if template and record.get("class_name") == "Pinhole":
                by_template[template].append(record)

        for template, group in sorted(by_template.items(), key=lambda item: Path(item[0]).name):
            group = sorted(group, key=lambda record: record["image"])
            qualifying = [
                (idx, record)
                for idx, record in enumerate(group)
                if _lpips(record) is not None and _lpips(record) <= MAX_LPIPS
            ]
            if len(qualifying) < 2:
                continue

            donor_crop = get_padded_donor_crop(group[0])
            if donor_crop is None:
                continue

            row_img = Image.new("RGB", (CELL_W * num_cols, CELL_H + 30), (255, 255, 255))
            row_img.paste(_letterbox(donor_crop, w=CELL_W, h=CELL_H), (0, 30))

            rd = ImageDraw.Draw(row_img)
            rd.text(
                (10, 5),
                f"Approach {approach}: {Path(template).name} ({len(qualifying)} good)",
                fill=(50, 50, 200),
                font=label_font,
            )

            for col, (idx, record) in enumerate(qualifying[:3]):
                generated = np.asarray(
                    Image.open(PROJECT_ROOT / record["image"]).convert("RGB"),
                    dtype=np.uint8,
                )
                recon = reconstruct_placed_reference(record)
                if not recon:
                    continue
                _, bbox = recon
                gen_crop = crop_defect_region(generated, bbox, pad_frac=PAD_FRAC)
                row_img.paste(_letterbox(gen_crop, w=CELL_W, h=CELL_H), ((col + 1) * CELL_W, 30))
                lpips = _lpips(record)
                if lpips is not None:
                    rd.text(
                        ((col + 1) * CELL_W + 10, 5),
                        f"LPIPS: {lpips:.3f}",
                        fill=(100, 100, 100),
                        font=label_font,
                    )

            rows.append(np.asarray(row_img))
            sep = Image.new("RGB", (CELL_W * num_cols, 10), (240, 240, 240))
            rows.append(np.asarray(sep))

    montage = np.vstack(rows[:-1])
    out_path = (
        PROJECT_ROOT
        / "reports/augmentation/realism_beforeafter/realism_report_zh_assets/pinhole_lpips020_preview.png"
    )
    Image.fromarray(montage).save(out_path)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
