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
HEADER_H = 42
ROW_META_H = 26
ROW_GAP = 8

MANIFESTS = {
    "A": PROJECT_ROOT / "data/generated/flux_kontext_augmented_n36x5_realism/manifest.json",
    "B": PROJECT_ROOT / "data/generated/flux_kontext_augmented_n36x5_realismB/manifest.json",
}
EXTRA_MANIFESTS: dict[str, Path] = {}

DISPLAY_NAMES = {
    "Surface_Crack": "Surface Crack",
    "Pinhole": "Pinhole",
    "unclassified": "Unclassified",
}

CUSTOM_SELECTION = {
    "Surface_Crack": ("A", "image_579.jpg", [1, 2, 3]),
    "Pinhole": ("A", "image_1465.jpg", [0, 1, 2]),
    "unclassified": ("A", "image_2168.jpg", [0, 1, 2]),
}


def _font(size: int, bold: bool = False):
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


def _load_records(approach: str) -> list[dict]:
    return json.loads(MANIFESTS[approach].read_text(encoding="utf-8"))


def _group_by_template(records: list[dict], class_name: str) -> dict[str, list[dict]]:
    by_template: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        if record.get("class_name") != class_name:
            continue
        template = record.get("placement", {}).get("source_template_defect")
        if template:
            by_template[template].append(record)
    return by_template


def _records_for_class(class_name: str, records_by_approach: dict[str, list[dict]]) -> list[dict]:
    records: list[dict] = []
    for approach_records in records_by_approach.values():
        records.extend(approach_records)
    extra_manifest = EXTRA_MANIFESTS.get(class_name)
    if extra_manifest and extra_manifest.is_file():
        records.extend(json.loads(extra_manifest.read_text(encoding="utf-8")))
    return [record for record in records if record.get("class_name") == class_name]


def _auto_pick_indices(group: list[dict], count: int = 3) -> list[int]:
    group = sorted(group, key=lambda record: record["image"])
    qualifying = [
        (idx, record)
        for idx, record in enumerate(group)
        if _lpips(record) is not None and _lpips(record) <= MAX_LPIPS
    ]
    qualifying.sort(key=lambda item: _lpips(item[1]) or 999.0)
    return [idx for idx, _ in qualifying[:count]]


def _resolve_selection(
    class_name: str,
    records_by_approach: dict[str, list[dict]],
) -> tuple[str, list[dict], list[int]] | None:
    min_needed = 3
    if class_name in CUSTOM_SELECTION:
        approach, template_name, indices = CUSTOM_SELECTION[class_name]
        template = f"data/processed/coatingvision_mvtec/test/coating_defect/{template_name}"
        merged = _records_for_class(class_name, records_by_approach)
        group = [record for record in merged if record.get("placement", {}).get("source_template_defect") == template]
        if not group:
            return None
        if indices is None:
            indices = _auto_pick_indices(group, count=3)
        if len(indices) < min_needed:
            return None
        return approach, group, indices

    candidates: list[tuple[float, str, list[dict], list[int]]] = []
    merged = _records_for_class(class_name, records_by_approach)
    by_template = defaultdict(list)
    for record in merged:
        template = record.get("placement", {}).get("source_template_defect")
        if template:
            by_template[template].append(record)

    for approach in MANIFESTS:
        for group in by_template.values():
            indices = _auto_pick_indices(group, count=3)
            if len(indices) < 3:
                continue
            group = sorted(group, key=lambda record: record["image"])
            mean_lpips = sum(_lpips(group[idx]) or 999.0 for idx in indices) / 3.0
            candidates.append((mean_lpips, approach, group, indices))

    if not candidates:
        return None

    _, approach, group, indices = min(candidates, key=lambda item: item[0])
    return approach, group, indices


def _draw_centered_text(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], text: str, font, fill):
    x0, y0, x1, y1 = box
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    x = x0 + (x1 - x0 - tw) // 2
    y = y0 + (y1 - y0 - th) // 2
    draw.text((x, y), text, fill=fill, font=font)


def main():
    records_by_approach = {key: _load_records(key) for key in MANIFESTS}
    target_classes = ["Surface_Crack", "Pinhole", "unclassified"]

    selected_groups: list[tuple[str, list[dict], list[int]]] = []
    for class_name in target_classes:
        resolved = _resolve_selection(class_name, records_by_approach)
        if resolved is None:
            print(f"Skipping {class_name}: fewer than 3 variants with LPIPS <= {MAX_LPIPS}")
            continue
        _, group, indices = resolved
        selected_groups.append((class_name, group, indices))

    num_cols = 4
    width = CELL_W * num_cols

    header_font = _font(18, bold=True)
    type_font = _font(15, bold=True)
    lpips_font = _font(13)

    rows = []

    header = Image.new("RGB", (width, HEADER_H), (255, 255, 255))
    hd = ImageDraw.Draw(header)
    for i, text in enumerate(
        ["Original Defect", "Generated Variant 1", "Generated Variant 2", "Generated Variant 3"]
    ):
        _draw_centered_text(
            hd,
            (i * CELL_W, 0, (i + 1) * CELL_W, HEADER_H),
            text,
            header_font,
            (20, 20, 20),
        )
    rows.append(np.asarray(header))

    for class_name, group, indices in selected_groups:
        group = sorted(group, key=lambda record: record["image"])

        donor_crop = get_padded_donor_crop(group[0])
        if donor_crop is None:
            continue

        row_h = ROW_META_H + CELL_H
        row_img = Image.new("RGB", (width, row_h), (255, 255, 255))
        rd = ImageDraw.Draw(row_img)

        display_name = DISPLAY_NAMES.get(class_name, class_name)
        rd.text((12, 4), f"Type: {display_name}", fill=(45, 75, 200), font=type_font)

        for col in range(3):
            if col >= len(indices):
                continue
            idx = indices[col]
            if idx >= len(group):
                continue
            record = group[idx]
            lpips = _lpips(record)
            if lpips is not None:
                _draw_centered_text(
                    rd,
                    ((col + 1) * CELL_W, 0, (col + 2) * CELL_W, ROW_META_H),
                    f"LPIPS: {lpips:.3f}",
                    lpips_font,
                    (90, 90, 90),
                )

        real_cell = _letterbox(donor_crop, w=CELL_W, h=CELL_H)
        row_img.paste(real_cell, (0, ROW_META_H))

        for col in range(3):
            if col >= len(indices):
                continue
            idx = indices[col]
            if idx >= len(group):
                continue
            record = group[idx]
            generated = np.asarray(
                Image.open(PROJECT_ROOT / record["image"]).convert("RGB"),
                dtype=np.uint8,
            )
            recon = reconstruct_placed_reference(record)
            if not recon:
                continue
            _, bbox = recon
            gen_crop = crop_defect_region(generated, bbox, pad_frac=PAD_FRAC)
            gen_cell = _letterbox(gen_crop, w=CELL_W, h=CELL_H)
            row_img.paste(gen_cell, ((col + 1) * CELL_W, ROW_META_H))

        rows.append(np.asarray(row_img))

        sep = Image.new("RGB", (width, ROW_GAP), (245, 245, 245))
        rows.append(np.asarray(sep))

    montage = np.vstack(rows[:-1])
    out_path = (
        PROJECT_ROOT
        / "reports/augmentation/realism_beforeafter/realism_report_zh_assets/hero_variants_by_type.png"
    )
    Image.fromarray(montage).save(out_path)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
