#!/usr/bin/env python
"""Build a PDF catalog of every template group with >=3 variants at LPIPS <= 0.2."""
from __future__ import annotations

import json
import subprocess
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from battery_defect_lab.augmentation.perceptual import crop_defect_region
from battery_defect_lab.runtime import PROJECT_ROOT
from build_realism_report_pdf import _letterbox
from eval_realism_report import reconstruct_placed_reference

CELL_W, CELL_H = 220, 200
PAD_FRAC = 0.45
MAX_LPIPS = 0.2
HEADER_H = 36
ROW_META_H = 24
ROW_GAP = 6
GROUPS_PER_PAGE = 4

MANIFESTS = {
    "A": PROJECT_ROOT / "data/generated/flux_kontext_augmented_n36x5_realism/manifest.json",
    "B": PROJECT_ROOT / "data/generated/flux_kontext_augmented_n36x5_realismB/manifest.json",
}

OUTPUT_DIR = PROJECT_ROOT / "reports/augmentation/realism_beforeafter"
ASSETS_DIR = OUTPUT_DIR / "hero_group_catalog_zh_assets"
BASENAME = "hero_group_catalog_zh"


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
    return crop_defect_region(defect_img, [x, y, w, h], pad_frac=PAD_FRAC)


def _lpips(record: dict) -> float | None:
    value = (record.get("realism") or {}).get("lpips")
    return float(value) if value is not None else None


def _draw_centered_text(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], text: str, font, fill):
    x0, y0, x1, y1 = box
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    x = x0 + (x1 - x0 - tw) // 2
    y = y0 + (y1 - y0 - th) // 2
    draw.text((x, y), text, fill=fill, font=font)


def _collect_groups() -> list[dict]:
    groups: list[dict] = []
    for approach, manifest_path in MANIFESTS.items():
        records = json.loads(manifest_path.read_text(encoding="utf-8"))
        by_key: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for record in records:
            class_name = record.get("class_name")
            template = record.get("placement", {}).get("source_template_defect")
            if class_name and template:
                by_key[(class_name, template)].append(record)

        for (class_name, template), raw_group in by_key.items():
            raw_group = sorted(raw_group, key=lambda record: record["image"])
            qualifying = [
                (idx, record)
                for idx, record in enumerate(raw_group)
                if _lpips(record) is not None and _lpips(record) <= MAX_LPIPS
            ]
            if len(qualifying) < 3:
                continue
            qualifying.sort(key=lambda item: _lpips(item[1]) or 999.0)
            picked = qualifying[:3]
            mean_lpips = sum(_lpips(record) or 0.0 for _, record in picked) / 3.0
            groups.append(
                {
                    "approach": approach,
                    "class_name": class_name,
                    "template": template,
                    "template_name": Path(template).name,
                    "group": raw_group,
                    "indices": [idx for idx, _ in picked],
                    "mean_lpips": mean_lpips,
                }
            )

    groups.sort(key=lambda item: (item["class_name"], item["mean_lpips"], item["approach"], item["template_name"]))
    return groups


def _build_group_row(group_info: dict) -> Image.Image:
    num_cols = 4
    width = CELL_W * num_cols
    row_h = ROW_META_H + CELL_H

    header_font = _font(15, bold=True)
    meta_font = _font(12, bold=True)
    lpips_font = _font(11)

    row_img = Image.new("RGB", (width, row_h), (255, 255, 255))
    draw = ImageDraw.Draw(row_img)

    title = (
        f"Approach {group_info['approach']} | {group_info['class_name']} | "
        f"{group_info['template_name']} | mean LPIPS {group_info['mean_lpips']:.3f}"
    )
    draw.text((8, 3), title, fill=(35, 60, 170), font=meta_font)

    group = group_info["group"]
    donor_crop = get_padded_donor_crop(group[0])
    if donor_crop is None:
        return row_img

    row_img.paste(_letterbox(donor_crop, w=CELL_W, h=CELL_H), (0, ROW_META_H))

    for col, idx in enumerate(group_info["indices"]):
        record = group[idx]
        lpips = _lpips(record)
        if lpips is not None:
            _draw_centered_text(
                draw,
                ((col + 1) * CELL_W, 0, (col + 2) * CELL_W, ROW_META_H),
                f"V{col + 1} {lpips:.3f}",
                lpips_font,
                (90, 90, 90),
            )

        generated = np.asarray(Image.open(PROJECT_ROOT / record["image"]).convert("RGB"), dtype=np.uint8)
        recon = reconstruct_placed_reference(record)
        if not recon:
            continue
        _, bbox = recon
        gen_crop = crop_defect_region(generated, bbox, pad_frac=PAD_FRAC)
        row_img.paste(_letterbox(gen_crop, w=CELL_W, h=CELL_H), ((col + 1) * CELL_W, ROW_META_H))

    return row_img


def _build_page_image(page_groups: list[dict], page_index: int) -> Image.Image:
    num_cols = 4
    width = CELL_W * num_cols

    header_font = _font(16, bold=True)
    parts: list[np.ndarray] = []

    header = Image.new("RGB", (width, HEADER_H), (255, 255, 255))
    hd = ImageDraw.Draw(header)
    for i, text in enumerate(["Original Defect", "Generated Variant 1", "Generated Variant 2", "Generated Variant 3"]):
        _draw_centered_text(hd, (i * CELL_W, 0, (i + 1) * CELL_W, HEADER_H), text, header_font, (20, 20, 20))
    parts.append(np.asarray(header))

    title = Image.new("RGB", (width, 28), (255, 255, 255))
    td = ImageDraw.Draw(title)
    td.text((8, 6), f"Page {page_index + 1}", fill=(80, 80, 80), font=_font(13))
    parts.append(np.asarray(title))

    for group_info in page_groups:
        parts.append(np.asarray(_build_group_row(group_info)))
        parts.append(np.asarray(Image.new("RGB", (width, ROW_GAP), (245, 245, 245))))

    return Image.fromarray(np.vstack(parts[:-1]))


def _tex_escape(text: str) -> str:
    return (
        text.replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
    )


def _render_tex(pages: list[list[dict]]) -> str:
    lines = [
        r"\documentclass[11pt,a4paper]{ctexart}",
        r"\usepackage{geometry}",
        r"\geometry{margin=1.2cm}",
        r"\usepackage{graphicx}",
        r"\usepackage{enumitem}",
        r"\setlength{\parindent}{0pt}",
        r"\title{\textbf{Hero 候选组全集（LPIPS $\leq$ 0.2，每组 $\geq$3 变体）}}",
        r"\author{Battery Defect Constrained Generation}",
        r"\date{\today}",
        r"\begin{document}",
        r"\maketitle",
        r"\textbf{说明：}本册收录 Approach A（realism）与 Approach B（realismB）中，"
        r"同一缺陷模板可凑出至少 3 张 LPIPS $\leq$ 0.2 变体的全部组别。"
        r"每行左侧为原缺陷，右侧三列为生成变体。请自行勾选最终进入 slides 的 hero 行。",
        r"\begin{itemize}[leftmargin=1.4em]",
        r"\item Surface\_Crack：22（A）+ 对应 B 组",
        r"\item Pinhole：1（A）+ 1（B）",
        r"\item unclassified：16（A）+ 对应 B 组",
        r"\end{itemize}",
        r"\section*{组别索引}",
    ]

    group_no = 1
    for page_index, page_groups in enumerate(pages):
        lines.append(rf"\subsection*{{第 {page_index + 1} 页}}")
        lines.append(r"\begin{itemize}[leftmargin=1.4em]")
        for group_info in page_groups:
            lines.append(
                rf"\item 组 {group_no}: Approach {group_info['approach']}, "
                rf"{_tex_escape(group_info['class_name'])}, {_tex_escape(group_info['template_name'])}, "
                rf"mean LPIPS {group_info['mean_lpips']:.3f}"
            )
            group_no += 1
        lines.append(r"\end{itemize}")

    lines.append(r"\section*{对照图}")
    for page_index, _ in enumerate(pages):
        asset = f"{BASENAME}_assets/page_{page_index:02d}.png"
        lines.append(rf"\begin{{figure}}[p]")
        lines.append(rf"\centering\includegraphics[width=\textwidth]{{{asset}}}")
        lines.append(rf"\end{{figure}}")
        if page_index + 1 < len(pages):
            lines.append(r"\newpage")

    lines.extend([r"\end{document}"])
    return "\n".join(lines) + "\n"


def main() -> None:
    groups = _collect_groups()
    if not groups:
        raise SystemExit("No qualifying groups found.")

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    pages = [groups[i : i + GROUPS_PER_PAGE] for i in range(0, len(groups), GROUPS_PER_PAGE)]

    for page_index, page_groups in enumerate(pages):
        page_img = _build_page_image(page_groups, page_index)
        page_img.save(ASSETS_DIR / f"page_{page_index:02d}.png")

    tex_path = OUTPUT_DIR / f"{BASENAME}.tex"
    tex_path.write_text(_render_tex(pages), encoding="utf-8")

    for _ in range(2):
        result = subprocess.run(
            ["xelatex", "-interaction=nonstopmode", "-output-directory", str(OUTPUT_DIR), tex_path.name],
            cwd=OUTPUT_DIR,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            log_path = OUTPUT_DIR / f"{BASENAME}_build.log"
            log_path.write_text(result.stdout + "\n" + result.stderr, encoding="utf-8")
            raise SystemExit(f"xelatex failed; see {log_path}")

    manifest_path = OUTPUT_DIR / f"{BASENAME}_groups.json"
    manifest_path.write_text(
        json.dumps(
            [
                {
                    "group_id": idx + 1,
                    "approach": g["approach"],
                    "class_name": g["class_name"],
                    "template": g["template_name"],
                    "mean_lpips": round(g["mean_lpips"], 6),
                    "indices": g["indices"],
                    "variant_lpips": [
                        round(_lpips(g["group"][i]) or 0.0, 6) for i in g["indices"]
                    ],
                }
                for idx, g in enumerate(groups)
            ],
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "pdf": str(OUTPUT_DIR / f"{BASENAME}.pdf"),
                "num_groups": len(groups),
                "num_pages": len(pages),
                "manifest": str(manifest_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
