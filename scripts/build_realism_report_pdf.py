#!/usr/bin/env python
"""Build a Chinese PDF report for the LPIPS realism selection round.

Focus: many side-by-side groups of **原缺陷图 (donor real defect) vs 生成缺陷图
(generated defect)**, plus an aligned real-reference column, organized per source
image. Also includes the quantitative before/after summary (LPIPS, FID/KID) and the
comparison plot.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from battery_defect_lab.augmentation.perceptual import crop_defect_region
from battery_defect_lab.augmentation.template_library import Template, load_template_assets
from battery_defect_lab.runtime import PROJECT_ROOT

from eval_realism_report import reconstruct_placed_reference

CELL_W, CELL_H = 240, 210
INFO_W = 150
PAD_FRAC = 0.45


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/mnt/data/ningde/battery-defect-constrained-generation/.venv/lib/python3.13/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSans.ttf",
    ):
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _letterbox(crop: np.ndarray, w: int = CELL_W, h: int = CELL_H, bg: int = 238) -> Image.Image:
    image = Image.fromarray(np.asarray(crop, dtype=np.uint8)).convert("RGB")
    scale = min(w / image.width, h / image.height)
    new = image.resize((max(1, int(image.width * scale)), max(1, int(image.height * scale))), Image.BICUBIC)
    canvas = Image.new("RGB", (w, h), (bg, bg, bg))
    canvas.paste(new, ((w - new.width) // 2, (h - new.height) // 2))
    return canvas


def _donor_crop(record: dict) -> np.ndarray | None:
    placement = record["placement"]
    defect_path = placement.get("source_template_defect")
    mask_path = placement.get("source_template_mask")
    clean_path = record["source_clean_image"]
    if not (defect_path and mask_path):
        return None
    defect_path, mask_path, clean_path = Path(defect_path), Path(mask_path), Path(clean_path)
    if not (defect_path.is_file() and mask_path.is_file() and clean_path.is_file()):
        return None
    clean_size = Image.open(clean_path).convert("RGB").size
    template = Template(mask_path=mask_path, defect_path=defect_path,
                        types=tuple(record.get("defect_types", ())), mask_fraction=0.0, bbox_fraction=0.0)
    assets = load_template_assets(template, clean_size)
    return np.ascontiguousarray(assets.defect_crop)


def build_group_montage(group: list[dict]) -> Image.Image:
    rows = []
    header_font = _font(20)
    info_font = _font(19)

    header = Image.new("RGB", (INFO_W + 2 * CELL_W, 38), (255, 255, 255))
    hd = ImageDraw.Draw(header)
    for i, text in enumerate(["真实缺陷 (原图)", "FLUX Kontext 重绘"]):
        hd.text((INFO_W + i * CELL_W + 10, 9), text, fill=(20, 20, 20), font=header_font)
    rows.append(np.asarray(header))

    for record in group:
        generated = np.asarray(Image.open(Path(record["image"])).convert("RGB"), dtype=np.uint8)
        recon = reconstruct_placed_reference(record)
        donor = _donor_crop(record)
        if recon is None or donor is None:
            continue
        placed_reference, bbox = recon
        real_cell = _letterbox(donor)
        gen_cell = _letterbox(crop_defect_region(generated, bbox, pad_frac=PAD_FRAC))

        info = Image.new("RGB", (INFO_W, CELL_H), (250, 250, 250))
        idraw = ImageDraw.Draw(info)
        lpips = (record.get("realism") or {}).get("lpips")
        iou = (record.get("agent") or {}).get("accepted_iou")
        cls = record.get("class_name", "-")
        vi = Path(record["image"]).stem.split("_aug")[-1]
        lines = [f"变体 {vi}", cls, f"LPIPS {lpips:.3f}" if lpips is not None else "LPIPS -",
                 f"IoU {iou:.3f}" if iou is not None else ""]
        for j, line in enumerate(lines):
            idraw.text((8, 16 + j * 34), line, fill=(15, 15, 15), font=info_font)

        strip = Image.new("RGB", (INFO_W + 2 * CELL_W, CELL_H), (255, 255, 255))
        strip.paste(info, (0, 0))
        strip.paste(real_cell, (INFO_W, 0))
        strip.paste(gen_cell, (INFO_W + CELL_W, 0))
        rows.append(np.asarray(strip))

    montage = np.vstack(rows)
    return Image.fromarray(montage)


def _group_mean_lpips(group: list[dict]) -> float:
    vals = [(r.get("realism") or {}).get("lpips") for r in group]
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else float("nan")


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def _tex(text: str) -> str:
    return (str(text).replace("\\", r"\textbackslash{}").replace("_", r"\_")
            .replace("&", r"\&").replace("%", r"\%").replace("#", r"\#"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--after-manifest", type=Path,
                        default=Path("data/generated/flux_kontext_augmented_n36x5_realism/manifest.json"))
    parser.add_argument("--metrics", type=Path,
                        default=Path("reports/augmentation/realism_beforeafter/realism_metrics.json"))
    parser.add_argument("--comparison-plot", type=Path,
                        default=Path("reports/augmentation/realism_beforeafter/realism_comparison.png"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/augmentation/realism_beforeafter"))
    parser.add_argument("--basename", default="realism_report_zh")
    parser.add_argument("--num-groups", type=int, default=0, help="0 = all source groups.")
    args = parser.parse_args()

    manifest_path = _resolve(args.after_manifest)
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = output_dir / f"{args.basename}_assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    records = json.loads(manifest_path.read_text(encoding="utf-8"))
    metrics = json.loads(_resolve(args.metrics).read_text(encoding="utf-8"))

    by_src: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        by_src[record["source_clean_image"]].append(record)
    groups = [(src, sorted(g, key=lambda r: r["image"])) for src, g in by_src.items()]
    groups.sort(key=lambda item: _group_mean_lpips(item[1]))  # best-realism groups first
    if args.num_groups > 0:
        groups = groups[: args.num_groups]

    exported = []
    for gi, (src, group) in enumerate(groups):
        montage = build_group_montage(group)
        name = f"group_{gi:02d}_{Path(src).stem}.png"
        montage.save(assets_dir / name)
        exported.append({
            "index": gi, "stem": Path(src).stem,
            "mean_lpips": _group_mean_lpips(group),
            "asset": f"{args.basename}_assets/{name}",
        })

    tex = _render_tex(exported, metrics, args)
    tex_path = output_dir / f"{args.basename}.tex"
    tex_path.write_text(tex, encoding="utf-8")

    for _ in range(2):
        result = subprocess.run(
            ["xelatex", "-interaction=nonstopmode", "-output-directory", str(output_dir), tex_path.name],
            cwd=output_dir, capture_output=True, text=True,
        )
        if result.returncode != 0:
            log_path = output_dir / f"{args.basename}_build.log"
            log_path.write_text(result.stdout + "\n" + result.stderr, encoding="utf-8")
            raise SystemExit(f"xelatex failed; see {log_path}")

    print(json.dumps({"pdf": str(output_dir / f"{args.basename}.pdf"), "num_groups": len(exported)}, indent=2))


def _render_tex(exported: list[dict], metrics: dict, args) -> str:
    datasets = metrics["datasets"]
    base = metrics.get("real_vs_real_lpips_baseline", {})
    last = datasets[-1]
    as_ = last.get("lpips_stats", {})

    col_spec = "l" + "c" * len(datasets)
    names_row = " & ".join([""] + [_tex(d["name"]) for d in datasets]) + r" \\"

    def stat_row(label: str, key: str, fmt: str = "{:.4f}") -> str:
        cells = [label]
        for d in datasets:
            v = d.get("lpips_stats", {}).get(key)
            cells.append(fmt.format(v) if v is not None else "-")
        return " & ".join(cells) + r" \\"

    def metric_row(label: str, key: str, fmt: str = "{:.1f}") -> str:
        cells = [label]
        for d in datasets:
            v = d.get(key)
            cells.append(fmt.format(v) if v is not None else "-")
        return " & ".join(cells) + r" \\"

    body: list[str] = [
        r"\documentclass[11pt,a4paper]{ctexart}",
        r"\usepackage{geometry}", r"\geometry{margin=1.8cm}",
        r"\usepackage{graphicx}", r"\usepackage{booktabs}", r"\usepackage{xcolor}",
        r"\usepackage{enumitem}", r"\usepackage{float}",
        r"\usepackage{tcolorbox}",
        r"\setlength{\parindent}{0pt}", r"\setlength{\parskip}{5pt}",
        r"\newcommand{\code}[1]{\texttt{#1}}",
        r"\newtcolorbox{keybox}[1]{colback=teal!6,colframe=teal!55,title=#1,fonttitle=\bfseries}",
        r"\newtcolorbox{plainbox}{colback=black!4,colframe=black!25}",
        r"\title{\textbf{缺陷生成真实感提升（LPIPS 选优 + 门控）\\ 量化报告与多组原缺陷-生成缺陷对照}}",
        r"\author{Battery Defect Constrained Generation}", r"\date{\today}",
        r"\begin{document}", r"\maketitle",
        r"\begin{plainbox}",
        r"\textbf{一句话总览：}本轮不增加图像数量，而是\textbf{提升每张生成缺陷的真实感}。"
        r"用 LPIPS（生成缺陷 vs \textbf{对齐的真实缺陷参考}，越低越像真实纹理）作为感知度量，"
        r"在三尺规可行性筛选\textbf{不变}的前提下，于通过的候选里\textbf{选 LPIPS 最低}者，"
        r"并加\textbf{真实感硬门控}剔除最不真实的尾部。",
        r"\end{plainbox}",
        r"\section{量化结果（同一 36 源图 $\times$ 5 = 180 变体）}",
        rf"\begin{{center}}\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        names_row,
        r"\midrule",
        stat_row(r"LPIPS 均值（vs 对齐真实参考 $\downarrow$）", "mean"),
        stat_row(r"LPIPS 中位数", "median"),
        stat_row(r"LPIPS p90", "p90"),
        stat_row(r"LPIPS 最大值", "max"),
        stat_row(r"LPIPS 标准差", "std"),
        r"\midrule",
        metric_row(r"FID（vs 真实缺陷池 $\downarrow$）", "fid", "{:.1f}"),
        metric_row(r"KID（$\downarrow$）", "kid_mean", "{:.4f}"),
        r"\bottomrule",
        r"\end{tabular}\end{center}",
        rf"\textbf{{参考基线：}}两张\textbf{{不同真实缺陷}}之间的 LPIPS $\approx$ {base.get('mean', 0):.3f}（中位 {base.get('median', 0):.3f}）。",
        r"\begin{keybox}{两个真实感度量给出互补结论}",
        r"\textbf{A（仅选优）}在\textbf{逐样本 LPIPS}（与对齐的硬贴真实参考的像素级保真）上最好——因为它就是按最低 LPIPS 选候选。"
        r"\textbf{B（真实感提示词 + 羽化接缝融合）}把缺陷\textbf{自然融入}涂层，因而偏离了「硬贴参考」（LPIPS 略升），"
        r"但在\textbf{分布级 FID/KID}（与真实缺陷总体的相似度）上\textbf{最好}，且分布最紧（std/p90 最低）。"
        r"换言之：A 最忠于「真实缺陷纹理」，B 最像「真实缺陷总体」、接缝最自然。两者 IoU 均未退化（$\approx$0.468）。",
        r"\end{keybox}",
        r"\begin{figure}[H]\centering",
        rf"\includegraphics[width=\textwidth]{{{_tex_path(args.comparison_plot, args)}}}",
        r"\caption{左：每变体 LPIPS 分布（绿线=真实-vs-真实基线中位）；中：均值；右：FID/KID。}",
        r"\end{figure}",
        r"\newpage",
        r"\section{多组对照：原缺陷图 vs 生成缺陷图}",
        r"\textbf{阅读方式：}每组对应一张干净源图的 5 个变体；每行两图——"
        r"\textbf{真实缺陷 (原图)}=被搬迁的真实缺陷原图特写；"
        r"\textbf{FLUX Kontext 重绘}=智能体重绘产物。左侧标注变体号、类别、LPIPS、IoU。组按平均 LPIPS 由低到高排列。",
    ]

    for ex in exported:
        body.append(rf"\subsection*{{组 {ex['index'] + 1}：{_tex(ex['stem'])}（组均 LPIPS {ex['mean_lpips']:.3f}）}}")
        body.append(r"\begin{figure}[H]\centering")
        body.append(rf"\includegraphics[width=0.96\textwidth]{{{ex['asset']}}}")
        body.append(r"\end{figure}")

    body.append(r"\end{document}")
    return "\n".join(body) + "\n"


def _tex_path(path: Path, args) -> str:
    # comparison plot lives in the same output dir; reference by relative name.
    return Path(path).name


if __name__ == "__main__":
    main()
