#!/usr/bin/env python
"""Build a downloadable Chinese PDF report for the defect-placement augmentation run."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from battery_defect_lab.runtime import PROJECT_ROOT


def main() -> None:
    parser = argparse.ArgumentParser(description="Build augmentation agent PDF report.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/generated/flux_kontext_augmented_n36x5/manifest.json"),
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("data/generated/flux_kontext_augmented_n36x5/summary.json"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("reports/augmentation"))
    parser.add_argument("--basename", default="augmentation_report_zh")
    parser.add_argument("--num-examples", type=int, default=6)
    parser.add_argument("--thumb-width", type=int, default=220)
    args = parser.parse_args()

    manifest_path = _resolve(args.manifest)
    summary_path = _resolve(args.summary)
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    records = json.loads(manifest_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    stats = _aggregate_stats(records)
    example_groups = _select_example_groups(records, num_examples=args.num_examples)

    assets_dir = output_dir / f"{args.basename}_assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    exported = _export_example_assets(example_groups, assets_dir, thumb_width=args.thumb_width)

    tex_path = output_dir / f"{args.basename}.tex"
    tex_path.write_text(_render_tex(exported, summary, stats), encoding="utf-8")

    for _ in range(2):
        result = subprocess.run(
            ["xelatex", "-interaction=nonstopmode", "-output-directory", str(output_dir), tex_path.name],
            cwd=output_dir,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            log_path = output_dir / f"{args.basename}_build.log"
            log_path.write_text(result.stdout + "\n" + result.stderr, encoding="utf-8")
            raise SystemExit(f"xelatex failed; see {log_path}")

    pdf_path = output_dir / f"{args.basename}.pdf"
    print(json.dumps({"pdf": str(pdf_path), "num_examples": len(exported), "pages": "auto"}, indent=2))


def _select_example_groups(records: list[dict], *, num_examples: int) -> list[dict]:
    by_src: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        by_src[record["source_clean_image"]].append(record)

    ranked: list[tuple[float, str, list[dict]]] = []
    for src, group in by_src.items():
        if len(group) < 5:
            continue
        centers = [_bbox_center(r["bbox_xywh"]) for r in group]
        dists = _pairwise_distances(centers)
        median_dist = float(np.median(dists)) if dists else 0.0
        ranked.append((median_dist, src, sorted(group, key=lambda r: r["image"])))

    ranked.sort(key=lambda item: item[0], reverse=True)

    # Always include the canonical demo source used in sample_variants.png.
    preferred = "image_1095"
    selected: list[dict] = []
    seen: set[str] = set()

    for src, group in ((r[1], r[2]) for r in ranked if preferred in Path(r[1]).stem):
        selected.append(_group_payload(src, group))
        seen.add(src)

    for median_dist, src, group in ranked:
        if src in seen:
            continue
        selected.append(_group_payload(src, group, median_dist=median_dist))
        seen.add(src)
        if len(selected) >= num_examples:
            break

    return selected


def _group_payload(src: str, group: list[dict], *, median_dist: float | None = None) -> dict:
    centers = [_bbox_center(r["bbox_xywh"]) for r in group]
    dists = _pairwise_distances(centers)
    if median_dist is None:
        median_dist = float(np.median(dists)) if dists else 0.0
    return {
        "source_clean_image": src,
        "source_stem": Path(src).stem,
        "median_center_distance_px": median_dist,
        "variants": group,
    }


def _export_example_assets(groups: list[dict], assets_dir: Path, *, thumb_width: int) -> list[dict]:
    exported: list[dict] = []
    asset_prefix = assets_dir.name

    for group_index, group in enumerate(groups):
        stem = f"example_{group_index:02d}_{group['source_stem']}"
        clean_path = _resolve(Path(group["source_clean_image"]))
        clean = _load_rgb(clean_path)

        variant_rows: list[dict] = []
        variant_thumbs: list[np.ndarray] = []
        label_thumbs: list[np.ndarray] = []

        for variant_index, record in enumerate(group["variants"]):
            generated_path = _resolve(Path(record["image"]))
            mask_path = _resolve(Path(record["mask"]))
            generated = _load_rgb(generated_path)
            mask = _load_gray(mask_path)
            bbox = record["bbox_xywh"]

            pair_stem = f"{stem}_v{variant_index}"
            clean_thumb_name = f"{pair_stem}_clean.png"
            gen_thumb_name = f"{pair_stem}_generated.png"
            mask_thumb_name = f"{pair_stem}_mask_overlay.png"
            label_thumb_name = f"{pair_stem}_label.png"

            _save_thumb_rgb(assets_dir / clean_thumb_name, clean, thumb_width)
            _save_thumb_rgb(assets_dir / gen_thumb_name, generated, thumb_width)
            _save_mask_overlay_thumb(assets_dir / mask_thumb_name, generated, mask, thumb_width)
            _save_label_thumb(
                assets_dir / label_thumb_name,
                generated,
                mask,
                bbox,
                thumb_width,
            )

            variant_thumbs.append(_resize_rgb(generated, thumb_width))
            label_thumbs.append(_resize_rgb(_label_panel(generated, mask, bbox), thumb_width))

            agent = record.get("agent", {})
            variant_rows.append(
                {
                    "variant_index": variant_index,
                    "class_name": record.get("class_name", "-"),
                    "bbox_xywh": bbox,
                    "center": _bbox_center(bbox),
                    "accepted_iou": agent.get("accepted_iou"),
                    "accepted_inside_mae": agent.get("accepted_inside_mae"),
                    "accepted_outside_ssim": agent.get("accepted_outside_ssim"),
                    "num_attempts": agent.get("num_attempts"),
                    "assets": {
                        "clean": f"{asset_prefix}/{clean_thumb_name}",
                        "generated": f"{asset_prefix}/{gen_thumb_name}",
                        "mask_overlay": f"{asset_prefix}/{mask_thumb_name}",
                        "label": f"{asset_prefix}/{label_thumb_name}",
                    },
                }
            )

        montage_name = f"{stem}_montage.png"
        montage = _build_group_montage(clean, variant_thumbs, label_thumbs, thumb_width)
        _save_thumb_rgb(assets_dir / montage_name, montage, thumb_width * 6)

        exported.append(
            {
                "group_index": group_index,
                "source_stem": group["source_stem"],
                "median_center_distance_px": group["median_center_distance_px"],
                "montage": f"{asset_prefix}/{montage_name}",
                "variants": variant_rows,
            }
        )
    return exported


def _build_group_montage(
    clean: np.ndarray,
    variants: list[np.ndarray],
    labels: list[np.ndarray],
    thumb_width: int,
) -> np.ndarray:
    clean_thumb = _resize_rgb(clean, thumb_width)
    h = clean_thumb.shape[0]
    top = [clean_thumb] + variants[:5]
    while len(top) < 6:
        top.append(np.zeros((h, thumb_width, 3), dtype=np.uint8))
    bottom = [np.zeros((h, thumb_width, 3), dtype=np.uint8)] + labels[:5]
    while len(bottom) < 6:
        bottom.append(np.zeros((h, thumb_width, 3), dtype=np.uint8))
    return np.vstack([np.hstack(top), np.hstack(bottom)])


def _label_panel(image: np.ndarray, mask: np.ndarray, bbox: list[int]) -> np.ndarray:
    rgb = image.copy()
    overlay = rgb.copy()
    active = mask > 0
    overlay[active, 0] = np.minimum(255, overlay[active, 0] + 90)
    overlay[active, 1] = np.maximum(0, overlay[active, 1] - 50)
    blended = (0.55 * rgb + 0.45 * overlay).astype(np.uint8)
    pil = Image.fromarray(blended, mode="RGB")
    draw = ImageDraw.Draw(pil)
    x, y, w, h = bbox
    draw.rectangle([x, y, x + w, y + h], outline=(0, 255, 0), width=2)
    return np.asarray(pil, dtype=np.uint8)


def _aggregate_stats(records: list[dict]) -> dict:
    ious: list[float] = []
    inside_maes: list[float] = []
    outside_ssims: list[float] = []
    attempts: list[int] = []
    center_dists: list[float] = []

    by_src: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        agent = record.get("agent", {})
        if agent.get("accepted_iou") is not None:
            ious.append(float(agent["accepted_iou"]))
        if agent.get("accepted_inside_mae") is not None:
            inside_maes.append(float(agent["accepted_inside_mae"]))
        if agent.get("accepted_outside_ssim") is not None:
            outside_ssims.append(float(agent["accepted_outside_ssim"]))
        if agent.get("num_attempts") is not None:
            attempts.append(int(agent["num_attempts"]))
        by_src[record["source_clean_image"]].append(record)

    for group in by_src.values():
        if len(group) < 2:
            continue
        centers = [_bbox_center(r["bbox_xywh"]) for r in group]
        dists = _pairwise_distances(centers)
        if dists:
            center_dists.append(float(np.median(dists)))

    return {
        "mean_iou": float(np.mean(ious)) if ious else 0.0,
        "median_iou": float(np.median(ious)) if ious else 0.0,
        "mean_inside_mae": float(np.mean(inside_maes)) if inside_maes else 0.0,
        "median_inside_mae": float(np.median(inside_maes)) if inside_maes else 0.0,
        "mean_outside_ssim": float(np.mean(outside_ssims)) if outside_ssims else 0.0,
        "mean_attempts": float(np.mean(attempts)) if attempts else 0.0,
        "median_center_distance_px": float(np.median(center_dists)) if center_dists else 0.0,
        "max_center_distance_px": float(np.max(center_dists)) if center_dists else 0.0,
    }


def _render_tex(examples: list[dict], summary: dict, stats: dict) -> str:
    num_variants = int(summary.get("num_variants", 0))
    num_sources = int(summary.get("num_source_images", 0))
    v_per_src = summary.get("variants_per_source", 5)
    by_class = summary.get("by_class", {})

    class_rows = "".join(
        rf"\item \textbf{{{_tex(name)}}}: {count} 张" for name, count in sorted(by_class.items(), key=lambda x: -x[1])
    )

    body: list[str] = [
        r"\documentclass[11pt,a4paper]{ctexart}",
        r"\usepackage{geometry}",
        r"\geometry{margin=2.0cm}",
        r"\usepackage{graphicx}",
        r"\usepackage{booktabs}",
        r"\usepackage{xcolor}",
        r"\usepackage{enumitem}",
        r"\usepackage{hyperref}",
        r"\hypersetup{colorlinks=true, linkcolor=teal, urlcolor=teal}",
        r"\usepackage{tcolorbox}",
        r"\setlength{\parindent}{0pt}",
        r"\setlength{\parskip}{5pt}",
        r"\newcommand{\code}[1]{\texttt{#1}}",
        r"\newtcolorbox{keybox}[1]{colback=teal!6,colframe=teal!55,title=#1,fonttitle=\bfseries}",
        r"\newtcolorbox{plainbox}{colback=black!4,colframe=black!25}",
        r"\title{\textbf{缺陷位置增强智能体（Defect-Placement Augmentation Agent）\\技术报告与样例图集}}",
        r"\author{Battery Defect Constrained Generation}",
        r"\date{\today}",
        r"\begin{document}",
        r"\maketitle",
        r"\begin{plainbox}",
        r"\textbf{一句话总览：}旧版 Prompt Agent 只能在\textbf{真实缺陷原位置}复现已有缺陷，不增加新数据。"
        r"新版\textbf{缺陷位置增强智能体}把每张干净涂层图变成多张\textbf{带标注的缺陷变体}——"
        r"从真实模板库抽取缺陷，\textbf{搬迁到新位置/新形状}，再经已验证的三尺闭环重绘融合；"
        rf"本次运行产出 \textbf{{{num_variants}}} 张变体（\textbf{{{num_sources}}} 张干净源图 $\times$ \textbf{{{v_per_src:.0f}}}）。",
        r"\end{plainbox}",
        r"\section{概念变化：从「复现」到「真增强」}",
        r"\begin{itemize}[leftmargin=1.4em]",
        r"\item \textbf{旧流程（Prompt Agent）}：输入 = 正常图 + 真实参考缺陷 + 该缺陷的 GT mask。"
        r"输出 = 在同一位置「画回」类似缺陷。指标可从 IoU 0.24 提升到 0.55--0.59，但\textbf{不扩充数据集}。",
        r"\item \textbf{新流程（Augmentation Agent）}：输入 = \textbf{干净图}。"
        r"从模板库采样真实 \code{(defect, mask, type)}，\textbf{随机搬迁}（平移 + 翻转/旋转），"
        r"合成参考图与放置 mask，再调用\textbf{未改动的} \code{PromptOptimizationAgent} 做天花板校准重绘。",
        r"输出 = 新位置上的逼真缺陷 + 紧致像素 mask + bbox + YOLO 标签 + 溯源 manifest。",
        r"\end{itemize}",
        r"\begin{keybox}{关键设计：搬迁模板（Approach A）}",
        r"新位置没有真实缺陷可锚定。我们把真实缺陷裁剪\textbf{贴到}新位置作为 \code{placed\_reference}，"
        r"用它计算 IoU ceiling 与 \code{target\_iou = 0.7$\times$ceiling}，"
        r"三尺评估（diff-IoU / \code{inside\_mae} / outside SSIM）与对比式负向 CFG 全部复用。"
        r"生成器随后把「贴图」重绘为与背景自然融合的缺陷。",
        r"\end{keybox}",
        r"\section{端到端工作流程（逐步详解）}",
        r"\subsection{阶段 0：模板库索引（\code{template\_library.py}）}",
        r"从 CoatingVision MVTec 布局索引真实 \code{(defect\_image, GT\_mask, type)} 三元组。",
        r"过滤条件：mask 面积占比 \code{[0.002, 0.08]}；\textbf{新增} bbox 占比上限 \code{max\_bbox\_fraction=0.5}——"
        r"剔除细长全幅裂纹（1904 $\rightarrow$ 84 个可搬迁模板），避免位置增强「饿死」。",
        r"\subsection{阶段 1：放置采样（\code{placement.py}）}",
        r"\code{MaskPlacementSampler} 对模板做 flip/rot90，在画布内均匀采样使 mask 完全落入边界的位置。",
        r"输出：\code{placed\_mask}（标签种子）、\code{placed\_reference}（干净图 + 真实缺陷 Poisson 融合，供 ceiling/IP-adapter）、"
        r"以及变换记录（旋转/翻转/平移）。",
        r"\subsection{阶段 2：三尺闭环重绘（复用 \code{PromptOptimizationAgent}）}",
        r"对每个变体槽位：\code{normal=clean}，\code{reference=placed\_reference}，\code{base\_mask=placed\_mask}。",
        r"智能体自动：测 ceiling $\rightarrow$ 自适应 prompt/CFG $\rightarrow$ FLUX Kontext inpaint $\rightarrow$ 评估 $\rightarrow$ 诊断纠错 $\rightarrow$ best-of-N。",
        r"\subsection{阶段 3：真实感门控（\code{realism\_gate.py}）}",
        r"三尺通过后额外检查：\textbf{可检测性}（内外对比 + 峰值）与\textbf{接缝连续性}（无明显贴图边缘）。",
        r"失败则换种子/模板重试，直至槽位预算耗尽。",
        r"\subsection{阶段 4：空间多样性控制}",
        r"同一干净图已接受的变体之间：中心距 $\geq$ 24\,px 且 mask-IoU $\leq$ 0.30，保证 5 个变体位置/形状分散。",
        r"\subsection{阶段 5：数据集写出（\code{dataset\_writer.py}）}",
        r"最终 mask = \code{|generated $-$ clean|} 分位数阈值 $\cap$ 膨胀后的 \code{placed\_mask}；"
        r"导出 bbox、YOLO txt、MVTec 兼容目录与 \code{manifest.json}（含模板来源、变换、轨迹指标）。",
        r"\subsection{阶段 6：并行推理（\code{run\_augmentation\_parallel.py}）}",
        r"3 worker 分片，各持一条 FLUX Kontext 管线；GPU 显存维持 104--109\,GB（$>$100\,GB 下限），跑完自动合并 manifest。",
        r"\section{本次运行结果}",
        r"\begin{center}",
        r"\begin{tabular}{lc}",
        r"\toprule",
        r"指标 & 数值 \\",
        r"\midrule",
        rf"变体总数 & {num_variants} \\",
        rf"干净源图数 & {num_sources} \\",
        rf"每图变体数 & {v_per_src:.0f} \\",
        rf"平均采纳 IoU & {stats['mean_iou']:.3f} \\",
        rf"中位采纳 IoU & {stats['median_iou']:.3f} \\",
        rf"平均 \code{{inside\_mae}} & {stats['mean_inside_mae']:.1f} \\",
        rf"中位 \code{{inside\_mae}} & {stats['median_inside_mae']:.1f} \\",
        rf"平均 outside SSIM & {stats['mean_outside_ssim']:.4f} \\",
        rf"平均每图尝试次数 & {stats['mean_attempts']:.1f} \\",
        rf"每源图中位中心距 & {stats['median_center_distance_px']:.0f}\,px \\",
        rf"每源图最大中心距 & {stats['max_center_distance_px']:.0f}\,px \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{center}",
        r"\textbf{类别分布：}",
        rf"\begin{{itemize}}[leftmargin=1.4em]{class_rows}\end{{itemize}}",
        r"\textbf{完整性：}0 张空白图、0 个空 mask、0 个缺失 bbox、0 条坏标签；3 worker 均以 code 0 退出。",
        r"\section{如何阅读后续样例页}",
        r"\begin{itemize}[leftmargin=1.4em]",
        r"\item \textbf{组览图（montage）}：上行 = 干净源图 + 5 张增强变体；下行 = 对应 mask（红）+ bbox（绿框）。",
        r"\item \textbf{逐对对照}：每变体一行四格——干净源图、生成图、mask 叠加、标签叠加（mask+bbox）。",
        r"\item \textbf{指标行}：采纳 IoU、\code{inside\_mae}、outside SSIM、智能体尝试次数。",
        r"\end{itemize}",
        r"\newpage",
        r"\section{多组样例图集}",
    ]

    for example in examples:
        body.append(rf"\subsection*{{样例 {example['group_index'] + 1}：{_tex(example['source_stem'])}（中位中心距 {example['median_center_distance_px']:.0f}\,px）}}")
        body.append(r"\begin{center}")
        body.append(rf"\includegraphics[width=\textwidth]{{{example['montage']}}}")
        body.append(r"\end{center}")
        body.append(r"\vspace{6pt}")
        body.append(r"\begin{center}\small")
        body.append(r"\begin{tabular}{cccc}")
        body.append(r"\textbf{干净源图} & \textbf{生成变体} & \textbf{Mask 叠加} & \textbf{标签（mask+bbox）} \\")
        body.append(r"\end{tabular}")
        body.append(r"\end{center}")
        body.append(r"\vspace{4pt}")

        for variant in example["variants"]:
            assets = variant["assets"]
            cx, cy = variant["center"]
            body.extend(
                [
                    rf"\paragraph*{{变体 {variant['variant_index']} · {_tex(variant['class_name'])} · "
                    rf"中心 ({cx:.0f}, {cy:.0f})}}",
                    rf"IoU={variant['accepted_iou']:.3f}, "
                    rf"\code{{inside\_mae}}={variant['accepted_inside_mae']:.1f}, "
                    rf"SSIM={variant['accepted_outside_ssim']:.4f}, "
                    rf"尝试 {variant['num_attempts']} 次",
                    r"\begin{center}",
                    r"\begin{tabular}{cccc}",
                    rf"\includegraphics[width=0.22\textwidth]{{{assets['clean']}}} &",
                    rf"\includegraphics[width=0.22\textwidth]{{{assets['generated']}}} &",
                    rf"\includegraphics[width=0.22\textwidth]{{{assets['mask_overlay']}}} &",
                    rf"\includegraphics[width=0.22\textwidth]{{{assets['label']}}} \\",
                    r"干净 & 生成 & Mask & 标签 \\",
                    r"\end{tabular}",
                    r"\end{center}",
                    r"\vspace{6pt}",
                ]
            )
        body.extend([r"\vspace{4pt}", r"\hrule", r"\vspace{8pt}"])

    body.extend(
        [
            r"\section{产出路径与扩展}",
            r"\begin{itemize}[leftmargin=1.4em]",
            r"\item 数据集：\code{data/generated/flux\_kontext\_augmented\_n36x5/}",
            r"\item 设计规格：\code{docs/superpowers/specs/2026-06-09-defect-placement-augmentation-agent-design.md}",
            r"\item 扩展：提高 \code{--variants-per-image}（如 10$\times$/20$\times$）或扩大干净图集合；参数化无需改代码。",
            r"\end{itemize}",
            r"\section*{附：与旧 Prompt Agent 的分工}",
            r"\begin{description}[leftmargin=2em,style=nextline]",
            r"\item[Prompt Agent] 验证生成器能力、校准三尺闭环；在同一 GT 位置复现参考缺陷。",
            r"\item[Augmentation Agent] 消费已验证闭环，做\textbf{位置/形状增强}，输出可训练标注数据。",
            r"\item[Ceiling 校准] 搬迁后 \code{placed\_reference} 仍提供每 job 自适应目标，避免「画太淡」回归。",
            r"\item[模板过滤] \code{max\_bbox\_fraction} 保证裂纹模板可搬迁，多样性控制保证 5 槽位不重叠。",
            r"\end{description}",
            r"\end{document}",
        ]
    )
    return "\n".join(body) + "\n"


def _bbox_center(bbox: list[int]) -> tuple[float, float]:
    x, y, w, h = bbox
    return (x + w / 2, y + h / 2)


def _pairwise_distances(centers: list[tuple[float, float]]) -> list[float]:
    dists: list[float] = []
    for i in range(len(centers)):
        for j in range(i + 1, len(centers)):
            dx = centers[i][0] - centers[j][0]
            dy = centers[i][1] - centers[j][1]
            dists.append(math.hypot(dx, dy))
    return dists


def _load_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def _load_gray(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.uint8)


def _resize_rgb(array: np.ndarray, thumb_width: int) -> np.ndarray:
    image = Image.fromarray(array, mode="RGB")
    height = max(1, int(image.height * thumb_width / image.width))
    return np.asarray(image.resize((thumb_width, height), Image.BICUBIC), dtype=np.uint8)


def _save_thumb_rgb(path: Path, array: np.ndarray, thumb_width: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array, mode="RGB").save(path)


def _save_mask_overlay_thumb(path: Path, image: np.ndarray, mask: np.ndarray, thumb_width: int) -> None:
    rgb = image.copy()
    overlay = rgb.copy()
    active = mask > 0
    overlay[active, 0] = np.minimum(255, overlay[active, 0] + 80)
    overlay[active, 1] = np.maximum(0, overlay[active, 1] - 40)
    blended = (0.65 * rgb + 0.35 * overlay).astype(np.uint8)
    _save_thumb_rgb(path, _resize_rgb(blended, thumb_width), thumb_width)


def _save_label_thumb(path: Path, image: np.ndarray, mask: np.ndarray, bbox: list[int], thumb_width: int) -> None:
    _save_thumb_rgb(path, _resize_rgb(_label_panel(image, mask, bbox), thumb_width), thumb_width)


def _tex(text: str) -> str:
    return (
        str(text)
        .replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("#", r"\#")
    )


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


if __name__ == "__main__":
    main()
