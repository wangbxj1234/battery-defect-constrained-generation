#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from battery_defect_lab.runtime import PROJECT_ROOT


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a downloadable PDF for FLUX Kontext reference-inpaint results.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/generated/flux_kontext_reference_inpaint_seed5252_n6/manifest.json"),
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=Path("reports/flux_kontext_reference_inpaint/eval_seed5252_n6/metrics.json"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("reports/flux_kontext_reference_inpaint"))
    parser.add_argument("--basename", default="kontext_reference_gallery_zh", help="Output stem for .tex/.pdf assets.")
    parser.add_argument("--prompt-profile", default="", help="Optional label shown in the PDF title section.")
    parser.add_argument("--thumb-width", type=int, default=280)
    args = parser.parse_args()

    manifest_path = _resolve(args.manifest)
    metrics_path = _resolve(args.metrics)
    output_dir = _resolve(args.output_dir)
    records = json.loads(manifest_path.read_text(encoding="utf-8"))
    metrics_payload = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else {}

    assets_dir = output_dir / f"{args.basename}_assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    rows = _export_assets(records, assets_dir, thumb_width=args.thumb_width)

    tex_path = output_dir / f"{args.basename}.tex"
    pdf_path = output_dir / f"{args.basename}.pdf"
    tex_path.write_text(
        _render_tex(rows, metrics_payload, prompt_profile=args.prompt_profile),
        encoding="utf-8",
    )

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

    built = output_dir / f"{args.basename}.pdf"
    if built.is_file() and built != pdf_path:
        built.replace(pdf_path)

    print(json.dumps({"pdf": str(pdf_path), "num_samples": len(rows)}, indent=2))


def _export_assets(records: list[dict], assets_dir: Path, *, thumb_width: int) -> list[dict]:
    rows: list[dict] = []
    for index, record in enumerate(records):
        stem = f"sample_{index:03d}"
        normal_path = _resolve(Path(record["source_image"]))
        reference_path = _resolve(Path(record["reference_defect_image"]))
        mask_path = _resolve(Path(record["mask"]))
        generated_path = _resolve(Path(record["synthetic_image"]))

        normal = _load_rgb(normal_path)
        reference = _load_rgb(reference_path)
        mask = _load_gray(mask_path)
        generated = _load_rgb(generated_path)

        asset_prefix = assets_dir.name
        assets = {
            "normal": f"{asset_prefix}/{stem}_normal.png",
            "mask_overlay": f"{asset_prefix}/{stem}_mask_overlay.png",
            "reference": f"{asset_prefix}/{stem}_reference_defect.png",
            "generated": f"{asset_prefix}/{stem}_generated.png",
        }
        _save_thumb_rgb(assets_dir / f"{stem}_normal.png", normal, thumb_width)
        _save_thumb_rgb(assets_dir / f"{stem}_reference_defect.png", reference, thumb_width)
        _save_thumb_rgb(assets_dir / f"{stem}_generated.png", generated, thumb_width)
        _save_mask_overlay_thumb(assets_dir / f"{stem}_mask_overlay.png", normal, mask, thumb_width)

        metrics = record.get("metrics", {})
        defect_types = record.get("reference_defect_types") or []
        rows.append(
            {
                "index": index,
                "stem": stem,
                "seed": record.get("seed"),
                "normal_id": normal_path.stem,
                "reference_id": reference_path.stem,
                "reference_defect_types": defect_types,
                "assets": assets,
                "outside_mae": metrics.get("outside_mae"),
                "inside_mae": metrics.get("inside_mae"),
                "mask_iou_with_diff": metrics.get("mask_iou_with_diff"),
            }
        )
    return rows


def _render_tex(rows: list[dict], metrics_payload: dict, *, prompt_profile: str = "") -> str:
    summary = metrics_payload if metrics_payload else {}
    num_samples = int(summary.get("num_samples", len(rows)))
    profile_line = (
        rf"\textbf{{Prompt profile}}：\texttt{{{_tex(prompt_profile)}}}。"
        if prompt_profile
        else ""
    )
    body: list[str] = [
        r"\documentclass[11pt,a4paper]{ctexart}",
        r"\usepackage{graphicx}",
        r"\usepackage{geometry}",
        r"\geometry{margin=1.6cm}",
        r"\usepackage{booktabs}",
        r"\usepackage{hyperref}",
        r"\setlength{\parindent}{0pt}",
        r"\title{FLUX Kontext 参考缺陷迁移实验}",
        r"\author{Normal + Reference Defect + Mask $\rightarrow$ 生成缺陷}",
        r"\date{\today}",
        r"\begin{document}",
        r"\maketitle",
        r"\section*{实验范式}",
        r"使用 \texttt{FluxKontextInpaintPipeline}（\texttt{FLUX.1-Kontext-dev}），"
        r"输入为：\textbf{Normal 目标图}、\textbf{真实缺陷参考图}（\texttt{image\_reference}）、"
        r"\textbf{编辑 mask} 与文本 prompt。",
        r"不再使用左右拼图 side-by-side 伪参考方案。",
        profile_line,
        rf"\section*{{汇总指标（{num_samples} 样本）}}",
        rf"Outside SSIM = {summary.get('mean_outside_ssim', 0):.4f}，"
        rf"Mask IoU = {summary.get('mean_mask_iou', 0):.4f}，"
        rf"Inside peak score = {summary.get('mean_inside_peak_score', 0):.4f}。",
        r"\section*{如何阅读每页}",
        r"\begin{itemize}",
        r"\item \textbf{Normal}：待编辑的正常涂层图",
        r"\item \textbf{Mask}：白色区域为 Kontext 允许修改的位置（由参考缺陷 GT mask 对齐并轻微膨胀）",
        r"\item \textbf{Reference}：真实缺陷参考图，作为视觉条件",
        r"\item \textbf{Generated}：Kontext 在 Normal 上生成的缺陷结果",
        r"\item \textbf{核心问题}：Generated 的 mask 内纹理/形态是否接近 Reference？",
        r"\end{itemize}",
        r"\newpage",
    ]

    for row in rows:
        stem = row["stem"]
        assets = row["assets"]
        body.extend(
            [
                rf"\subsection*{{Sample {row['index']:03d} · seed={_tex(str(row['seed']))} · "
                rf"types={_tex('+'.join(row.get('reference_defect_types') or []) or '-')} · "
                rf"normal={_tex(row['normal_id'])} · ref={_tex(row['reference_id'])}}}",
                rf"outside\_mae={row['outside_mae']:.3f}, inside\_mae={row['inside_mae']:.3f}, "
                rf"mask\_iou={row['mask_iou_with_diff']:.3f}",
                r"\vspace{4pt}",
                r"\begin{center}",
                r"\begin{tabular}{cccc}",
                rf"\includegraphics[width=0.22\textwidth]{{{assets['normal']}}} &",
                rf"\includegraphics[width=0.22\textwidth]{{{assets['mask_overlay']}}} &",
                rf"\includegraphics[width=0.22\textwidth]{{{assets['reference']}}} &",
                rf"\includegraphics[width=0.22\textwidth]{{{assets['generated']}}} \\",
                r"Normal & Mask overlay & Reference defect & Kontext generated \\",
                r"\end{tabular}",
                r"\end{center}",
                r"\vspace{8pt}",
                r"\hrule",
                r"\vspace{10pt}",
            ]
        )

    body.append(r"\end{document}")
    return "\n".join(body) + "\n"


def _load_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def _load_gray(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.uint8)


def _save_thumb_rgb(path: Path, array: np.ndarray, thumb_width: int) -> None:
    image = Image.fromarray(array, mode="RGB")
    height = max(1, int(image.height * thumb_width / image.width))
    image = image.resize((thumb_width, height), Image.BICUBIC)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def _save_mask_overlay_thumb(path: Path, image: np.ndarray, mask: np.ndarray, thumb_width: int) -> None:
    rgb = image.copy()
    overlay = rgb.copy()
    active = mask > 0
    overlay[active, 0] = np.minimum(255, overlay[active, 0] + 80)
    overlay[active, 1] = np.maximum(0, overlay[active, 1] - 40)
    blended = (0.65 * rgb + 0.35 * overlay).astype(np.uint8)
    _save_thumb_rgb(path, blended, thumb_width)


def _tex(text: str) -> str:
    return (
        text.replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("#", r"\#")
    )


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


if __name__ == "__main__":
    main()
