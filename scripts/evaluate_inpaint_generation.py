#!/usr/bin/env python
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import numpy as np
from PIL import Image

from battery_defect_lab.infinity_adapter import load_color_image, load_grayscale_image, pseudo_mask_from_difference
from battery_defect_lab.inpaint_evaluation import (
    build_quality_report,
    evaluate_inpaint_sample,
    fit_detector_from_normals,
    load_manifest_records,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate inpainting-based anomaly generation quality.")
    parser.add_argument("--manifest", type=Path, default=Path("data/generated/inpaint/manifest.json"))
    parser.add_argument("--normal-root", type=Path, default=Path("data/processed/coatingvision_mvtec/train/good"))
    parser.add_argument("--output", type=Path, default=Path("reports/inpaint_baseline"))
    parser.add_argument("--train-limit", type=int, default=36)
    parser.add_argument("--diff-quantile", type=float, default=0.92)
    args = parser.parse_args()

    report = run_evaluation(
        manifest_path=args.manifest,
        normal_root=args.normal_root,
        output_dir=args.output,
        train_limit=args.train_limit,
        diff_quantile=args.diff_quantile,
    )
    print(json.dumps(report.to_dict(), indent=2))


def run_evaluation(
    *,
    manifest_path: Path,
    normal_root: Path,
    output_dir: Path,
    train_limit: int = 36,
    diff_quantile: float = 0.92,
):
    records = load_manifest_records(manifest_path)
    if not records:
        raise ValueError(f"Manifest is empty: {manifest_path}")

    first_generated = load_color_image(Path(records[0]["synthetic_image"]))
    image_size = first_generated.shape[:2]
    detector = fit_detector_from_normals(normal_root, limit=train_limit, image_size=image_size)

    samples = []
    gallery_rows: list[dict] = []
    output_dir.mkdir(parents=True, exist_ok=True)

    for index, record in enumerate(records):
        source_path = Path(record["source_image"])
        mask_path = Path(record["mask"])
        synthetic_path = Path(record["synthetic_image"])
        if not synthetic_path.is_file():
            raise FileNotFoundError(f"Missing synthetic image: {synthetic_path}")

        normal = load_color_image(source_path, size=image_size)
        generated = load_color_image(synthetic_path, size=image_size)
        mask = load_grayscale_image(mask_path, size=image_size)

        sample = evaluate_inpaint_sample(
            normal=normal,
            generated=generated,
            input_mask=mask,
            detector=detector,
            source_image=str(source_path),
            mask_path=str(mask_path),
            synthetic_image=str(synthetic_path),
            defect_type=str(record.get("defect_type", "unknown")),
            backend=str(record.get("backend", "unknown")),
            diff_quantile=diff_quantile,
        )
        samples.append(sample)

        stem = f"sample_{index:03d}"
        normal_gray = load_grayscale_image(source_path, size=image_size)
        generated_gray = load_grayscale_image(synthetic_path, size=image_size)
        heatmap = detector.score(generated_gray)
        pseudo_mask = pseudo_mask_from_difference(generated_gray, normal_gray, quantile=diff_quantile)

        normal_asset = output_dir / f"{stem}_normal.png"
        mask_asset = output_dir / f"{stem}_mask.png"
        generated_asset = output_dir / f"{stem}_generated.png"
        overlay_asset = output_dir / f"{stem}_mask_overlay.png"
        diff_asset = output_dir / f"{stem}_diff_heatmap.png"
        _save_color(normal_asset, normal)
        _save_gray(mask_asset, mask)
        _save_color(generated_asset, generated)
        _save_mask_overlay(overlay_asset, generated_gray, mask)
        _save_heatmap(diff_asset, heatmap)

        gallery_rows.append(
            {
                "index": index,
                "defect_type": sample.defect_type,
                "backend": sample.backend,
                "source_image": str(source_path),
                "synthetic_image": str(synthetic_path),
                "normal_asset": normal_asset.name,
                "mask_overlay_asset": overlay_asset.name,
                "generated_asset": generated_asset.name,
                "diff_asset": diff_asset.name,
                "outside_mae": sample.structure.outside_mae,
                "outside_ssim": sample.structure.outside_ssim,
                "inside_mean_score": sample.detectability.inside_mean_score,
                "mask_iou": sample.alignment.iou,
            }
        )

    report = build_quality_report(samples)
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    gallery_path = output_dir / "gallery.html"
    gallery_path.write_text(_render_gallery(gallery_rows, report), encoding="utf-8")
    summary_path = output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "manifest": str(manifest_path),
                "metrics": str(metrics_path),
                "gallery": str(gallery_path),
                "num_samples": report.num_samples,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return report


def _save_color(path: Path, array: np.ndarray) -> None:
    Image.fromarray(array.astype(np.uint8), mode="RGB").save(path)


def _save_gray(path: Path, array: np.ndarray) -> None:
    Image.fromarray(array.astype(np.uint8), mode="L").save(path)


def _save_heatmap(path: Path, heatmap: np.ndarray) -> None:
    normalized = np.clip(heatmap, 0.0, 1.0)
    rgb = np.stack(
        [
            (normalized * 255).astype(np.uint8),
            np.zeros_like(normalized, dtype=np.uint8),
            ((1.0 - normalized) * 255).astype(np.uint8),
        ],
        axis=2,
    )
    _save_color(path, rgb)


def _save_mask_overlay(path: Path, image: np.ndarray, mask: np.ndarray) -> None:
    rgb = np.stack([image, image, image], axis=2)
    overlay = rgb.copy()
    active = mask > 0
    overlay[active, 0] = np.minimum(255, overlay[active, 0] + 80)
    overlay[active, 1] = np.maximum(0, overlay[active, 1] - 40)
    blended = (0.65 * rgb + 0.35 * overlay).astype(np.uint8)
    _save_color(path, blended)


def _render_gallery(rows: list[dict], report) -> str:
    cards = []
    for row in rows:
        cards.append(
            f"""
            <article class="card">
              <header>
                <h3>Sample {row['index']:03d} · {html.escape(row['defect_type'])} · {html.escape(row['backend'])}</h3>
                <p>outside_mae={row['outside_mae']:.4f}, outside_ssim={row['outside_ssim']:.4f},
                   inside_score={row['inside_mean_score']:.4f}, mask_iou={row['mask_iou']:.4f}</p>
              </header>
              <div class="grid">
                <figure><img src="{html.escape(row['normal_asset'])}" alt="normal"><figcaption>Normal</figcaption></figure>
                <figure><img src="{html.escape(row['mask_overlay_asset'])}" alt="mask"><figcaption>Mask overlay</figcaption></figure>
                <figure><img src="{html.escape(row['generated_asset'])}" alt="generated"><figcaption>Generated</figcaption></figure>
                <figure><img src="{html.escape(row['diff_asset'])}" alt="diff"><figcaption>Diff heatmap</figcaption></figure>
              </div>
            </article>
            """
        )

    summary = (
        f"<p>Samples={report.num_samples}, mean_outside_mae={report.mean_outside_mae:.4f}, "
        f"mean_outside_ssim={report.mean_outside_ssim:.4f}, mean_inside_score={report.mean_inside_mean_score:.4f}, "
        f"mean_mask_iou={report.mean_mask_iou:.4f}</p>"
    )
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Inpaint Anomaly Baseline Gallery</title>
  <style>
    body {{ font-family: sans-serif; margin: 24px; background: #111; color: #eee; }}
    .grid {{ display: grid; grid-template-columns: repeat(4, minmax(160px, 1fr)); gap: 12px; }}
    img {{ width: 100%; border: 1px solid #333; background: #000; }}
    figure {{ margin: 0; }}
    figcaption {{ font-size: 12px; color: #aaa; margin-top: 4px; }}
    .card {{ margin-bottom: 28px; padding-bottom: 20px; border-bottom: 1px solid #333; }}
    h1, h3 {{ margin-top: 0; }}
  </style>
</head>
<body>
  <h1>Inpaint Anomaly Baseline</h1>
  {summary}
  {''.join(cards)}
</body>
</html>
"""


if __name__ == "__main__":
    main()
