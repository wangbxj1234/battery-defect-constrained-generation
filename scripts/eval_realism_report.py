#!/usr/bin/env python
"""Quantitative realism report for defect-placement augmentation datasets.

For each variant in a dataset manifest this:

1. **Reconstructs** the aligned ``placed_reference`` deterministically from the manifest
   (source real defect + mask -> resize to clean size -> tight crop -> recorded
   flip/rot90 transform -> paste at the recorded placement bbox onto the clean image).
2. Computes the per-variant **LPIPS** between the generated defect crop and that aligned
   real-reference crop (lower = the repaint looks more like the real defect texture).
3. Pools the generated defect crops and compares them to the **real defect crop pool**
   with set-level **FID / KID**.

It also estimates a **real-vs-real LPIPS baseline** (random pairs of real defect crops)
for context, then writes ``realism_metrics.json``, a comparison plot, and a side-by-side
before/after montage. Pass ``--dataset name=path`` once per dataset (e.g. before/after).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from battery_defect_lab.augmentation.metrics_fid import (
    InceptionFeatures,
    frechet_distance,
    kernel_inception_distance,
)
from battery_defect_lab.augmentation.perceptual import LpipsScorer, crop_defect_region
from battery_defect_lab.augmentation.placement import _apply_transform
from battery_defect_lab.augmentation.template_library import Template, load_template_assets
from battery_defect_lab.kontext_prompts import DEFAULT_LABELS_CSV
from battery_defect_lab.augmentation.template_library import TemplateLibrary


def reconstruct_placed_reference(record: dict) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
    """Rebuild ``placed_reference`` (clean + real defect pasted at bbox) from a manifest row.

    Mirrors :meth:`MaskPlacementSampler.sample`: load the source defect/mask, resize to the
    clean image size, tight-crop, apply the recorded transform, and paste at the recorded
    placement bbox. Returns ``(placed_reference_rgb, placement_bbox)`` or ``None`` if the
    source assets are missing.
    """
    placement = record["placement"]
    defect_path = placement.get("source_template_defect")
    mask_path = placement.get("source_template_mask")
    clean_path = record["source_clean_image"]
    if not defect_path or not mask_path:
        return None
    defect_path, mask_path, clean_path = Path(defect_path), Path(mask_path), Path(clean_path)
    if not (defect_path.is_file() and mask_path.is_file() and clean_path.is_file()):
        return None

    clean_pil = Image.open(clean_path).convert("RGB")
    clean_rgb = np.asarray(clean_pil, dtype=np.uint8)
    template = Template(
        mask_path=mask_path, defect_path=defect_path, types=tuple(record.get("defect_types", ())),
        mask_fraction=0.0, bbox_fraction=0.0,
    )
    assets = load_template_assets(template, clean_pil.size)
    transform = placement["transform"]
    crop_t, mask_t = _apply_transform(
        assets.defect_crop, assets.mask_crop,
        rot_k=int(transform["rot_k"]), flip_h=bool(transform["flip_h"]), flip_v=bool(transform["flip_v"]),
    )
    x0, y0, cw, ch = (int(v) for v in placement["bbox_xywh"])
    height, width = clean_rgb.shape[:2]
    ch = min(ch, mask_t.shape[0], height - y0)
    cw = min(cw, mask_t.shape[1], width - x0)
    placed = clean_rgb.copy()
    region = placed[y0 : y0 + ch, x0 : x0 + cw]
    mask_bool = mask_t[:ch, :cw] > 0
    region[mask_bool] = crop_t[:ch, :cw][mask_bool]
    return placed, (x0, y0, cw, ch)


def _stats(values: list[float]) -> dict[str, float]:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {"n": 0}
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "std": float(arr.std()),
        "p10": float(np.percentile(arr, 10)),
        "p90": float(np.percentile(arr, 90)),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def evaluate_dataset(
    *, name: str, root: Path, scorer: LpipsScorer, pad_frac: float,
) -> dict:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    per_variant = []
    gen_crops: list[np.ndarray] = []
    for record in manifest:
        gen_path = Path(record["image"])
        if not gen_path.is_file():
            continue
        generated = np.asarray(Image.open(gen_path).convert("RGB"), dtype=np.uint8)
        recon = reconstruct_placed_reference(record)
        if recon is None:
            continue
        placed_reference, bbox = recon
        gen_crop = crop_defect_region(generated, bbox, pad_frac=pad_frac)
        ref_crop = crop_defect_region(placed_reference, bbox, pad_frac=pad_frac)
        lpips_val = float(scorer.distance(gen_crop, ref_crop))
        gen_crops.append(gen_crop)
        per_variant.append({
            "image": str(gen_path),
            "source_clean_image": record["source_clean_image"],
            "class_name": record.get("class_name"),
            "bbox_xywh": list(bbox),
            "lpips": round(lpips_val, 6),
            "manifest_lpips": (record.get("realism", {}) or {}).get("lpips"),
        })
    return {
        "name": name,
        "root": str(root),
        "num_variants": len(per_variant),
        "lpips_stats": _stats([row["lpips"] for row in per_variant]),
        "per_variant": per_variant,
        "_gen_crops": gen_crops,
    }


def build_real_pool(*, mask_root: Path, defect_root: Path, labels_csv: Path,
                    clean_size: tuple[int, int], limit: int = 0) -> list[np.ndarray]:
    library = TemplateLibrary.from_roots(mask_root=mask_root, defect_root=defect_root, labels_csv=labels_csv)
    templates = library.templates if not limit else library.templates[:limit]
    crops = []
    for template in templates:
        assets = load_template_assets(template, clean_size)
        crops.append(np.ascontiguousarray(assets.defect_crop))
    return crops


def real_vs_real_lpips(real_crops: list[np.ndarray], scorer: LpipsScorer, *, pairs: int = 200, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    if len(real_crops) < 2:
        return {"n": 0}
    values = []
    for _ in range(pairs):
        i, j = rng.choice(len(real_crops), size=2, replace=False)
        values.append(float(scorer.distance(real_crops[i], real_crops[j])))
    return _stats(values)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", action="append", required=True,
                        help="name=path (repeatable), e.g. before=data/generated/flux_kontext_augmented_n36x5")
    parser.add_argument("--real-defect-root", type=Path, default=Path("data/processed/coatingvision_mvtec/test/coating_defect"))
    parser.add_argument("--real-mask-root", type=Path, default=Path("data/processed/coatingvision_mvtec/ground_truth/coating_defect"))
    parser.add_argument("--labels-csv", type=Path, default=DEFAULT_LABELS_CSV)
    parser.add_argument("--out", type=Path, default=Path("reports/augmentation/realism"))
    parser.add_argument("--lpips-net", default="alex")
    parser.add_argument("--lpips-pad-frac", type=float, default=0.25)
    parser.add_argument("--montage-sources", type=int, default=4)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    datasets = []
    for spec in args.dataset:
        name, _, path = spec.partition("=")
        datasets.append((name.strip(), Path(path.strip())))

    scorer = LpipsScorer(net=args.lpips_net)

    # Determine a clean image size for cropping the real pool consistently.
    first_manifest = json.loads((datasets[0][1] / "manifest.json").read_text(encoding="utf-8"))
    clean_probe = Image.open(first_manifest[0]["source_clean_image"]).convert("RGB")
    clean_size = clean_probe.size

    print("Building real defect crop pool...", flush=True)
    real_crops = build_real_pool(
        mask_root=args.real_mask_root, defect_root=args.real_defect_root,
        labels_csv=args.labels_csv, clean_size=clean_size,
    )
    print(f"Real pool crops: {len(real_crops)}", flush=True)

    results = []
    for name, root in datasets:
        print(f"Evaluating dataset '{name}' at {root} ...", flush=True)
        results.append(evaluate_dataset(name=name, root=root, scorer=scorer, pad_frac=args.lpips_pad_frac))

    print("Computing FID/KID (Inception features)...", flush=True)
    inception = InceptionFeatures()
    real_feats = inception.extract(real_crops)
    for res in results:
        gen_feats = inception.extract(res["_gen_crops"])
        res["fid"] = frechet_distance(gen_feats, real_feats)
        kid_mean, kid_std = kernel_inception_distance(gen_feats, real_feats,
                                                      subset_size=min(50, len(real_crops), len(res["_gen_crops"])))
        res["kid_mean"], res["kid_std"] = kid_mean, kid_std

    baseline = real_vs_real_lpips(real_crops, scorer)

    summary = {
        "real_vs_real_lpips_baseline": baseline,
        "real_pool_size": len(real_crops),
        "datasets": [
            {k: v for k, v in res.items() if not k.startswith("_") and k != "per_variant"}
            for res in results
        ],
    }
    metrics_path = args.out / "realism_metrics.json"
    full = {
        **summary,
        "per_variant": {res["name"]: res["per_variant"] for res in results},
    }
    metrics_path.write_text(json.dumps(full, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)

    _plot_comparison(results, baseline, args.out / "realism_comparison.png")
    _build_montage(results, args.out / "realism_montage.png", n_sources=args.montage_sources, pad_frac=args.lpips_pad_frac)
    print(f"Wrote {metrics_path}", flush=True)


def _plot_comparison(results: list[dict], baseline: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    colors = ["#4C72B0", "#C44E52", "#55A868", "#8172B2"]

    ax = axes[0]
    data = [[row["lpips"] for row in res["per_variant"]] for res in results]
    labels = [res["name"] for res in results]
    parts = ax.violinplot(data, showmedians=True)
    for i, pc in enumerate(parts["bodies"]):
        pc.set_facecolor(colors[i % len(colors)])
        pc.set_alpha(0.6)
    if baseline.get("n"):
        ax.axhline(baseline["median"], color="green", ls="--", lw=1.2,
                   label=f"real-vs-real median={baseline['median']:.3f}")
        ax.legend(fontsize=8)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels)
    ax.set_ylabel("LPIPS (generated vs aligned real ref)  \u2193 better")
    ax.set_title("Per-variant perceptual distance")

    ax = axes[1]
    means = [res["lpips_stats"].get("mean", float("nan")) for res in results]
    ax.bar(labels, means, color=colors[: len(labels)])
    for i, v in enumerate(means):
        ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_title("Mean LPIPS \u2193")
    ax.set_ylabel("LPIPS")

    ax = axes[2]
    fids = [res.get("fid", float("nan")) for res in results]
    kids = [res.get("kid_mean", float("nan")) for res in results]
    x = np.arange(len(labels))
    ax.bar(x - 0.2, fids, width=0.4, label="FID", color="#C44E52")
    ax2 = ax.twinx()
    ax2.bar(x + 0.2, kids, width=0.4, label="KID", color="#4C72B0")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("FID \u2193")
    ax2.set_ylabel("KID \u2193")
    ax.set_title("Distribution realism vs real pool")
    lines = ax.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    ax.legend(lines, ["FID", "KID"], fontsize=8, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def _build_montage(results: list[dict], out_path: Path, *, n_sources: int, pad_frac: float) -> None:
    if len(results) < 2:
        return
    by_source = {res["name"]: {row["source_clean_image"]: row for row in res["per_variant"]} for res in results}
    names = [res["name"] for res in results]
    common = set(by_source[names[0]])
    for name in names[1:]:
        common &= set(by_source[name])
    if not common:
        return
    # Prefer sources where the later dataset improves the most.
    def delta(src: str) -> float:
        return by_source[names[0]][src]["lpips"] - by_source[names[-1]][src]["lpips"]

    sources = sorted(common, key=delta, reverse=True)[:n_sources]
    rows = len(sources)
    cols = len(names)
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    if rows == 1:
        axes = axes[np.newaxis, :]
    for r, src in enumerate(sources):
        for c, name in enumerate(names):
            row = by_source[name][src]
            img = np.asarray(Image.open(row["image"]).convert("RGB"))
            ax = axes[r, c]
            ax.imshow(img)
            ax.set_title(f"{name}  LPIPS={row['lpips']:.3f}", fontsize=10)
            ax.axis("off")
    fig.suptitle("Same source image: before vs after (lower LPIPS = more realistic)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
