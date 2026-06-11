#!/usr/bin/env python
"""Run the compound prompt-optimization agent over FLUX Kontext reference inpaint jobs.

For every (normal, reference, mask) job the agent measures an IoU ceiling, then
loops generate -> evaluate -> re-prompt -> regenerate until the diff-IoU reaches a
ceiling-normalized target or the attempt budget is exhausted, keeping the best
attempt. Outputs an agent manifest (full per-attempt trajectory), a summary with
before/after IoU and reach-rate, and an HTML trajectory gallery.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from battery_defect_lab.inpaint_adapter import dilate_mask, resize_mask_to_image
from battery_defect_lab.kontext_prompts import DEFAULT_LABELS_CSV, lookup_reference_defect_types
from battery_defect_lab.prompt_agent import (
    BASE_MASK_DILATION,
    AdaptivePromptPolicy,
    AgentPlan,
    GenParams,
    PromptOptimizationAgent,
)
from battery_defect_lab.vlm_critic import load_default_critic

from run_flux_kontext_reference_inpaint import (
    KONTEXT_MODEL_ID,
    _build_jobs,
    _make_asset_dirs,
    _sample_metrics,
    _save_sample_assets,
    build_kontext_inpaint_kwargs,
    load_kontext_pipeline,
    normalize_generated_size,
    run_kontext_inpaint,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=KONTEXT_MODEL_ID)
    parser.add_argument("--normal-root", type=Path, default=Path("data/processed/coatingvision_mvtec/train/good"))
    parser.add_argument("--real-defect-root", type=Path, default=Path("data/processed/coatingvision_mvtec/test/coating_defect"))
    parser.add_argument("--real-mask-root", type=Path, default=Path("data/processed/coatingvision_mvtec/ground_truth/coating_defect"))
    parser.add_argument("--output-root", type=Path, default=Path("data/generated/flux_kontext_prompt_agent"))
    parser.add_argument(
        "--replay-manifest",
        type=Path,
        default=Path("data/generated/flux_kontext_reference_calibrated_v3_seed5252_n20/manifest.json"),
        help="Replay exact normal/reference pairs from an existing manifest for fair comparison.",
    )
    parser.add_argument("--sample-indices", help="Comma-separated manifest indices to replay, e.g. 2,4.")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--seed", type=int, default=5252)
    parser.add_argument("--min-mask-fraction", type=float, default=0.002)
    parser.add_argument("--max-mask-fraction", type=float, default=0.08)
    parser.add_argument("--max-attempts", type=int, default=5)
    parser.add_argument("--ceiling-ratio", type=float, default=0.7)
    parser.add_argument("--base-mask-dilation", type=int, default=BASE_MASK_DILATION)
    parser.add_argument("--labels-csv", type=Path, default=DEFAULT_LABELS_CSV)
    parser.add_argument(
        "--negative-prompt",
        default=None,
        help="Manual override; by default the adaptive policy picks the negative prompt per attempt.",
    )
    parser.add_argument("--enable-vlm", action="store_true", help="Use a VLM critic if one can be loaded.")
    parser.add_argument("--vlm-model", default="Qwen/Qwen2-VL-2B-Instruct")
    args = parser.parse_args()

    args.output_root.mkdir(parents=True, exist_ok=True)
    asset_dirs = _make_asset_dirs(args.output_root)
    attempts_dir = args.output_root / "attempts"
    attempts_dir.mkdir(parents=True, exist_ok=True)

    jobs = _build_jobs(args)
    pipe = load_kontext_pipeline(args.model)
    critic = load_default_critic(args.enable_vlm, model_id=args.vlm_model)
    agent = PromptOptimizationAgent(policy=AdaptivePromptPolicy(), critic=critic)
    print(f"VLM critic: {'enabled' if critic is not None else 'rule-based fallback'}", flush=True)

    records: list[dict[str, Any]] = []
    gallery_rows: list[dict[str, Any]] = []

    for job_index, job in enumerate(jobs):
        normal_path = job["normal_path"]
        reference_mask_path = job["reference_mask_path"]
        reference_defect_path = job["reference_defect_path"]
        sample_index = int(job["sample_index"])
        base_seed = int(job["seed"])

        normal = Image.open(normal_path).convert("RGB")
        reference_defect = Image.open(reference_defect_path).convert("RGB").resize(normal.size, Image.BICUBIC)
        reference_mask = resize_mask_to_image(Image.open(reference_mask_path).convert("L"), normal.size)
        base_mask = dilate_mask(reference_mask, pixels=args.base_mask_dilation)

        normal_gray = np.asarray(normal.convert("L"))
        reference_gray = np.asarray(reference_defect.convert("L"))
        base_mask_arr = np.asarray(base_mask.convert("L"))
        defect_types = lookup_reference_defect_types(reference_defect_path, labels_csv=args.labels_csv)

        def generate(prompt: str, params: GenParams, plan: AgentPlan) -> np.ndarray:
            gen_mask = dilate_mask(reference_mask, pixels=params.mask_dilation_pixels)
            kwargs = build_kontext_inpaint_kwargs(
                normal=normal,
                reference=reference_defect,
                mask=gen_mask,
                prompt=prompt,
                seed=params.seed,
                num_inference_steps=params.num_inference_steps,
                guidance_scale=params.guidance_scale,
                true_cfg_scale=params.true_cfg_scale,
                strength=params.strength,
                negative_prompt=args.negative_prompt or params.negative_prompt,
            )
            generated = normalize_generated_size(run_kontext_inpaint(pipe, kwargs), target_size=normal.size)
            return np.asarray(generated.convert("RGB"))

        result = agent.run_job(
            normal_gray=normal_gray,
            reference_gray=reference_gray,
            base_mask=base_mask_arr,
            defect_types=defect_types,
            base_seed=base_seed,
            generate=generate,
            max_attempts=args.max_attempts,
            ceiling_ratio=args.ceiling_ratio,
        )

        accepted = result.accepted
        generated_image = Image.fromarray(accepted.image.astype(np.uint8), mode="RGB")
        paths = _save_sample_assets(
            index=sample_index,
            dirs=asset_dirs,
            normal=normal,
            reference_defect=reference_defect,
            reference_mask=reference_mask,
            target_mask=base_mask,
            generated=generated_image,
        )
        attempt_assets = _save_attempt_thumbnails(attempts_dir, sample_index, result)
        metrics = _sample_metrics(normal=normal, generated=generated_image, mask=base_mask, reference=reference_defect)

        trajectory = [
            {
                "index": attempt.index,
                "prompt": attempt.prompt,
                "failure": attempt.failure,
                "used_vlm": attempt.used_vlm,
                "score": round(attempt.score, 6),
                "params": {
                    "guidance_scale": attempt.params.guidance_scale,
                    "true_cfg_scale": attempt.params.true_cfg_scale,
                    "num_inference_steps": attempt.params.num_inference_steps,
                    "mask_dilation_pixels": attempt.params.mask_dilation_pixels,
                    "seed": attempt.params.seed,
                },
                "plan": {
                    "strength_level": attempt.plan.strength_level,
                    "containment_level": attempt.plan.containment_level,
                    "seed_offset": attempt.plan.seed_offset,
                },
                "metrics": attempt.metrics.to_dict(),
            }
            for attempt in result.attempts
        ]
        record = {
            "source_image": str(normal_path),
            "reference_defect_image": str(reference_defect_path),
            "reference_mask": str(reference_mask_path),
            "mask": str(paths["target_mask"]),
            "synthetic_image": str(paths["generated"]),
            "defect_type": "kontext_prompt_agent",
            "backend": "flux-kontext-inpaint",
            "model": args.model,
            "prompt_profile": "prompt_agent",
            "reference_defect_types": defect_types,
            "prompt": accepted.prompt,
            "seed": accepted.params.seed,
            "agent": {
                "ceiling": round(result.ceiling, 6),
                "target_iou": round(result.target_iou, 6),
                "ceiling_ratio": args.ceiling_ratio,
                "accepted_index": result.accepted_index,
                "accepted_early": result.accepted_early,
                "num_attempts": len(result.attempts),
                "first_iou": round(result.attempts[0].metrics.iou, 6),
                "accepted_iou": round(accepted.metrics.iou, 6),
                "reached_target": bool(accepted.metrics.iou >= result.target_iou),
                "trajectory": trajectory,
            },
            "metrics": metrics,
        }
        records.append(record)
        gallery_rows.append({"record": record, "paths": paths, "attempt_assets": attempt_assets})
        print(
            f"[{job_index + 1}/{len(jobs)}] sample_{sample_index:03d} types={'+'.join(defect_types) or '-'} "
            f"attempts={len(result.attempts)} ceiling={result.ceiling:.3f} target={result.target_iou:.3f} "
            f"first_iou={record['agent']['first_iou']:.3f} accepted_iou={record['agent']['accepted_iou']:.3f} "
            f"reached={record['agent']['reached_target']}",
            flush=True,
        )

    manifest_path = args.output_root / "agent_manifest.json"
    manifest_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    summary = _write_agent_summary(args.output_root, records, ceiling_ratio=args.ceiling_ratio)
    (args.output_root / "agent_gallery.html").write_text(_render_agent_gallery(gallery_rows, summary), encoding="utf-8")
    config = {
        "paradigm": "compound prompt-optimization agent over FLUX Kontext reference inpainting",
        "model": args.model,
        "replay_manifest": str(args.replay_manifest) if args.replay_manifest else None,
        "max_attempts": args.max_attempts,
        "ceiling_ratio": args.ceiling_ratio,
        "base_mask_dilation": args.base_mask_dilation,
        "vlm_enabled": critic is not None,
        "vlm_model": args.vlm_model if critic is not None else None,
        "output_root": str(args.output_root),
    }
    (args.output_root / "inference_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Wrote agent results for {len(records)} jobs under {args.output_root}", flush=True)


def _save_attempt_thumbnails(attempts_dir: Path, sample_index: int, result) -> list[dict[str, Any]]:
    assets: list[dict[str, Any]] = []
    for attempt in result.attempts:
        name = f"sample_{sample_index:03d}_attempt_{attempt.index}.png"
        path = attempts_dir / name
        Image.fromarray(attempt.image.astype(np.uint8), mode="RGB").save(path)
        assets.append(
            {
                "index": attempt.index,
                "rel": f"attempts/{name}",
                "iou": attempt.metrics.iou,
                "failure": attempt.failure,
                "accepted": attempt.index == result.accepted_index,
            }
        )
    return assets


def _write_agent_summary(output_root: Path, records: list[dict[str, Any]], *, ceiling_ratio: float) -> dict[str, Any]:
    if not records:
        summary = {"num_samples": 0}
        (output_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    accepted_iou = [float(r["agent"]["accepted_iou"]) for r in records]
    first_iou = [float(r["agent"]["first_iou"]) for r in records]
    ceilings = [float(r["agent"]["ceiling"]) for r in records]
    attempts = [int(r["agent"]["num_attempts"]) for r in records]
    reached = [bool(r["agent"]["reached_target"]) for r in records]
    norm_iou = [
        float(r["agent"]["accepted_iou"]) / float(r["agent"]["ceiling"]) if r["agent"]["ceiling"] > 0 else 0.0
        for r in records
    ]
    sample_iou = [float(r["metrics"]["mask_iou_with_diff"]) for r in records]
    summary = {
        "num_samples": len(records),
        "manifest": str(output_root / "agent_manifest.json"),
        "gallery": str(output_root / "agent_gallery.html"),
        "ceiling_ratio": ceiling_ratio,
        "mean_first_attempt_iou": round(float(np.mean(first_iou)), 6),
        "mean_accepted_iou": round(float(np.mean(accepted_iou)), 6),
        "mean_mask_iou_with_diff": round(float(np.mean(sample_iou)), 6),
        "mean_ceiling": round(float(np.mean(ceilings)), 6),
        "mean_ceiling_normalized_iou": round(float(np.mean(norm_iou)), 6),
        "reach_rate": round(float(np.mean(reached)), 6),
        "mean_attempts": round(float(np.mean(attempts)), 6),
    }
    (output_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _render_agent_gallery(rows: list[dict[str, Any]], summary: dict[str, Any]) -> str:
    cards = []
    for row in rows:
        record = row["record"]
        paths = row["paths"]
        agent = record["agent"]
        attempt_imgs = "".join(
            f"""<figure class="attempt {'accepted' if a['accepted'] else ''}">
                  <img src="{a['rel']}">
                  <figcaption>#{a['index']} iou={a['iou']:.3f} {a['failure']}{' ✓' if a['accepted'] else ''}</figcaption>
                </figure>"""
            for a in row["attempt_assets"]
        )
        cards.append(
            f"""
            <article class="card">
              <h2>Sample {record['mask'].split('sample_')[-1][:3]} · types={'+'.join(record['reference_defect_types']) or '-'}</h2>
              <p>ceiling={agent['ceiling']:.3f}, target={agent['target_iou']:.3f},
                 first_iou={agent['first_iou']:.3f}, accepted_iou={agent['accepted_iou']:.3f},
                 attempts={agent['num_attempts']}, reached={agent['reached_target']}</p>
              <div class="grid">
                <figure><img src="{_rel(paths['normal'])}"><figcaption>Normal</figcaption></figure>
                <figure><img src="{_rel(paths['reference_defect'])}"><figcaption>Reference defect</figcaption></figure>
                <figure><img src="{_rel(paths['target_mask'])}"><figcaption>Eval mask</figcaption></figure>
                <figure><img src="{_rel(paths['generated'])}"><figcaption>Accepted generated</figcaption></figure>
              </div>
              <div class="attempts">{attempt_imgs}</div>
            </article>
            """
        )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Kontext Prompt Agent</title>
<style>
  body {{ font-family: sans-serif; margin: 24px; background: #111; color: #eee; }}
  .grid {{ display: grid; grid-template-columns: repeat(4, minmax(160px, 1fr)); gap: 12px; }}
  .attempts {{ display: flex; gap: 8px; margin-top: 10px; flex-wrap: wrap; }}
  .attempt img {{ width: 120px; border: 1px solid #333; }}
  .attempt.accepted img {{ border: 2px solid #4caf50; }}
  img {{ width: 100%; border: 1px solid #333; background: #000; }}
  figure {{ margin: 0; }} figcaption {{ font-size: 12px; color: #aaa; }}
  .card {{ margin-bottom: 32px; padding-bottom: 24px; border-bottom: 1px solid #333; }}
</style></head><body>
  <h1>FLUX Kontext Compound Prompt Agent</h1>
  <p>Samples={summary.get('num_samples')},
     mean_first_iou={summary.get('mean_first_attempt_iou', 0):.4f},
     mean_accepted_iou={summary.get('mean_accepted_iou', 0):.4f},
     mean_mask_iou_with_diff={summary.get('mean_mask_iou_with_diff', 0):.4f},
     reach_rate={summary.get('reach_rate', 0):.4f},
     mean_attempts={summary.get('mean_attempts', 0):.2f}</p>
  {''.join(cards)}
</body></html>
"""


def _rel(path: Path) -> str:
    return str(path.relative_to(path.parents[1]))


if __name__ == "__main__":
    main()
