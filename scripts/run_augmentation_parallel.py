#!/usr/bin/env python
"""Shard the defect-placement augmentation agent across parallel FLUX Kontext workers.

A single FLUX Kontext pipeline occupies only ~36 GB of the GPU. To raise utilization
above the 100 GB floor, this orchestrator splits the clean-image indices into
``--num-workers`` disjoint shards and launches one ``run_augmentation_agent.py`` worker
per shard (each loads its own pipeline). Workers write to ``<output-base>/p{k}`` and the
orchestrator merges the per-worker manifests into one combined manifest + summary.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from battery_defect_lab.augmentation.agent_runner import select_clean_images

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INFER_PYTHON = Path("/mnt/data/var_dec_scripts_small/VAR_dec/.venv_infer/bin/python")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-base", type=Path, required=True)
    parser.add_argument("--normal-root", type=Path, default=Path("data/processed/coatingvision_mvtec/train/good"))
    parser.add_argument("--real-defect-root", type=Path, default=Path("data/processed/coatingvision_mvtec/test/coating_defect"))
    parser.add_argument("--real-mask-root", type=Path, default=Path("data/processed/coatingvision_mvtec/ground_truth/coating_defect"))
    parser.add_argument("--num-workers", type=int, default=3)
    parser.add_argument("--variants-per-image", type=int, default=5)
    parser.add_argument("--limit", type=int, default=0, help="Number of leading clean images (0 = all).")
    parser.add_argument("--seed", type=int, default=5252)
    parser.add_argument("--max-attempts", type=int, default=5)
    parser.add_argument("--ceiling-ratio", type=float, default=0.7)
    parser.add_argument("--realism-explore", type=int, default=0)
    parser.add_argument("--max-lpips", type=float, default=None)
    parser.add_argument("--lpips-pad-frac", type=float, default=0.25)
    parser.add_argument("--lpips-net", default="alex")
    parser.add_argument("--realism-prompt", action="store_true")
    parser.add_argument("--seam-blend", action="store_true")
    parser.add_argument("--seam-feather", type=int, default=5)
    parser.add_argument("--lpips-ref-feather", type=int, default=0)
    parser.add_argument("--infer-python", type=Path, default=DEFAULT_INFER_PYTHON)
    parser.add_argument("--stagger-seconds", type=int, default=8)
    args = parser.parse_args()

    clean_paths = select_clean_images(args.normal_root, limit=args.limit)
    total = len(clean_paths)
    indices = list(range(total))
    shards = [indices[k :: args.num_workers] for k in range(args.num_workers)]
    args.output_base.mkdir(parents=True, exist_ok=True)

    env = _worker_env()
    procs: list[tuple[int, subprocess.Popen, Path]] = []
    for worker_id, shard in enumerate(shards):
        if not shard:
            continue
        worker_out = args.output_base / f"p{worker_id}"
        log_path = args.output_base / f"worker_{worker_id}.log"
        command = [
            str(args.infer_python),
            str(PROJECT_ROOT / "scripts" / "run_augmentation_agent.py"),
            "--normal-root", str(args.normal_root),
            "--real-defect-root", str(args.real_defect_root),
            "--real-mask-root", str(args.real_mask_root),
            "--output-root", str(worker_out),
            "--clean-indices", ",".join(str(i) for i in shard),
            "--variants-per-image", str(args.variants_per_image),
            "--seed", str(args.seed + worker_id),
            "--max-attempts", str(args.max_attempts),
            "--ceiling-ratio", str(args.ceiling_ratio),
            "--realism-explore", str(args.realism_explore),
            "--lpips-pad-frac", str(args.lpips_pad_frac),
            "--lpips-net", str(args.lpips_net),
        ]
        if args.max_lpips is not None:
            command += ["--max-lpips", str(args.max_lpips)]
        if args.realism_prompt:
            command += ["--realism-prompt"]
        if args.seam_blend:
            command += ["--seam-blend", "--seam-feather", str(args.seam_feather)]
        if args.lpips_ref_feather > 0:
            command += ["--lpips-ref-feather", str(args.lpips_ref_feather)]
        log_file = log_path.open("wb")
        proc = subprocess.Popen(command, stdout=log_file, stderr=subprocess.STDOUT, env=env, cwd=str(PROJECT_ROOT))
        procs.append((worker_id, proc, worker_out))
        print(f"[worker {worker_id}] pid={proc.pid} clean_indices={shard[0]}..{shard[-1]} log={log_path}", flush=True)
        time.sleep(args.stagger_seconds)

    failures = []
    for worker_id, proc, _ in procs:
        code = proc.wait()
        print(f"[worker {worker_id}] exited code={code}", flush=True)
        if code != 0:
            failures.append(worker_id)
    if failures:
        raise SystemExit(f"Workers failed: {failures}; inspect {args.output_base}/worker_*.log")

    merged = _merge_manifests([worker_out for _, _, worker_out in procs])
    manifest_path = args.output_base / "manifest.json"
    manifest_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    summary = _summarize(merged)
    (args.output_base / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Merged {len(merged)} variants from {len(procs)} workers into {manifest_path}", flush=True)


def _worker_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PROJECT_ROOT / "src")
    token_path = PROJECT_ROOT / "data" / "secrets" / "hf_token"
    if token_path.is_file():
        token = token_path.read_text(encoding="utf-8").strip()
        env["HF_TOKEN"] = token
        env["HUGGING_FACE_HUB_TOKEN"] = token
    return env


def _merge_manifests(worker_dirs: list[Path]) -> list[dict]:
    records: list[dict] = []
    for worker_out in worker_dirs:
        manifest = worker_out / "manifest.json"
        if not manifest.is_file():
            raise SystemExit(f"Missing worker manifest: {manifest}")
        records.extend(json.loads(manifest.read_text(encoding="utf-8")))
    records.sort(key=lambda record: record["image"])
    return records


def _summarize(records: list[dict]) -> dict:
    if not records:
        return {"num_variants": 0, "num_source_images": 0}
    sources = sorted({record["source_clean_image"] for record in records})
    by_class: dict[str, int] = {}
    for record in records:
        by_class[record["class_name"]] = by_class.get(record["class_name"], 0) + 1
    accepted_iou = [float(record["agent"]["accepted_iou"]) for record in records]
    return {
        "num_variants": len(records),
        "num_source_images": len(sources),
        "variants_per_source": round(len(records) / max(1, len(sources)), 4),
        "mean_accepted_iou": round(sum(accepted_iou) / len(accepted_iou), 6),
        "by_class": by_class,
        "manifest": str("manifest.json"),
    }


if __name__ == "__main__":
    main()
