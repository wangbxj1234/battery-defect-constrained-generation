#!/usr/bin/env python
"""Shard the prompt-optimization agent across parallel FLUX Kontext workers.

A single FLUX Kontext pipeline only occupies about 36 GB of the 143 GB GPU
(~1/4). To raise utilization, this orchestrator splits the job indices into
``--num-workers`` disjoint shards and launches one worker process per shard
(each loads its own pipeline, ~36 GB), then merges the per-worker agent
manifests into one combined manifest + summary.

The orchestrator itself does no GPU work; it spawns ``run_kontext_prompt_agent.py``
workers (infer venv) and waits. Logs stream to ``<output-base>/worker_{k}.log``.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from run_kontext_prompt_agent import _write_agent_summary

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INFER_PYTHON = Path("/mnt/data/var_dec_scripts_small/VAR_dec/.venv_infer/bin/python")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-manifest", type=Path, required=True)
    parser.add_argument("--output-base", type=Path, required=True)
    parser.add_argument("--num-workers", type=int, default=3)
    parser.add_argument("--total", type=int, default=0, help="Number of leading indices to run; 0 = whole manifest.")
    parser.add_argument("--max-attempts", type=int, default=5)
    parser.add_argument("--ceiling-ratio", type=float, default=0.7)
    parser.add_argument("--base-mask-dilation", type=int, default=3)
    parser.add_argument("--enable-vlm", action="store_true")
    parser.add_argument("--infer-python", type=Path, default=DEFAULT_INFER_PYTHON)
    parser.add_argument("--stagger-seconds", type=int, default=8)
    args = parser.parse_args()

    manifest_records = json.loads(args.replay_manifest.read_text(encoding="utf-8"))
    total = args.total if args.total > 0 else len(manifest_records)
    indices = list(range(total))
    shards = _shard(indices, args.num_workers)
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
            str(PROJECT_ROOT / "scripts" / "run_kontext_prompt_agent.py"),
            "--replay-manifest", str(args.replay_manifest),
            "--sample-indices", ",".join(str(i) for i in shard),
            "--output-root", str(worker_out),
            "--max-attempts", str(args.max_attempts),
            "--ceiling-ratio", str(args.ceiling_ratio),
            "--base-mask-dilation", str(args.base_mask_dilation),
        ]
        if args.enable_vlm:
            command.append("--enable-vlm")
        log_file = log_path.open("wb")
        proc = subprocess.Popen(command, stdout=log_file, stderr=subprocess.STDOUT, env=env, cwd=str(PROJECT_ROOT))
        procs.append((worker_id, proc, worker_out))
        print(f"[worker {worker_id}] pid={proc.pid} indices={shard[0]}..{shard[-1]} log={log_path}", flush=True)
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
    manifest_path = args.output_base / "agent_manifest.json"
    manifest_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    summary = _write_agent_summary(args.output_base, merged, ceiling_ratio=args.ceiling_ratio)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Merged {len(merged)} records from {len(procs)} workers into {manifest_path}", flush=True)


def _shard(indices: list[int], num_workers: int) -> list[list[int]]:
    return [indices[k::num_workers] for k in range(num_workers)]


def _worker_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PROJECT_ROOT / "src")
    token_path = PROJECT_ROOT / "data" / "secrets" / "hf_token"
    if token_path.is_file():
        token = token_path.read_text(encoding="utf-8").strip()
        env["HF_TOKEN"] = token
        env["HUGGING_FACE_HUB_TOKEN"] = token
    return env


def _sample_index(record: dict) -> int:
    stem = Path(record["mask"]).stem  # sample_017_target_mask
    return int(stem.split("_")[1])


def _merge_manifests(worker_dirs: list[Path]) -> list[dict]:
    records: list[dict] = []
    for worker_out in worker_dirs:
        manifest = worker_out / "agent_manifest.json"
        if not manifest.is_file():
            raise SystemExit(f"Missing worker manifest: {manifest}")
        records.extend(json.loads(manifest.read_text(encoding="utf-8")))
    records.sort(key=_sample_index)
    return records


if __name__ == "__main__":
    main()
