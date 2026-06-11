#!/usr/bin/env python
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

from battery_defect_lab.gpu_monitor import parse_nvidia_smi_csv, should_switch_after_consecutive_low_memory


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a training command in the background with GPU health checks.")
    parser.add_argument("--log", type=Path, default=Path("reports/training_background.log"))
    parser.add_argument("--minimum-used-mb", type=int, default=100_000)
    parser.add_argument("--check-after-seconds", type=int, default=30)
    parser.add_argument("--low-memory-checks", type=int, default=3)
    parser.add_argument("--parallel-command", help="Fallback shell command when memory usage stays below threshold.")
    parser.add_argument("--wait", action="store_true", help="Wait for the launched command to finish after health checks.")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="Command to run after --.")
    args = parser.parse_args()

    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        raise SystemExit("Provide a command, for example: scripts/run_with_gpu_guard.py -- python train.py")

    args.log.parent.mkdir(parents=True, exist_ok=True)
    with args.log.open("ab") as log_file:
        process = subprocess.Popen(command, stdout=log_file, stderr=subprocess.STDOUT)

    print(f"Started background process pid={process.pid}; logging to {args.log}")
    history = []
    for check_index in range(args.low_memory_checks):
        time.sleep(args.check_after_seconds)
        if process.poll() is not None:
            if process.returncode == 0:
                print(f"Training command completed before check {check_index + 1}; inspect {args.log}", flush=True)
                return
            raise SystemExit(f"Training command exited early with code {process.returncode}; inspect {args.log}")

        samples = _read_gpu_memory()
        if not samples:
            print("nvidia-smi returned no samples; leaving background command running.")
            return
        history.append(samples)

        peak_used = max(sample.used_mb for sample in samples)
        print(f"GPU memory peak at check {check_index + 1}/{args.low_memory_checks}: {peak_used} MiB", flush=True)
        if not should_switch_after_consecutive_low_memory(
            history,
            minimum_used_mb=args.minimum_used_mb,
            required_checks=args.low_memory_checks,
        ):
            continue
        print(f"GPU use below {args.minimum_used_mb} MiB; switching to parallel processing.")
        process.terminate()
        if args.parallel_command:
            fallback = launch_parallel_command(args.parallel_command, args.log)
            print(f"Started fallback process pid={fallback.pid}; logging to {args.log}")
            if args.wait:
                raise SystemExit(fallback.wait())
        else:
            print("No --parallel-command provided; terminated low-utilization run.")
            if args.wait:
                raise SystemExit(1)
        return

    if args.wait:
        raise SystemExit(process.wait())


def launch_parallel_command(parallel_command: str, log_path: Path) -> subprocess.Popen:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("ab")
    return subprocess.Popen(parallel_command, shell=True, stdout=log_file, stderr=subprocess.STDOUT)


def _read_gpu_memory():
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        print(f"GPU status check failed: {exc}", file=sys.stderr)
        return []
    return parse_nvidia_smi_csv(result.stdout)


if __name__ == "__main__":
    main()
