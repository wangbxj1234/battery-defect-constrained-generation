from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MemorySample:
    index: int
    used_mb: int
    total_mb: int


def parse_nvidia_smi_csv(output: str) -> list[MemorySample]:
    samples: list[MemorySample] = []
    for line in output.splitlines():
        if not line.strip():
            continue
        parts = [part.strip().replace(" MiB", "") for part in line.split(",")]
        if len(parts) < 3:
            continue
        samples.append(MemorySample(index=int(parts[0]), used_mb=int(parts[1]), total_mb=int(parts[2])))
    return samples


def should_switch_to_parallel(samples: list[MemorySample], *, minimum_used_mb: int = 100_000) -> bool:
    if not samples:
        return False
    return max(sample.used_mb for sample in samples) < minimum_used_mb


def should_switch_after_consecutive_low_memory(
    history: list[list[MemorySample]],
    *,
    minimum_used_mb: int = 100_000,
    required_checks: int = 3,
) -> bool:
    if required_checks <= 0:
        raise ValueError("required_checks must be positive.")
    if len(history) < required_checks:
        return False
    recent = history[-required_checks:]
    return all(should_switch_to_parallel(samples, minimum_used_mb=minimum_used_mb) for samples in recent)
