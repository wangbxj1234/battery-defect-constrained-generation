from battery_defect_lab.gpu_monitor import (
    MemorySample,
    parse_nvidia_smi_csv,
    should_switch_after_consecutive_low_memory,
    should_switch_to_parallel,
)
from scripts.run_with_gpu_guard import launch_parallel_command


def test_parse_nvidia_smi_csv_reads_memory_samples() -> None:
    output = "0, 81234, 81920\n1, 24576, 81920\n"

    samples = parse_nvidia_smi_csv(output)

    assert samples == [
        MemorySample(index=0, used_mb=81234, total_mb=81920),
        MemorySample(index=1, used_mb=24576, total_mb=81920),
    ]


def test_should_switch_to_parallel_when_memory_below_100gb() -> None:
    low = [MemorySample(index=0, used_mb=80_000, total_mb=120_000)]
    high = [MemorySample(index=0, used_mb=105_000, total_mb=120_000)]

    assert should_switch_to_parallel(low, minimum_used_mb=100_000)
    assert not should_switch_to_parallel(high, minimum_used_mb=100_000)


def test_should_switch_after_consecutive_low_memory_requires_all_low() -> None:
    low = [MemorySample(index=0, used_mb=4, total_mb=120_000)]
    high = [MemorySample(index=0, used_mb=105_000, total_mb=120_000)]

    assert should_switch_after_consecutive_low_memory([low, low, low], minimum_used_mb=100_000, required_checks=3)
    assert not should_switch_after_consecutive_low_memory([low, high, low], minimum_used_mb=100_000, required_checks=3)
    assert not should_switch_after_consecutive_low_memory([low, low], minimum_used_mb=100_000, required_checks=3)


def test_launch_parallel_command_appends_to_log(tmp_path) -> None:
    log_path = tmp_path / "fallback.log"

    process = launch_parallel_command("printf fallback-output", log_path)
    process.wait(timeout=5)

    assert "fallback-output" in log_path.read_text(encoding="utf-8")
