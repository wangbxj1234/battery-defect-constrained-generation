from pathlib import Path

from battery_defect_lab.inpaint_adapter import build_inpaint_generation_command, build_inpaint_gpu_guard_command
from battery_defect_lab.runtime import DEFAULT_INFER_PYTHON, DEFAULT_PROJECT_PYTHON, PROJECT_ROOT


def test_default_infer_python_points_to_var_venv_infer() -> None:
    assert DEFAULT_INFER_PYTHON == Path("/mnt/data/var_dec_scripts_small/VAR_dec/.venv_infer/bin/python")


def test_build_inpaint_generation_command_uses_infer_python() -> None:
    command = build_inpaint_generation_command(
        infer_python=DEFAULT_INFER_PYTHON,
        backend="flux",
        limit=8,
    )
    assert command[0] == "env"
    assert str(DEFAULT_INFER_PYTHON) in command
    backend_index = command.index("--backend")
    assert command[backend_index : backend_index + 2] == ["--backend", "flux"]
    assert str(PROJECT_ROOT / "scripts" / "run_inpaint_generation.py") in command


def test_build_inpaint_generation_command_includes_num_inference_steps() -> None:
    command = build_inpaint_generation_command(
        infer_python=DEFAULT_INFER_PYTHON,
        backend="flux",
        limit=8,
        num_inference_steps=100,
    )
    assert "--num-inference-steps" in command
    index = command.index("--num-inference-steps")
    assert command[index + 1] == "100"


def test_build_inpaint_generation_command_includes_prompt_style() -> None:
    command = build_inpaint_generation_command(
        infer_python=DEFAULT_INFER_PYTHON,
        backend="flux",
        prompt_style="industrial",
    )
    assert "--prompt-style" in command
    assert command[command.index("--prompt-style") + 1] == "industrial"


def test_build_inpaint_gpu_guard_command_uses_project_python_for_guard() -> None:
    generation_command = build_inpaint_generation_command(infer_python=DEFAULT_INFER_PYTHON)
    guarded = build_inpaint_gpu_guard_command(
        generation_command,
        log_path=PROJECT_ROOT / "reports/inpaint_baseline/inpaint_generation.log",
        project_python=DEFAULT_PROJECT_PYTHON,
    )
    assert guarded[0] == str(DEFAULT_PROJECT_PYTHON)
    assert str(PROJECT_ROOT / "scripts" / "run_with_gpu_guard.py") in guarded
    assert generation_command[0] == "env"
    assert str(DEFAULT_INFER_PYTHON) in generation_command


def test_build_inpaint_gpu_guard_command_can_wait() -> None:
    generation_command = build_inpaint_generation_command(infer_python=DEFAULT_INFER_PYTHON)
    guarded = build_inpaint_gpu_guard_command(
        generation_command,
        log_path=PROJECT_ROOT / "reports/inpaint_baseline/inpaint_generation.log",
        project_python=DEFAULT_PROJECT_PYTHON,
        wait=True,
    )
    assert "--wait" in guarded
