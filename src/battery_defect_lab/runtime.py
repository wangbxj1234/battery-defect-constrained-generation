from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROJECT_PYTHON = PROJECT_ROOT / ".venv" / "bin" / "python"
DEFAULT_INFER_PYTHON = Path("/mnt/data/var_dec_scripts_small/VAR_dec/.venv_infer/bin/python")


def require_project_python() -> Path:
    if not DEFAULT_PROJECT_PYTHON.is_file():
        raise SystemExit(
            f"Project venv not found at {DEFAULT_PROJECT_PYTHON}. "
            "Create it with: python3 -m venv .venv && .venv/bin/python -m pip install -e ."
        )
    return DEFAULT_PROJECT_PYTHON


def require_infer_python() -> Path:
    if not DEFAULT_INFER_PYTHON.is_file():
        raise SystemExit(
            f"Inference venv not found at {DEFAULT_INFER_PYTHON}. "
            "Inpaint/Infinity generation requires the VAR infer environment, not system/miniconda python."
        )
    return DEFAULT_INFER_PYTHON
