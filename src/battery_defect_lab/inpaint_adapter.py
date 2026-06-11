from __future__ import annotations

import os
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, ImageFilter

from battery_defect_lab.infinity_adapter import IMAGE_SUFFIXES, build_gpu_guard_command, load_grayscale_image
from battery_defect_lab.runtime import DEFAULT_INFER_PYTHON, DEFAULT_PROJECT_PYTHON, PROJECT_ROOT


class InpaintBackendName(str, Enum):
    FLUX = "flux"
    SDXL = "sdxl"
    SD2 = "sd2"


BACKEND_MODEL_IDS: dict[InpaintBackendName, str] = {
    InpaintBackendName.FLUX: "black-forest-labs/FLUX.1-Fill-dev",
    InpaintBackendName.SDXL: "diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
    InpaintBackendName.SD2: "stabilityai/stable-diffusion-2-inpainting",
}

FLUX_INPAINT_PIPELINES = {
    "FluxFillPipeline",
    "FluxInpaintPipeline",
    "FluxControlInpaintPipeline",
    "FluxKontextInpaintPipeline",
}

FLUX_DEFAULT_GUIDANCE_SCALE = 30.0
FLUX_DEFAULT_STRENGTH = 1.0
FLUX_DEFAULT_NUM_INFERENCE_STEPS = 50
FLUX_RESOLUTION_ALIGN_MULTIPLE = 16

DEFAULT_NEGATIVE_PROMPT = (
    "cartoon, unrealistic, global deformation, extra object, text, logo, color shift, blur entire image"
)

LOCAL_EDIT_SUFFIX = (
    "within the masked region only, keep surrounding electrode coating texture, lighting, and geometry unchanged"
)

INDUSTRIAL_EDIT_SUFFIX = (
    "inside the masked region only, as a realistic electrode coating defect in a real inspection photo; "
    "preserve surrounding coating grain, stripe direction, illumination, edge continuity, and camera noise; "
    "avoid painted blobs, artificial texture, plastic shine, text, symbols, or global color changes"
)

VISIBLE_INDUSTRIAL_EDIT_SUFFIX = (
    "inside the masked region only, as a clearly visible but realistic electrode coating defect in an inspection photo; "
    "create measurable local contrast, defect boundary, and material texture disruption while preserving surrounding coating grain, "
    "stripe direction, illumination, camera noise, and global image geometry; avoid cartoon blobs, synthetic patterns, text, logos, "
    "or changes outside the masked region"
)

DEFECT_INPAINT_PROMPTS: tuple[tuple[str, str], ...] = (
    (
        "coating_scratch",
        f"Add a thin bright linear coating scratch {LOCAL_EDIT_SUFFIX}",
    ),
    (
        "pinholes",
        f"Add small dark pinhole voids on the electrode coating {LOCAL_EDIT_SUFFIX}",
    ),
    (
        "wrinkle",
        f"Add a subtle wrinkle ridge on the coating film {LOCAL_EDIT_SUFFIX}",
    ),
    (
        "delamination",
        f"Add a local delamination edge with slightly lifted coating boundary {LOCAL_EDIT_SUFFIX}",
    ),
    (
        "dark_stain",
        f"Add a localized dark contamination stain on the coating {LOCAL_EDIT_SUFFIX}",
    ),
    (
        "coating_gap",
        f"Add a narrow missing-coating stripe within the masked area {LOCAL_EDIT_SUFFIX}",
    ),
)

INDUSTRIAL_DEFECT_INPAINT_PROMPTS: tuple[tuple[str, str], ...] = (
    (
        "coating_scratch",
        f"Create a narrow linear coating scratch with slightly bright exposed streak edges {INDUSTRIAL_EDIT_SUFFIX}",
    ),
    (
        "pinholes",
        f"Create clustered tiny dark pinhole voids with subtle dark rims on the coating surface {INDUSTRIAL_EDIT_SUFFIX}",
    ),
    (
        "wrinkle",
        f"Create a low-contrast coating wrinkle ridge following the electrode texture direction {INDUSTRIAL_EDIT_SUFFIX}",
    ),
    (
        "delamination",
        f"Create a local delamination boundary with a thin lifted coating edge and adjacent shadow {INDUSTRIAL_EDIT_SUFFIX}",
    ),
    (
        "dark_stain",
        f"Create an irregular low-saturation dark contamination stain absorbed into the coating texture {INDUSTRIAL_EDIT_SUFFIX}",
    ),
    (
        "coating_gap",
        f"Create a missing-coating gap with sharp process-like boundaries and exposed darker substrate {INDUSTRIAL_EDIT_SUFFIX}",
    ),
)

VISIBLE_INDUSTRIAL_DEFECT_INPAINT_PROMPTS: tuple[tuple[str, str], ...] = (
    (
        "coating_scratch",
        f"Create a clearly visible narrow bright coating scratch with darker edge shadows {VISIBLE_INDUSTRIAL_EDIT_SUFFIX}",
    ),
    (
        "pinholes",
        f"Create clearly visible clustered dark pinholes with small rim contrast on the coating surface {VISIBLE_INDUSTRIAL_EDIT_SUFFIX}",
    ),
    (
        "wrinkle",
        f"Create a visible coating wrinkle ridge with highlight and shadow following the electrode texture direction {VISIBLE_INDUSTRIAL_EDIT_SUFFIX}",
    ),
    (
        "delamination",
        f"Create a visible delamination edge with lifted coating boundary, shadow, and exposed adjacent texture {VISIBLE_INDUSTRIAL_EDIT_SUFFIX}",
    ),
    (
        "dark_stain",
        f"Create a visible irregular dark contamination stain embedded in the coating texture {VISIBLE_INDUSTRIAL_EDIT_SUFFIX}",
    ),
    (
        "coating_gap",
        f"Create a clearly visible missing-coating gap with sharp process-like boundary and darker exposed substrate {VISIBLE_INDUSTRIAL_EDIT_SUFFIX}",
    ),
)

DEFECT_TYPE_NAMES = tuple(item[0] for item in DEFECT_INPAINT_PROMPTS)
DEFECT_PROMPT_BY_TYPE = dict(DEFECT_INPAINT_PROMPTS)
INDUSTRIAL_DEFECT_PROMPT_BY_TYPE = dict(INDUSTRIAL_DEFECT_INPAINT_PROMPTS)
VISIBLE_INDUSTRIAL_DEFECT_PROMPT_BY_TYPE = dict(VISIBLE_INDUSTRIAL_DEFECT_INPAINT_PROMPTS)
PROMPT_STYLES = ("default", "industrial", "visible_industrial")


@dataclass(frozen=True)
class InpaintGenerationRequest:
    image_path: Path
    mask_path: Path
    prompt: str
    defect_type: str
    seed: int


def resolve_defect_types(defect_type: str) -> list[str]:
    if defect_type == "all":
        return list(DEFECT_TYPE_NAMES)
    if defect_type not in DEFECT_PROMPT_BY_TYPE:
        raise ValueError(f"Unknown defect_type={defect_type!r}. Expected one of {DEFECT_TYPE_NAMES} or 'all'.")
    return [defect_type]


def prompt_for_defect_type(defect_type: str, *, prompt_style: str = "default") -> str:
    if prompt_style not in PROMPT_STYLES:
        raise ValueError(f"Unknown prompt_style={prompt_style!r}. Expected one of {PROMPT_STYLES}.")
    prompt_maps = {
        "default": DEFECT_PROMPT_BY_TYPE,
        "industrial": INDUSTRIAL_DEFECT_PROMPT_BY_TYPE,
        "visible_industrial": VISIBLE_INDUSTRIAL_DEFECT_PROMPT_BY_TYPE,
    }
    prompt_map = prompt_maps[prompt_style]
    try:
        return prompt_map[defect_type]
    except KeyError as exc:
        raise ValueError(f"Unknown defect_type={defect_type!r}") from exc


def list_image_paths(root: Path) -> list[Path]:
    preferred_suffixes = (".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".png")
    by_stem: dict[str, Path] = {}
    suffix_rank = {suffix: index for index, suffix in enumerate(preferred_suffixes)}
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        if "mask" in path.stem.lower():
            continue
        existing = by_stem.get(path.stem)
        if existing is None:
            by_stem[path.stem] = path
            continue
        if suffix_rank.get(path.suffix.lower(), 99) < suffix_rank.get(existing.suffix.lower(), 99):
            by_stem[path.stem] = path
    return [by_stem[stem] for stem in sorted(by_stem)]


def list_mask_paths(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)


def _flux_aligned_size(size: tuple[int, int], *, multiple: int = 16) -> tuple[int, int]:
    width, height = size
    aligned_w = max(multiple, int(round(width / multiple)) * multiple)
    aligned_h = max(multiple, int(round(height / multiple)) * multiple)
    return aligned_w, aligned_h


def _assert_nonblank_image(image: Image.Image, *, backend: str) -> None:
    array = np.asarray(image.convert("RGB"))
    if array.size == 0 or float(array.max()) <= 1.0:
        raise RuntimeError(
            f"{backend} returned a blank image (max pixel={float(array.max()):.2f}). "
            "Check height/width alignment and mask coverage."
        )


def resize_mask_to_image(mask: Image.Image, image_size: tuple[int, int]) -> Image.Image:
    if mask.size == image_size:
        return mask
    return mask.resize(image_size, Image.NEAREST)


def dilate_mask(mask: Image.Image, *, pixels: int) -> Image.Image:
    if pixels <= 0:
        return mask
    kernel_size = pixels * 2 + 1
    return mask.convert("L").filter(ImageFilter.MaxFilter(kernel_size))


def build_inpaint_requests(
    normal_images: list[Path],
    masks: list[Path],
    *,
    defect_types: list[str],
    seed: int,
    prompt_style: str = "default",
) -> list[InpaintGenerationRequest]:
    if not normal_images:
        raise ValueError("At least one normal image is required.")
    if not masks:
        raise ValueError("At least one mask is required.")
    if not defect_types:
        raise ValueError("At least one defect type is required.")

    requests: list[InpaintGenerationRequest] = []
    for index, image_path in enumerate(normal_images):
        defect_type = defect_types[index % len(defect_types)]
        requests.append(
            InpaintGenerationRequest(
                image_path=Path(image_path),
                mask_path=Path(masks[index % len(masks)]),
                prompt=prompt_for_defect_type(defect_type, prompt_style=prompt_style),
                defect_type=defect_type,
                seed=seed + index,
            )
        )
    return requests


def build_real_mask_requests(
    normal_root: Path,
    mask_root: Path,
    *,
    defect_types: list[str],
    limit: int,
    seed: int,
    prompt_style: str = "default",
) -> list[InpaintGenerationRequest]:
    normals = list_image_paths(normal_root)
    masks = list_mask_paths(mask_root)
    if not normals:
        raise ValueError(f"No normal images found under {normal_root}")
    if not masks:
        raise ValueError(f"No masks found under {mask_root}")

    rng = np.random.default_rng(seed)
    chosen_masks = list(masks if limit <= 0 else masks[:limit])
    if limit > 0 and len(chosen_masks) < limit:
        repeats = (limit + len(masks) - 1) // len(masks)
        chosen_masks = (masks * repeats)[:limit]

    requests: list[InpaintGenerationRequest] = []
    for index, mask_path in enumerate(chosen_masks):
        normal_path = Path(normals[int(rng.integers(0, len(normals)))])
        defect_type = defect_types[index % len(defect_types)]
        requests.append(
            InpaintGenerationRequest(
                image_path=normal_path,
                mask_path=mask_path,
                prompt=prompt_for_defect_type(defect_type, prompt_style=prompt_style),
                defect_type=defect_type,
                seed=seed + index,
            )
        )
    return requests


def parse_aligned_mask_index(mask_path: Path | str) -> int:
    stem = Path(mask_path).stem
    if not stem.startswith("mask_"):
        raise ValueError(f"expected aligned mask name like mask_0000.png, got {mask_path}")
    return int(stem.rsplit("_", 1)[-1])


def defect_image_path_for_mask(mask_path: Path, defect_root: Path) -> Path:
    stem = mask_path.stem
    if stem.endswith("_mask"):
        stem = stem[: -len("_mask")]
    for path in list_image_paths(defect_root):
        if path.stem == stem:
            return path
    raise FileNotFoundError(f"no defect image for mask {mask_path} under {defect_root}")


def resolve_real_defect_pair_for_record(
    record: Mapping[str, object],
    *,
    real_mask_root: Path,
    real_defect_root: Path,
    normal_root: Path,
    prompt_style: str = "visible_industrial",
    limit: int = 36,
) -> tuple[Path, Path]:
    """Map a manifest row back to the real defect photo + GT mask that sourced its aligned mask."""
    seed = int(record["seed"])
    local_index = parse_aligned_mask_index(str(record["mask"]))
    requests = build_real_mask_requests(
        normal_root,
        real_mask_root,
        defect_types=resolve_defect_types("all"),
        limit=limit,
        seed=seed,
        prompt_style=prompt_style,
    )
    source_mask = Path(requests[local_index].mask_path)
    source_defect = defect_image_path_for_mask(source_mask, real_defect_root)
    return source_defect, source_mask


class InpaintBackend:
    """Unified zero-shot inpainting backend for FLUX Fill, SDXL, and SD2."""

    def __init__(self, backend: InpaintBackendName | str, *, model_id: str | None = None) -> None:
        if isinstance(backend, str):
            backend = InpaintBackendName(backend.lower())
        self.backend = backend
        self.model_id = model_id or BACKEND_MODEL_IDS[backend]
        self._pipe = None
        self._load_dtype: str | None = None

    @property
    def backend_label(self) -> str:
        if self.backend == InpaintBackendName.FLUX:
            return "flux-fill"
        return f"{self.backend.value}-inpaint"

    def generate(
        self,
        normal: Image.Image,
        mask: Image.Image,
        *,
        prompt: str,
        negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
        seed: int = 42,
        num_inference_steps: int | None = None,
    ) -> Image.Image:
        pipe = self._load_pipeline()
        generator_device = "cuda" if self._torch_device() == "cuda" else "cpu"
        generator = self._torch_generator(generator_device).manual_seed(seed)

        rgb = normal.convert("RGB")
        mask_l = mask.convert("L")
        if rgb.size != mask_l.size:
            mask_l = resize_mask_to_image(mask_l, rgb.size)

        if self.backend == InpaintBackendName.FLUX:
            width, height = _flux_aligned_size(rgb.size)
            if (width, height) != rgb.size:
                rgb = rgb.resize((width, height), Image.BICUBIC)
                mask_l = mask_l.resize((width, height), Image.NEAREST)
            kwargs = {
                "prompt": prompt,
                "image": rgb,
                "mask_image": mask_l,
                "height": height,
                "width": width,
                "guidance_scale": FLUX_DEFAULT_GUIDANCE_SCALE,
                "strength": FLUX_DEFAULT_STRENGTH,
                "generator": generator,
            }
            if num_inference_steps is not None:
                kwargs["num_inference_steps"] = num_inference_steps
            else:
                kwargs["num_inference_steps"] = FLUX_DEFAULT_NUM_INFERENCE_STEPS
            pipe_cls = type(pipe).__name__
            if pipe_cls not in FLUX_INPAINT_PIPELINES:
                raise RuntimeError(
                    f"Model {self.model_id} loaded {pipe_cls}, which is not an inpaint pipeline. "
                    "Copy FLUX Fill / inpaint weights into the bucket, or pass --backend sdxl."
                )
            result = pipe(**kwargs).images[0]
            _assert_nonblank_image(result, backend="flux-fill")
            return result

        kwargs = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "image": rgb,
            "mask_image": mask_l,
            "generator": generator,
        }
        if num_inference_steps is not None:
            kwargs["num_inference_steps"] = num_inference_steps
        return pipe(**kwargs).images[0]

    def _load_pipeline(self):
        if self._pipe is not None:
            return self._pipe
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "Generation dependencies missing in the infer venv. "
                f"Install with: {DEFAULT_INFER_PYTHON} -m pip install diffusers transformers accelerate safetensors"
            ) from exc

        if torch.cuda.is_available() and self.backend == InpaintBackendName.FLUX and torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16
        else:
            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        if self.backend == InpaintBackendName.FLUX:
            ensure_hf_authenticated()
            from diffusers import DiffusionPipeline, FluxFillPipeline, FluxInpaintPipeline

            try:
                self._pipe = DiffusionPipeline.from_pretrained(self.model_id, torch_dtype=dtype)
            except Exception:
                for pipeline_cls in (FluxFillPipeline, FluxInpaintPipeline):
                    try:
                        self._pipe = pipeline_cls.from_pretrained(self.model_id, torch_dtype=dtype)
                        break
                    except Exception:
                        continue
                else:
                    raise
        elif self.backend == InpaintBackendName.SDXL:
            from diffusers import StableDiffusionXLInpaintPipeline

            self._pipe = StableDiffusionXLInpaintPipeline.from_pretrained(self.model_id, torch_dtype=dtype)
        else:
            from diffusers import StableDiffusionInpaintPipeline

            self._pipe = StableDiffusionInpaintPipeline.from_pretrained(self.model_id, torch_dtype=dtype)

        if torch.cuda.is_available():
            self._pipe = self._pipe.to("cuda")
        self._load_dtype = str(dtype).replace("torch.", "")
        return self._pipe

    @staticmethod
    def _torch_device() -> Literal["cuda", "cpu"]:
        try:
            import torch
        except ImportError:
            return "cpu"
        return "cuda" if torch.cuda.is_available() else "cpu"

    @staticmethod
    def _torch_generator(device: str):
        import torch

        return torch.Generator(device=device)


def grayscale_to_rgb(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return np.stack([image, image, image], axis=2)
    return image


def load_request_images(request: InpaintGenerationRequest) -> tuple[Image.Image, Image.Image]:
    normal = Image.open(request.image_path).convert("RGB")
    mask = Image.open(request.mask_path).convert("L")
    mask = resize_mask_to_image(mask, normal.size)
    return normal, mask


def prepare_mask_for_normal(normal_path: Path, mask_path: Path, output_mask_path: Path | None = None) -> Path:
    normal = Image.open(normal_path).convert("RGB")
    mask = Image.open(mask_path).convert("L")
    aligned = resize_mask_to_image(mask, normal.size)
    if output_mask_path is None:
        output_mask_path = mask_path
    if aligned.size != mask.size:
        output_mask_path.parent.mkdir(parents=True, exist_ok=True)
        aligned.save(output_mask_path)
        return output_mask_path
    return mask_path


def backend_with_fallback(preferred: InpaintBackendName | str, *, fallbacks: tuple[InpaintBackendName, ...] = ()) -> InpaintBackend:
    order = [InpaintBackendName(preferred.lower()) if isinstance(preferred, str) else preferred]
    order.extend(fallbacks)
    last_error: Exception | None = None
    for backend in order:
        try:
            return InpaintBackend(backend)
        except Exception as exc:  # noqa: BLE001 - try next backend
            last_error = exc
            warnings.warn(f"Inpaint backend {backend.value} unavailable: {exc}", stacklevel=2)
    if last_error is not None:
        raise RuntimeError(f"No inpaint backend could be loaded: {last_error}") from last_error
    raise RuntimeError("No inpaint backend configured.")


def generation_env_vars() -> list[str]:
    env_vars = [f"PYTHONPATH={PROJECT_ROOT / 'src'}"]
    token = resolve_hf_token()
    if token:
        env_vars.append(f"HF_TOKEN={token}")
        env_vars.append(f"HUGGING_FACE_HUB_TOKEN={token}")
    for key in ("HF_HOME",):
        value = os.environ.get(key)
        if value:
            env_vars.append(f"{key}={value}")
    return env_vars


def resolve_hf_token() -> str | None:
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        value = os.environ.get(key)
        if value:
            return value.strip()
    for path in (
        PROJECT_ROOT / "data" / "secrets" / "hf_token",
        Path.home() / ".cache" / "huggingface" / "token",
    ):
        if path.is_file():
            token = path.read_text(encoding="utf-8").strip()
            if token:
                return token
    return None


def ensure_hf_authenticated() -> None:
    token = resolve_hf_token()
    if not token:
        raise RuntimeError(
            "HuggingFace token required for wbxlala/FLUX.1-dev-bucket. "
            "Set HF_TOKEN, or write the token to data/secrets/hf_token, "
            "or run: /mnt/data/var_dec_scripts_small/VAR_dec/.venv_infer/bin/hf auth login"
        )
    from huggingface_hub import login

    login(token=token, add_to_git_credential=False)


def load_inpaint_backend(
    preferred: InpaintBackendName | str,
    *,
    model_id: str | None = None,
) -> InpaintBackend:
    if isinstance(preferred, str):
        preferred = InpaintBackendName(preferred.lower())
    backend = InpaintBackend(preferred, model_id=model_id)
    backend._load_pipeline()
    return backend


def load_inpaint_backend_with_fallback(
    preferred: InpaintBackendName | str,
    *,
    model_id: str | None = None,
) -> InpaintBackend:
    if isinstance(preferred, str):
        preferred = InpaintBackendName(preferred.lower())
    fallback_order: dict[InpaintBackendName, tuple[InpaintBackendName, ...]] = {
        InpaintBackendName.FLUX: (InpaintBackendName.SDXL, InpaintBackendName.SD2),
        InpaintBackendName.SDXL: (InpaintBackendName.SD2,),
        InpaintBackendName.SD2: (),
    }
    order = (preferred, *fallback_order[preferred])
    last_error: Exception | None = None
    for backend in order:
        try:
            candidate = InpaintBackend(backend, model_id=model_id if backend == preferred else None)
            candidate._load_pipeline()
            if backend != preferred:
                warnings.warn(
                    f"Inpaint backend {preferred.value} unavailable; using {backend.value} instead: {last_error}",
                    stacklevel=2,
                )
            return candidate
        except Exception as exc:  # noqa: BLE001 - try next backend
            last_error = exc
            print(f"[inpaint] backend {backend.value} unavailable: {exc}")
    if last_error is not None:
        raise RuntimeError(f"All inpaint backends failed. Last error: {last_error}") from last_error
    raise RuntimeError("No inpaint backend configured.")


def _count_module_params(module) -> int:
    return sum(parameter.numel() for parameter in module.parameters())


def collect_inference_config(
    backend: InpaintBackend,
    *,
    mask_source: str,
    normal_root: Path,
    mask_root: Path,
    output_root: Path,
    defect_type: str,
    prompt_style: str,
    mask_dilation_pixels: int,
    limit: int,
    seed: int,
    num_inference_steps: int | None,
    negative_prompt: str,
    num_generated: int,
) -> dict[str, object]:
    """Collect runtime inference metadata for reports (FLUX / SDXL / SD2)."""
    import platform

    pipe = backend._pipe
    if pipe is None:
        raise RuntimeError("Backend pipeline must be loaded before collecting inference config.")

    try:
        import diffusers
        import torch
    except ImportError:
        diffusers = None
        torch = None

    scheduler_name = type(pipe.scheduler).__name__ if getattr(pipe, "scheduler", None) is not None else "unknown"
    pipeline_name = type(pipe).__name__
    device = "cuda" if torch is not None and torch.cuda.is_available() else "cpu"

    parameter_counts: dict[str, float] = {}
    if hasattr(pipe, "transformer"):
        parameter_counts["transformer_billion"] = round(_count_module_params(pipe.transformer) / 1e9, 3)
    if hasattr(pipe, "vae"):
        parameter_counts["vae_million"] = round(_count_module_params(pipe.vae) / 1e6, 2)
    if hasattr(pipe, "unet"):
        parameter_counts["unet_billion"] = round(_count_module_params(pipe.unet) / 1e9, 3)
    text_total = 0
    for name in ("text_encoder", "text_encoder_2"):
        module = getattr(pipe, name, None)
        if module is not None:
            text_total += _count_module_params(module)
    if text_total:
        parameter_counts["text_encoders_billion"] = round(text_total / 1e9, 3)
    if parameter_counts:
        parameter_counts["total_billion"] = round(
            sum(
                value * (1e9 if key.endswith("_billion") else 1e6 if key.endswith("_million") else 1.0)
                for key, value in parameter_counts.items()
                if key != "total_billion"
            )
            / 1e9,
            3,
        )

    if backend.backend == InpaintBackendName.FLUX:
        steps = num_inference_steps if num_inference_steps is not None else FLUX_DEFAULT_NUM_INFERENCE_STEPS
        inference = {
            "paradigm": "conditional inpainting (image + mask + text prompt -> edited image)",
            "formula": "I_abnormal = G(I_normal, M, prompt)",
            "inputs": [
                "I_normal: RGB normal coating image (native resolution, 16-pixel aligned for FLUX)",
                "M: grayscale mask (white=repaint/inpaint, black=preserve)",
                "prompt: localized English defect edit instruction",
            ],
            "output": "single RGB image; inpainting fused inside FluxFillPipeline (not manual alpha composite)",
            "num_inference_steps": steps,
            "guidance_scale": FLUX_DEFAULT_GUIDANCE_SCALE,
            "strength": FLUX_DEFAULT_STRENGTH,
            "negative_prompt": None,
            "resolution_policy": (
                f"height/width taken from input image, snapped to multiples of {FLUX_RESOLUTION_ALIGN_MULTIPLE}"
            ),
            "mask_convention": "white pixels repainted, black pixels preserved (Diffusers FluxFill convention)",
        }
    else:
        steps = num_inference_steps if num_inference_steps is not None else 50
        inference = {
            "paradigm": "conditional inpainting (image + mask + prompt -> edited image)",
            "num_inference_steps": steps,
            "guidance_scale": 7.5,
            "negative_prompt": negative_prompt,
            "mask_convention": "white=inpaint, black=preserve",
        }

    return {
        "backend": backend.backend_label,
        "model_id": backend.model_id,
        "pipeline_class": pipeline_name,
        "scheduler": scheduler_name,
        "parameter_counts": parameter_counts,
        "precision": {
            "weight_dtype": backend._load_dtype or "unknown",
            "compute_device": device,
            "bf16_supported": bool(torch is not None and torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
            "execution_mode": "single_gpu_full_pipeline_on_cuda" if device == "cuda" else "cpu",
        },
        "runtime": {
            "infer_python": str(DEFAULT_INFER_PYTHON),
            "project_python": str(DEFAULT_PROJECT_PYTHON),
            "python_version": platform.python_version(),
            "torch_version": getattr(torch, "__version__", "unknown") if torch is not None else "unknown",
            "diffusers_version": getattr(diffusers, "__version__", "unknown") if diffusers is not None else "unknown",
            "cuda_available": bool(torch is not None and torch.cuda.is_available()),
        },
        "inference": inference,
        "data": {
            "mask_source": mask_source,
            "normal_root": str(normal_root),
            "mask_root": str(mask_root),
            "output_root": str(output_root),
            "defect_type": defect_type,
            "prompt_style": prompt_style,
            "mask_dilation_pixels": mask_dilation_pixels,
            "seed_base": seed,
            "limit": limit,
            "num_generated": num_generated,
        },
    }


def build_inpaint_generation_command(
    *,
    infer_python: Path = DEFAULT_INFER_PYTHON,
    generation_script: Path = PROJECT_ROOT / "scripts" / "run_inpaint_generation.py",
    backend: str = "flux",
    mask_source: str = "prior",
    normal_root: Path = Path("data/processed/coatingvision_mvtec/train/good"),
    mask_root: Path = Path("data/generated/masks"),
    real_mask_root: Path = Path("data/processed/coatingvision_mvtec/ground_truth/coating_defect"),
    output_root: Path = Path("data/generated/inpaint"),
    defect_type: str = "all",
    prompt_style: str = "default",
    mask_dilation_pixels: int = 0,
    limit: int = 16,
    seed: int = 42,
    num_inference_steps: int | None = None,
    model: str | None = None,
) -> list[str]:
    command = [
        "env",
        *generation_env_vars(),
        str(infer_python),
        str(generation_script),
        "--backend",
        backend,
        "--mask-source",
        mask_source,
        "--normal-root",
        str(normal_root),
        "--mask-root",
        str(mask_root),
        "--real-mask-root",
        str(real_mask_root),
        "--output-root",
        str(output_root),
        "--defect-type",
        defect_type,
        "--prompt-style",
        prompt_style,
        "--mask-dilation-pixels",
        str(mask_dilation_pixels),
        "--limit",
        str(limit),
        "--seed",
        str(seed),
    ]
    if num_inference_steps is not None:
        command.extend(["--num-inference-steps", str(num_inference_steps)])
    if model:
        command.extend(["--model", model])
    return command


def build_inpaint_gpu_guard_command(
    generation_command: list[str],
    *,
    log_path: Path,
    guard_script: Path = PROJECT_ROOT / "scripts" / "run_with_gpu_guard.py",
    project_python: Path = DEFAULT_PROJECT_PYTHON,
    minimum_used_mb: int = 15_000,
    check_after_seconds: int = 30,
    low_memory_checks: int = 3,
    parallel_command: str | None = None,
    wait: bool = False,
) -> list[str]:
    return build_gpu_guard_command(
        generation_command,
        log_path=log_path,
        guard_script=guard_script,
        project_python=project_python,
        minimum_used_mb=minimum_used_mb,
        check_after_seconds=check_after_seconds,
        low_memory_checks=low_memory_checks,
        parallel_command=parallel_command,
        wait=wait,
    )
