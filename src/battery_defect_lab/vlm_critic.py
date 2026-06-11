"""Optional vision-language critic for the prompt-optimization agent.

The agent is *hybrid*: the rule/metric-driven controller is always in charge,
and this critic is an opt-in enhancement. When a VLM can be loaded it looks at
the previous generated image (next to the reference defect and mask) plus the
numeric failure diagnosis, and proposes a short, improved prompt. When no VLM is
available -- the common case in this environment, which only ships an HF token --
``load_default_critic`` returns ``None`` and the controller transparently falls
back to the rule-based prompts.

All heavy imports happen lazily inside ``try`` blocks so importing this module
never fails, and a missing/over-large model never crashes the generation run.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from battery_defect_lab.prompt_agent import MAX_PROMPT_WORDS, AttemptMetrics

DEFAULT_VLM_MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"

_SYSTEM_INSTRUCTION = (
    "You are an expert prompt engineer for an industrial defect inpainting model "
    "(FLUX Kontext). You are given a montage with three panels: the LAST generated "
    "image, the REAL reference defect, and the edit MASK. The generated defect is "
    "judged too weak/mislocated/overflowing relative to the reference. Rewrite the "
    "edit instruction so the next generation places a clearly visible, realistic "
    f"defect strictly inside the mask. Reply with ONE prompt under {MAX_PROMPT_WORDS} "
    "words, no preamble, no quotes."
)


def _failure_hint(failure: str) -> str:
    return {
        "weak": "The defect is far too faint; demand much stronger local contrast and texture.",
        "overflow": "The edit leaked outside the mask; demand strict mask-only editing.",
        "mislocated": "The defect missed the masked region; demand it be centered inside the mask.",
    }.get(failure, "Improve defect visibility and localization.")


@dataclass
class Qwen2VLCritic:
    """Wraps a Qwen2-VL (or compatible vision2seq) model behind ``suggest``."""

    model_id: str = DEFAULT_VLM_MODEL_ID
    max_new_tokens: int = 64
    _model: object | None = None
    _processor: object | None = None

    def _ensure_loaded(self) -> bool:
        if self._model is not None and self._processor is not None:
            return True
        try:
            import torch
            from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

            dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
            self._model = Qwen2VLForConditionalGeneration.from_pretrained(
                self.model_id, torch_dtype=dtype
            )
            if torch.cuda.is_available():
                self._model = self._model.to("cuda")
            self._model.eval()
            self._processor = AutoProcessor.from_pretrained(self.model_id)
            return True
        except Exception as exc:  # noqa: BLE001 - any failure falls back to rules
            warnings.warn(f"VLM critic unavailable ({self.model_id}): {exc}", stacklevel=2)
            self._model = None
            self._processor = None
            return False

    def suggest(
        self,
        *,
        prompt: str,
        generated: np.ndarray,
        reference: np.ndarray,
        mask: np.ndarray,
        metrics: AttemptMetrics,
        failure: str,
    ) -> str | None:
        if not self._ensure_loaded():
            return None
        try:
            from PIL import Image

            montage = Image.fromarray(_build_montage(generated, reference, mask))
            user_text = (
                f"{_SYSTEM_INSTRUCTION}\n\n"
                f"Current prompt: {prompt}\n"
                f"Diagnosis: {failure}. {_failure_hint(failure)}\n"
                f"Metrics: IoU={metrics.iou:.3f}, inside_mae={metrics.inside_mae:.1f}, "
                f"outside_ssim={metrics.outside_ssim:.3f}."
            )
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": user_text},
                    ],
                }
            ]
            chat_text = self._processor.apply_chat_template(  # type: ignore[union-attr]
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self._processor(  # type: ignore[union-attr]
                text=[chat_text], images=[montage], return_tensors="pt"
            )
            inputs = {key: value.to(self._model.device) for key, value in inputs.items()}  # type: ignore[union-attr]
            import torch

            with torch.no_grad():
                generated_ids = self._model.generate(  # type: ignore[union-attr]
                    **inputs, max_new_tokens=self.max_new_tokens, do_sample=False
                )
            trimmed = generated_ids[:, inputs["input_ids"].shape[1] :]
            text = self._processor.batch_decode(  # type: ignore[union-attr]
                trimmed, skip_special_tokens=True
            )[0]
            return _clean_suggestion(text)
        except Exception as exc:  # noqa: BLE001 - never crash the run
            warnings.warn(f"VLM critic suggest failed: {exc}", stacklevel=2)
            return None


def _to_rgb(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim == 2:
        array = np.stack([array, array, array], axis=2)
    return array.astype(np.uint8)


def _build_montage(generated: np.ndarray, reference: np.ndarray, mask: np.ndarray) -> np.ndarray:
    panels = [_to_rgb(generated), _to_rgb(reference), _to_rgb(mask)]
    height = min(panel.shape[0] for panel in panels)
    resized = []
    for panel in panels:
        if panel.shape[0] != height:
            scale = height / panel.shape[0]
            width = max(1, int(round(panel.shape[1] * scale)))
            from PIL import Image

            panel = np.asarray(Image.fromarray(panel).resize((width, height)))
        resized.append(panel)
    return np.concatenate(resized, axis=1)


def _clean_suggestion(text: str) -> str | None:
    cleaned = text.strip().strip('"').strip()
    if not cleaned:
        return None
    cleaned = cleaned.splitlines()[0].strip()
    words = cleaned.split()
    if not words:
        return None
    return " ".join(words[:MAX_PROMPT_WORDS])


def load_default_critic(enable: bool, *, model_id: str = DEFAULT_VLM_MODEL_ID):
    """Return a critic if ``enable`` and a VLM can be loaded, else ``None``."""
    if not enable:
        return None
    critic = Qwen2VLCritic(model_id=model_id)
    if not critic._ensure_loaded():
        return None
    return critic
