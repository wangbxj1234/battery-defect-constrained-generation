"""Perceptual realism scoring for placed-defect variants.

Realism is measured as the LPIPS perceptual distance between the **generated** defect
region and the **aligned real reference** region -- i.e. the same real defect template
hard-pasted at the same bounding box (``placed_reference``). Because the two crops are
pixel-aligned, a low distance means "my repaint looks like the real defect texture would
look at that spot", which is exactly the realism signal we want to gate and optimize.

The scorer is exposed behind a small :class:`PerceptualScorer` protocol so the
augmentation orchestrator (:mod:`battery_defect_lab.augmentation.agent_runner`) stays
torch-free and unit-testable on CPU with a deterministic stub. The concrete
:class:`LpipsScorer` imports torch/lpips lazily inside the class.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
from PIL import Image

WORST_DISTANCE = float("inf")


def crop_defect_region(
    image: np.ndarray,
    bbox_xywh: tuple[int, int, int, int],
    *,
    pad_frac: float = 0.25,
    min_size: int = 8,
) -> np.ndarray:
    """Crop ``image`` to ``bbox`` (x, y, w, h) with fractional padding, clamped to bounds.

    Returns an ``(h, w, 3)`` uint8 RGB array. The crop is padded by ``pad_frac`` of the
    bbox size on each side so a little surrounding context is included (LPIPS is more
    stable with context than on a razor-tight crop), then clamped to the image. If the
    bbox is degenerate the crop is expanded to at least ``min_size`` pixels.
    """
    array = np.asarray(image)
    if array.ndim == 2:
        array = np.stack([array] * 3, axis=-1)
    height, width = array.shape[:2]
    x, y, w, h = (int(v) for v in bbox_xywh)
    w = max(w, 1)
    h = max(h, 1)

    pad_x = int(round(w * pad_frac))
    pad_y = int(round(h * pad_frac))
    x0 = x - pad_x
    y0 = y - pad_y
    x1 = x + w + pad_x
    y1 = y + h + pad_y

    # Enforce a minimum extent (grow symmetrically around the center).
    if x1 - x0 < min_size:
        cx = (x0 + x1) // 2
        x0, x1 = cx - min_size // 2, cx + (min_size - min_size // 2)
    if y1 - y0 < min_size:
        cy = (y0 + y1) // 2
        y0, y1 = cy - min_size // 2, cy + (min_size - min_size // 2)

    x0 = max(0, min(x0, width - 1))
    y0 = max(0, min(y0, height - 1))
    x1 = max(x0 + 1, min(x1, width))
    y1 = max(y0 + 1, min(y1, height))
    return np.ascontiguousarray(array[y0:y1, x0:x1, :3].astype(np.uint8))


class PerceptualScorer(Protocol):
    """Computes a perceptual distance between two RGB crops (lower = more similar)."""

    def distance(self, generated_crop: np.ndarray, reference_crop: np.ndarray) -> float: ...


def realism_distance(
    *,
    generated: np.ndarray,
    placed_reference: np.ndarray,
    bbox_xywh: tuple[int, int, int, int],
    scorer: PerceptualScorer,
    pad_frac: float = 0.25,
) -> float:
    """LPIPS-style distance between aligned generated vs real-reference defect crops."""
    gen_crop = crop_defect_region(generated, bbox_xywh, pad_frac=pad_frac)
    ref_crop = crop_defect_region(placed_reference, bbox_xywh, pad_frac=pad_frac)
    if gen_crop.size == 0 or ref_crop.size == 0:
        return WORST_DISTANCE
    return float(scorer.distance(gen_crop, ref_crop))


class LpipsScorer:
    """Concrete :class:`PerceptualScorer` backed by the ``lpips`` package.

    Torch and lpips are imported lazily so importing this module (and the augmentation
    package) never pulls in a heavy GPU stack. Crops are resized to a fixed square and
    normalized to ``[-1, 1]`` (the convention LPIPS expects).
    """

    def __init__(self, *, net: str = "alex", image_size: int = 192, device: str | None = None) -> None:
        import torch  # noqa: PLC0415
        import lpips  # noqa: PLC0415

        self._torch = torch
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.image_size = int(image_size)
        self.net = net
        self._model = lpips.LPIPS(net=net, verbose=False).to(device).eval()
        for param in self._model.parameters():
            param.requires_grad_(False)

    def _to_tensor(self, crop: np.ndarray):
        torch = self._torch
        pil = Image.fromarray(np.asarray(crop, dtype=np.uint8)).convert("RGB")
        pil = pil.resize((self.image_size, self.image_size), Image.BILINEAR)
        arr = np.asarray(pil, dtype=np.float32) / 255.0
        arr = arr * 2.0 - 1.0  # [-1, 1]
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        return tensor.to(self.device)

    def distance(self, generated_crop: np.ndarray, reference_crop: np.ndarray) -> float:
        torch = self._torch
        with torch.no_grad():
            gen = self._to_tensor(generated_crop)
            ref = self._to_tensor(reference_crop)
            value = self._model(gen, ref)
        return float(value.detach().reshape(-1)[0].cpu().item())
