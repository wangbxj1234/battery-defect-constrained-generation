"""Set-level distribution realism: FID + KID over Inception features.

These are *reporting* metrics (not per-variant gates): they compare the pool of
generated defect crops against the pool of real defect crops. KID (an unbiased
polynomial-kernel MMD) is preferred at small sample sizes; FID is reported alongside
with a small-sample caveat.

Torch / torchvision are imported lazily inside :class:`InceptionFeatures` so importing
this module stays cheap.
"""

from __future__ import annotations

import numpy as np
from PIL import Image


class InceptionFeatures:
    """Extracts 2048-d pool3 Inception-v3 features from RGB crops (ImageNet-normalized)."""

    def __init__(self, device: str | None = None) -> None:
        import torch  # noqa: PLC0415
        from torchvision.models import Inception_V3_Weights, inception_v3  # noqa: PLC0415

        self._torch = torch
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        model = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1)
        model.fc = torch.nn.Identity()  # 2048-d pool features
        self.model = model.to(device).eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        self._mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self._std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def _batch(self, crops: list[np.ndarray]):
        torch = self._torch
        tensors = []
        for crop in crops:
            pil = Image.fromarray(np.asarray(crop, dtype=np.uint8)).convert("RGB")
            pil = pil.resize((299, 299), Image.BILINEAR)
            arr = np.asarray(pil, dtype=np.float32) / 255.0
            tensors.append(torch.from_numpy(arr).permute(2, 0, 1))
        batch = torch.stack(tensors).to(self.device)
        return (batch - self._mean) / self._std

    def extract(self, crops: list[np.ndarray], *, batch_size: int = 32) -> np.ndarray:
        torch = self._torch
        feats: list[np.ndarray] = []
        for start in range(0, len(crops), batch_size):
            chunk = crops[start : start + batch_size]
            with torch.no_grad():
                out = self.model(self._batch(chunk))
            feats.append(out.detach().cpu().numpy())
        if not feats:
            return np.zeros((0, 2048), dtype=np.float64)
        return np.concatenate(feats, axis=0).astype(np.float64)


def frechet_distance(feat_a: np.ndarray, feat_b: np.ndarray) -> float:
    """Fréchet (FID) distance between two feature sets."""
    from scipy import linalg  # noqa: PLC0415

    if len(feat_a) < 2 or len(feat_b) < 2:
        return float("nan")
    mu_a, mu_b = feat_a.mean(axis=0), feat_b.mean(axis=0)
    cov_a = np.cov(feat_a, rowvar=False)
    cov_b = np.cov(feat_b, rowvar=False)
    diff = mu_a - mu_b
    covmean, _ = linalg.sqrtm(cov_a @ cov_b, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff @ diff + np.trace(cov_a + cov_b - 2.0 * covmean))


def _poly_kernel(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    dim = x.shape[1]
    return (x @ y.T / dim + 1.0) ** 3


def kernel_inception_distance(
    feat_a: np.ndarray,
    feat_b: np.ndarray,
    *,
    subsets: int = 100,
    subset_size: int = 50,
    seed: int = 0,
) -> tuple[float, float]:
    """Unbiased polynomial-kernel MMD^2 (KID). Returns (mean, std) over subsets."""
    rng = np.random.default_rng(seed)
    n = min(len(feat_a), len(feat_b), subset_size)
    if n < 2:
        return float("nan"), float("nan")
    estimates = []
    for _ in range(subsets):
        idx_a = rng.choice(len(feat_a), size=n, replace=False)
        idx_b = rng.choice(len(feat_b), size=n, replace=False)
        x, y = feat_a[idx_a], feat_b[idx_b]
        k_xx = _poly_kernel(x, x)
        k_yy = _poly_kernel(y, y)
        k_xy = _poly_kernel(x, y)
        np.fill_diagonal(k_xx, 0.0)
        np.fill_diagonal(k_yy, 0.0)
        m = n
        mmd = (
            k_xx.sum() / (m * (m - 1))
            + k_yy.sum() / (m * (m - 1))
            - 2.0 * k_xy.mean()
        )
        estimates.append(mmd)
    arr = np.asarray(estimates, dtype=np.float64)
    return float(arr.mean()), float(arr.std())
