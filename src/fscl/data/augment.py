"""Image-space augmentation for few-shot training (never for validation or test).

Policies
--------
``none``      identity.
``basic``     random resized crop (scale 0.75-1, aspect 3/4-4/3), rotation by a multiple of
              90 degrees, brightness/contrast jitter of +-10 %.
``extended``  random resized crop (scale 0.6-1), rotation by any angle, translation up to
              8 %, brightness/contrast/saturation jitter of +-20 %, Gaussian blur (p = 0.3)
              and pixel noise (p = 0.3).

Domain constraint: **no mirroring.** MVTec's ``metal_nut/flip`` defect *is* a mirrored nut,
so a horizontal or vertical flip can turn one defect type into another. Rotations (including
the 90-degree ones) preserve chirality and are label-safe for every class used here.

Randomness comes from an explicit CPU ``torch.Generator``, so the same seed yields the same
views on CPU and GPU; the warp itself runs on whatever device the images are on.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn.functional as F

AugmentPolicy = Literal["none", "basic", "extended"]
POLICIES: tuple[str, ...] = ("none", "basic", "extended")
AUGMENT_VERSION = 1  # bump when a policy changes: invalidates cached view features


def _uniform(n: int, lo: float, hi: float, gen: torch.Generator) -> torch.Tensor:
    return lo + (hi - lo) * torch.rand(n, generator=gen)


def _gaussian_blur(x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Per-image separable Gaussian blur; ``sigma`` of 0 leaves an image unchanged."""
    radius = 3
    t = torch.arange(-radius, radius + 1, dtype=x.dtype, device=x.device)
    s = sigma.to(x.device, x.dtype).clamp(min=1e-3).view(-1, 1)
    k = torch.exp(-(t.view(1, -1) ** 2) / (2 * s**2))
    k = k / k.sum(1, keepdim=True)  # [n, 2r+1]
    n, c, h, w = x.shape
    xs = x.reshape(1, n * c, h, w)
    kh = k.repeat_interleave(c, 0).view(n * c, 1, 1, -1)
    kv = k.repeat_interleave(c, 0).view(n * c, 1, -1, 1)
    xs = F.conv2d(F.pad(xs, (radius, radius, 0, 0), mode="reflect"), kh, groups=n * c)
    xs = F.conv2d(F.pad(xs, (0, 0, radius, radius), mode="reflect"), kv, groups=n * c)
    out = xs.view(n, c, h, w)
    keep = (sigma <= 0).to(x.device).view(-1, 1, 1, 1)
    return torch.where(keep, x, out)


def augment_images(
    images: torch.Tensor, policy: AugmentPolicy, gen: torch.Generator
) -> torch.Tensor:
    """Augment a batch of images; returns float images in ``[0, 1]`` of the same size.

    ``images`` is ``uint8`` or float in ``[0, 1]``, shape ``[n, 3, H, W]``.
    """
    if policy not in POLICIES:
        raise ValueError(f"unknown augmentation policy {policy!r}; choose from {POLICIES}")
    x = images.float() / 255.0 if images.dtype == torch.uint8 else images.float()
    if policy == "none":
        return x
    n, _, h, w = x.shape
    ext = policy == "extended"

    scale = _uniform(n, 0.6 if ext else 0.75, 1.0, gen)
    log_ratio = _uniform(n, -math.log(4 / 3), math.log(4 / 3), gen)
    ratio = torch.exp(log_ratio)
    cw = torch.sqrt(scale * ratio).clamp(max=1.0)
    ch = torch.sqrt(scale / ratio).clamp(max=1.0)
    if ext:
        angle = _uniform(n, 0.0, 2 * math.pi, gen)
        tx, ty = _uniform(n, -0.08, 0.08, gen), _uniform(n, -0.08, 0.08, gen)
    else:
        angle = torch.randint(0, 4, (n,), generator=gen).float() * (math.pi / 2)
        tx = ty = torch.zeros(n)
    # Crop centre may move as far as the crop size allows (plus the extended translation).
    cx = _uniform(n, -1.0, 1.0, gen) * (1 - cw) + tx
    cy = _uniform(n, -1.0, 1.0, gen) * (1 - ch) + ty
    cos, sin = torch.cos(angle), torch.sin(angle)
    theta = torch.zeros(n, 2, 3)
    theta[:, 0, 0], theta[:, 0, 1] = cw * cos, -ch * sin
    theta[:, 1, 0], theta[:, 1, 1] = cw * sin, ch * cos
    theta[:, 0, 2], theta[:, 1, 2] = cx, cy
    grid = F.affine_grid(theta.to(x.device), [n, 3, h, w], align_corners=False)
    out = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)

    amp = 0.2 if ext else 0.1
    b = (1 + _uniform(n, -amp, amp, gen)).view(n, 1, 1, 1).to(x.device)
    c = (1 + _uniform(n, -amp, amp, gen)).view(n, 1, 1, 1).to(x.device)
    out = out * b
    mean = out.mean(dim=(1, 2, 3), keepdim=True)
    out = (out - mean) * c + mean
    if ext:
        s = (1 + _uniform(n, -amp, amp, gen)).view(n, 1, 1, 1).to(x.device)
        gray = 0.299 * out[:, 0:1] + 0.587 * out[:, 1:2] + 0.114 * out[:, 2:3]
        out = (out - gray) * s + gray
        blur_on = torch.rand(n, generator=gen) < 0.3
        sigma = torch.where(blur_on, _uniform(n, 0.3, 1.2, gen), torch.zeros(n))
        out = _gaussian_blur(out, sigma)
        noise_on = (torch.rand(n, generator=gen) < 0.3).view(n, 1, 1, 1).to(x.device)
        noise = torch.randn(x.shape, generator=gen).to(x.device) * 0.02
        out = out + noise * noise_on
    return out.clamp(0, 1)
