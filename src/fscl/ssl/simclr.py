"""SimCLR (Chen et al., 2020) for in-domain self-supervised adaptation of ResNet-18.

Why SimCLR (and not MoCo/BYOL): the unlabelled in-domain pool is small (~1k images), so a
large negative queue (MoCo) brings little, and BYOL's benefits appear mainly at large scale
and long schedules. SimCLR is the simplest correct choice for this compute budget
(RTX 2050, 4 GB): batch 64 at 160 px with mixed precision fits in memory.

Only images of *base* categories are used, without labels, so novel categories stay
unseen. Training starts from ImageNet weights ("continued pretraining"), the realistic
industrial setting; the checkpoint is consumed by backbone id ``resnet18_simclr``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import cast

import torch
import torch.nn.functional as F
from torch import nn

from fscl.data.images import Normalize, simclr_augment
from fscl.utils import Timer

log = logging.getLogger(__name__)


def nt_xent(z1: torch.Tensor, z2: torch.Tensor, temperature: float) -> torch.Tensor:
    """Normalised-temperature cross-entropy over 2N views (positives: the other view)."""
    n = z1.shape[0]
    z = F.normalize(torch.cat([z1, z2]), dim=1)
    sim = z @ z.t() / temperature
    sim.fill_diagonal_(float("-inf"))
    targets = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, targets)


class SimCLRModel(nn.Module):
    def __init__(self, backbone: nn.Module, feat_dim: int = 512, proj_dim: int = 128) -> None:
        super().__init__()
        self.norm = Normalize()
        self.backbone = backbone
        self.backbone.fc = nn.Identity()
        self.projector = nn.Sequential(
            nn.Linear(feat_dim, feat_dim), nn.ReLU(inplace=True), nn.Linear(feat_dim, proj_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.projector(self.backbone(self.norm(x))))


@dataclass(frozen=True)
class SimCLRConfig:
    epochs: int = 60
    batch_size: int = 64
    lr: float = 3e-4
    weight_decay: float = 1e-4
    temperature: float = 0.2
    resolution: int = 160


def train_simclr(
    images: torch.Tensor, device: torch.device, cfg: SimCLRConfig, seed: int
) -> tuple[dict[str, torch.Tensor], list[float], float]:
    """Train on uint8 images ``[N,3,H,W]``. Returns (backbone state dict, losses, seconds)."""
    from torchvision.models import ResNet18_Weights, resnet18

    if len(images) < cfg.batch_size:
        raise ValueError("fewer images than one batch")
    gen = torch.Generator(device=device).manual_seed(seed)
    cpu_gen = torch.Generator().manual_seed(seed)
    model = SimCLRModel(resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = len(images) // cfg.batch_size
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.epochs * steps_per_epoch)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    timer, losses = Timer(), []
    model.train()
    with timer.measure():
        for epoch in range(cfg.epochs):
            perm = torch.randperm(len(images), generator=cpu_gen)
            ep_loss = 0.0
            for b in range(steps_per_epoch):
                x = images[perm[b * cfg.batch_size : (b + 1) * cfg.batch_size]].to(device)
                x = F.interpolate(
                    x.float() / 255.0,
                    size=cfg.resolution,
                    mode="bilinear",
                    antialias=True,
                    align_corners=False,
                )
                v1, v2 = simclr_augment(x, gen), simclr_augment(x, gen)
                with torch.autocast(
                    device.type, dtype=torch.float16, enabled=device.type == "cuda"
                ):
                    loss = nt_xent(model(v1).float(), model(v2).float(), cfg.temperature)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite SimCLR loss at epoch {epoch}")
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                ep_loss += float(loss)
            losses.append(ep_loss / steps_per_epoch)
            log.info("simclr epoch %d/%d loss %.4f", epoch + 1, cfg.epochs, losses[-1])
    state = {k: v.cpu() for k, v in model.backbone.state_dict().items()}
    return state, losses, timer.elapsed
