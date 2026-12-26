"""Feature extractors, split into a frozen trunk and an (optionally) tunable top block.

Compute budget (4 GB VRAM) drives one design decision used throughout the project: for
ResNet-18 the trunk (stem..layer3) is always frozen and its output ``[256, 14, 14]`` is
cached once per image; only ``layer4`` (8.4M of 11.2M parameters) is ever updated by
fine-tuning, meta-learning or continual learning. This makes hundreds of episodes and
continual runs feasible while still adapting the representation. ViT-S/16 backbones are
split the same way: patch embedding and blocks 1-11 form the frozen trunk (output
``[197, 384]`` tokens, cached), the last block + final norm + class-token pooling is the
tunable top, so fine-tuning and meta-learning run on DINO and DeiT too.

Backbone ids
------------
``resnet18_imagenet``  torchvision ImageNet-1k supervised weights
``resnet18_random``    random initialisation (lower-bound control)
``resnet18_simclr``    ImageNet init + in-domain SimCLR (trained by ``fscl ssl``)
``vits16_deit``        DeiT-S/16, supervised ImageNet-1k (timm)
``vits16_dino``        ViT-S/16, DINO self-supervised on ImageNet-1k (no labels)
"""

from __future__ import annotations

import copy
import hashlib
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
from torch import nn

from fscl.data.images import Normalize
from fscl.utils import artifacts_dir, data_dir

log = logging.getLogger(__name__)

BACKBONES = (
    "resnet18_imagenet",
    "resnet18_random",
    "resnet18_simclr",
    "vits16_deit",
    "vits16_dino",
)
DINO_VITS16_URL = (
    "https://dl.fbaipublicfiles.com/dino/dino_deitsmall16_pretrain/dino_deitsmall16_pretrain.pth"
)


def simclr_checkpoint_path() -> Path:
    return artifacts_dir() / "ssl" / "resnet18_simclr.pt"


@dataclass
class SplitBackbone:
    """``trunk`` (frozen, cached) followed by ``top`` (tunable, maps trunk output -> R^d)."""

    name: str
    trunk: nn.Module
    top: nn.Module
    feature_dim: int
    tunable: bool

    def fresh_top(self) -> nn.Module:
        return copy.deepcopy(self.top)


class _ResNetTrunk(nn.Module):
    def __init__(self, net: nn.Module) -> None:
        super().__init__()
        self.norm = Normalize()
        self.body = nn.Sequential(
            *(
                cast(nn.Module, getattr(net, n))
                for n in ("conv1", "bn1", "relu", "maxpool", "layer1", "layer2", "layer3")
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(self.norm(x))


class _ResNetTop(nn.Module):
    def __init__(self, layer4: nn.Module) -> None:
        super().__init__()
        self.layer4 = layer4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.flatten(nn.functional.adaptive_avg_pool2d(self.layer4(x), 1), 1)


class _ViTTrunk(nn.Module):
    """Patch embedding + all transformer blocks but the last; output ``[B, tokens, d]``."""

    def __init__(self, vit: nn.Module) -> None:
        super().__init__()
        self.norm = Normalize()
        self.vit = vit  # its ``blocks`` already exclude the last one (see split_vit)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v: Any = self.vit  # timm VisionTransformer (untyped attributes)
        x = v.patch_embed(self.norm(x))
        x = v._pos_embed(x)
        x = v.patch_drop(x)
        x = v.norm_pre(x)
        return cast(torch.Tensor, v.blocks(x))


class _ViTTop(nn.Module):
    """Last transformer block + final norm + the model's own pooling (class token for
    DeiT/DINO): ``top(trunk(x))`` equals the unsplit model's pre-logits embedding."""

    def __init__(self, block: nn.Module, norm: nn.Module, fc_norm: nn.Module, vit: Any) -> None:
        super().__init__()
        self.block, self.norm, self.fc_norm = block, norm, fc_norm
        self.global_pool = str(vit.global_pool)
        self.num_prefix_tokens = int(vit.num_prefix_tokens)
        self.include_prefix = bool(getattr(vit, "pool_include_prefix", False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from timm.models.vision_transformer import global_pool_nlc

        x = self.norm(self.block(x))
        x = global_pool_nlc(
            x,
            pool_type=self.global_pool,
            num_prefix_tokens=self.num_prefix_tokens,
            reduce_include_prefix=self.include_prefix,
        )
        return cast(torch.Tensor, self.fc_norm(x))


def split_vit(name: str, vit: Any) -> SplitBackbone:
    """Split a timm ViT before its last block: frozen cached trunk, tunable last block."""
    if getattr(vit, "attn_pool", None) is not None:
        raise ValueError("attention-pooled ViTs are not supported")
    blocks = list(cast(nn.Sequential, vit.blocks))
    top = _ViTTop(blocks[-1], cast(nn.Module, vit.norm), cast(nn.Module, vit.fc_norm), vit)
    vit.blocks = nn.Sequential(*blocks[:-1])
    vit.norm = nn.Identity()
    vit.fc_norm = nn.Identity()
    vit.head = nn.Identity()
    return SplitBackbone(name, _ViTTrunk(vit), top, int(vit.embed_dim), True)


RANDOM_INIT_SEED = 0  # weights of ``resnet18_random``


def _resnet18(weights: str | None) -> nn.Module:
    from torchvision.models import ResNet18_Weights, resnet18

    return resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if weights == "imagenet" else None)


def build_backbone(name: str) -> SplitBackbone:
    if name not in BACKBONES:
        raise ValueError(f"unknown backbone {name!r}; choose from {BACKBONES}")
    torch.hub.set_dir(os.environ.get("FSCL_HUB_DIR") or str(data_dir() / "hub"))
    if name.startswith("resnet18"):
        if name == "resnet18_random":
            # A fixed, documented initialisation: the control must be the same network in
            # every run, independent of whatever the global RNG state is at build time.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(RANDOM_INIT_SEED)
                net = _resnet18(None)
        else:
            net = _resnet18("imagenet")
        if name == "resnet18_simclr":
            ckpt = simclr_checkpoint_path()
            if not ckpt.exists():
                raise FileNotFoundError(f"{ckpt} missing; run `fscl ssl` first")
            state = torch.load(ckpt, map_location="cpu", weights_only=True)
            missing, unexpected = net.load_state_dict(state["backbone"], strict=False)
            if [k for k in missing if not k.startswith("fc.")] or unexpected:
                raise RuntimeError(f"SimCLR checkpoint mismatch: {missing} {unexpected}")
        return SplitBackbone(
            name, _ResNetTrunk(net), _ResNetTop(cast(nn.Module, net.layer4)), 512, True
        )

    import timm

    if name == "vits16_deit":
        vit = timm.create_model("deit_small_patch16_224.fb_in1k", pretrained=True, num_classes=0)
    else:
        vit = timm.create_model("vit_small_patch16_224", pretrained=False, num_classes=0)
        state = torch.hub.load_state_dict_from_url(
            DINO_VITS16_URL, map_location="cpu", weights_only=True
        )
        vit.load_state_dict(state, strict=True)
    return split_vit(name, vit)


@torch.no_grad()
def compute_trunk_features(
    bb: SplitBackbone, images: torch.Tensor, device: torch.device, batch_size: int = 64
) -> torch.Tensor:
    """Run the frozen trunk over uint8 images; returns fp16 features on CPU."""
    trunk = bb.trunk.to(device).eval()
    out = []
    for i in range(0, len(images), batch_size):
        x = images[i : i + batch_size].to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            out.append(trunk(x).half().cpu())
    trunk.cpu()
    return torch.cat(out)


def _trunk_digest(bb: SplitBackbone) -> str:
    h = hashlib.sha256()
    for k, v in sorted(bb.trunk.state_dict().items()):
        h.update(k.encode())
        h.update(v.float().sum().item().hex().encode())
    return h.hexdigest()[:10]


@torch.no_grad()
def cached_view_features(
    bb: SplitBackbone,
    images: torch.Tensor,
    dataset_key: str,
    device: torch.device,
    policy: str,
    views: int,
    seed: int,
    batch_size: int = 64,
) -> torch.Tensor:
    """Trunk features of ``views`` augmented copies of every image: ``[views, N, ...]`` fp16.

    View 0 is the un-augmented image (identical to :func:`cached_trunk_features`); views
    ``1..views-1`` are image-space augmentations (:mod:`fscl.data.augment`) drawn from a
    generator seeded by ``(seed, view)``, so the bank is reproducible. Augmentation happens
    *before* the frozen trunk; training then samples a view per image per step, so variety
    is bounded by ``views`` (documented in ENGINEERING_DECISIONS D21).
    """
    from fscl.data.augment import AUGMENT_VERSION, augment_images

    if views < 1:
        raise ValueError("views must be >= 1")
    plain = cached_trunk_features(bb, images, dataset_key, device)
    if views == 1 or policy == "none":
        return plain.unsqueeze(0)
    name = (
        f"views_{dataset_key}_{bb.name}_{_trunk_digest(bb)}_{policy}_v{views}_s{seed}"
        f"_a{AUGMENT_VERSION}.pt"
    )
    path = data_dir() / "cache" / name
    if path.exists():
        return torch.load(path, weights_only=True)
    log.info("computing %d %s views of %s (%s)", views - 1, policy, dataset_key, bb.name)
    trunk = bb.trunk.to(device).eval()
    out = torch.empty((views, *plain.shape), dtype=torch.float16)
    out[0] = plain
    for v in range(1, views):
        gen = torch.Generator().manual_seed(seed * 1_000 + v)
        for i in range(0, len(images), batch_size):
            x = augment_images(images[i : i + batch_size].to(device), policy, gen)  # type: ignore[arg-type]
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                out[v, i : i + batch_size] = trunk(x).half().cpu()
    trunk.cpu()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, path)
    return out


def cached_trunk_features(
    bb: SplitBackbone, images: torch.Tensor, dataset_key: str, device: torch.device
) -> torch.Tensor:
    """Trunk features cached on disk, keyed by dataset fingerprint and backbone weights."""
    path = data_dir() / "cache" / f"trunk_{dataset_key}_{bb.name}_{_trunk_digest(bb)}.pt"
    if path.exists():
        return torch.load(path, weights_only=True)
    log.info("computing %s trunk features for %s", bb.name, dataset_key)
    feats = compute_trunk_features(bb, images, device)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(feats, path)
    return feats
