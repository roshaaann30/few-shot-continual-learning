"""In-domain SimCLR pre-training on unlabelled base-category images."""

from __future__ import annotations

import logging

import numpy as np
import torch

from fscl.config import SSLConfig
from fscl.data.images import load_image_tensor
from fscl.data.registry import load_dataset
from fscl.data.splits import MVTEC_CLASS_SPLIT, class_split_by_group
from fscl.models.backbones import simclr_checkpoint_path
from fscl.ssl.simclr import SimCLRConfig, train_simclr
from fscl.tracking import RunRecord, Tracker
from fscl.utils import get_device, peak_gpu_mb, seed_everything

log = logging.getLogger(__name__)


def run_ssl(cfg: SSLConfig) -> RunRecord:
    if cfg.dataset != "mvtec_ad":
        raise ValueError("SSL pre-training is defined on MVTec AD base categories")
    device = get_device(cfg.device)
    seed_everything(cfg.seed)
    ds = load_dataset(cfg.dataset)
    split = class_split_by_group(ds, MVTEC_CLASS_SPLIT)
    base = set(split.base)
    keep = np.array([r.label in base for r in ds.records])
    images = load_image_tensor(ds, 224)[torch.as_tensor(keep)]
    record = RunRecord(
        kind="ssl",
        name=cfg.name,
        config=cfg.model_dump(),
        dataset=cfg.dataset,
        dataset_fingerprint=ds.fingerprint(),
        split_ids=[split.split_id],
        seeds=[cfg.seed],
    )
    with Tracker(record) as tracker:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        state, losses, secs = train_simclr(
            images,
            device,
            SimCLRConfig(
                epochs=cfg.epochs,
                batch_size=cfg.batch_size,
                lr=cfg.lr,
                temperature=cfg.temperature,
                resolution=cfg.resolution,
            ),
            cfg.seed,
        )
        path = simclr_checkpoint_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"backbone": state, "config": cfg.model_dump(), "losses": losses}, path)
        for i, loss in enumerate(losses):
            tracker.log_metrics({"loss": loss}, step=i)
        record.metrics = {
            "final_loss": losses[-1],
            "first_loss": losses[0],
            "images": int(keep.sum()),
        }
        record.timings = {"train_seconds": secs}
        record.details = {"losses": losses, "peak_gpu_mb": peak_gpu_mb()}
        record.checkpoints = [path.as_posix()]
    return record
