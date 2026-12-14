"""Validated experiment configuration (YAML -> pydantic)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from fscl.continual.learner import STRATEGIES
from fscl.data.registry import REGISTRY
from fscl.models.backbones import BACKBONES

FewShotMethod = Literal[
    "protonet_frozen",
    "linear_probe",
    "finetune",
    "supervised_base",
    "protonet_meta",
    "maml",
    "fomaml",
    "anil",
]
TUNABLE_METHODS = {"finetune", "supervised_base", "protonet_meta", "maml", "fomaml", "anil"}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class MetaTrainConfig(_Strict):
    iterations: int = Field(1500, ge=1)
    val_every: int = Field(250, ge=1)
    val_episodes: int = Field(100, ge=10)
    train_shot: int = Field(5, ge=1)
    train_query: int = Field(3, ge=1)
    protonet_lr: float = Field(1e-4, gt=0)
    maml_outer_lr: float = Field(1e-4, gt=0)
    maml_inner_lr: float = Field(0.05, gt=0)  # head
    maml_inner_lr_top: float = Field(1e-3, gt=0)  # layer4 (pretrained)
    maml_inner_steps: int = Field(5, ge=1)
    maml_meta_batch: int = Field(2, ge=1)
    supervised_epochs: int = Field(30, ge=1)
    supervised_lr: float = Field(1e-4, gt=0)


class FineTuneGrid(_Strict):
    steps: list[int] = [25, 50, 100]
    lr_top: list[float] = [1e-4, 1e-3]
    lr_head: float = 1e-2


class FewShotConfig(_Strict):
    kind: Literal["fewshot"] = "fewshot"
    name: str
    dataset: str = "mvtec_ad"
    resolution: int = Field(224, ge=32)
    backbones: list[str]
    methods: list[FewShotMethod]
    n_way: list[int] = [5]  # mixed episodes (classes from any novel category)
    k_shot: list[int] = [1, 5, 10]
    n_query: int = Field(3, ge=1)
    # Within-category episodes: all N classes are defect types of the same product (primary
    # benchmark for fine-grained defect recognition). 0 disables them.
    within_n_way: int = Field(4, ge=0)
    episodes: int = Field(600, ge=1)
    seeds: list[int] = [0, 1, 2]
    meta: MetaTrainConfig = MetaTrainConfig()
    finetune: FineTuneGrid = FineTuneGrid()
    device: str = "auto"

    @field_validator("dataset")
    @classmethod
    def _known_dataset(cls, v: str) -> str:
        if v not in REGISTRY:
            raise ValueError(f"unknown dataset {v}")
        return v

    @field_validator("backbones")
    @classmethod
    def _known_backbones(cls, v: list[str]) -> list[str]:
        bad = [b for b in v if b not in BACKBONES]
        if bad or not v:
            raise ValueError(f"unknown/empty backbones: {bad}")
        return v

    @field_validator("n_way")
    @classmethod
    def _ways(cls, v: list[int]) -> list[int]:
        if not v or min(v) < 2:
            raise ValueError("n_way values must be >= 2")
        return v

    @field_validator("k_shot")
    @classmethod
    def _shots(cls, v: list[int]) -> list[int]:
        if not v or min(v) < 1:
            raise ValueError("k_shot values must be >= 1")
        return v


class ContinualConfig(_Strict):
    kind: Literal["continual"] = "continual"
    name: str
    dataset: str = "mvtec_ad"
    resolution: int = Field(224, ge=32)
    backbone: str = "resnet18_imagenet"
    init_top: Literal["imagenet", "protonet_meta"] = "imagenet"
    protocol: Literal["mvtec_fscil", "neu_cil"] = "mvtec_fscil"
    shots: int = Field(5, ge=1)
    min_test: int = Field(3, ge=1)
    strategies: list[str] = ["ncm", "finetune", "replay", "ewc", "lwf", "replay_ewc"]
    include_joint: bool = True
    include_adaptive: bool = False
    seeds: list[int] = [0, 1, 2, 3, 4]
    steps: int = Field(60, ge=1)
    lr_top: float = Field(1e-4, gt=0)
    lr_head: float = Field(1e-2, gt=0)
    memory_per_class: int = Field(2, ge=0)
    ewc_lambda: float = Field(100.0, ge=0)
    lwf_alpha: float = Field(1.0, ge=0)
    selector_sim_sequences: int = Field(30, ge=2)
    selector_margin: float = 0.0
    device: str = "auto"

    @field_validator("strategies")
    @classmethod
    def _known(cls, v: list[str]) -> list[str]:
        bad = [s for s in v if s not in STRATEGIES]
        if bad:
            raise ValueError(f"unknown strategies {bad}")
        return v

    @model_validator(mode="after")
    def _consistent(self) -> ContinualConfig:
        if self.backbone not in BACKBONES or not self.backbone.startswith("resnet18"):
            raise ValueError("continual learning needs a tunable resnet18_* backbone")
        if self.protocol == "neu_cil" and self.dataset != "neu_cls":
            raise ValueError("protocol neu_cil requires dataset neu_cls")
        if self.protocol == "mvtec_fscil" and self.dataset != "mvtec_ad":
            raise ValueError("protocol mvtec_fscil requires dataset mvtec_ad")
        return self


class SSLConfig(_Strict):
    kind: Literal["ssl"] = "ssl"
    name: str = "simclr_base"
    dataset: str = "mvtec_ad"
    epochs: int = Field(60, ge=1)
    batch_size: int = Field(64, ge=8)
    lr: float = Field(3e-4, gt=0)
    temperature: float = Field(0.2, gt=0)
    resolution: int = Field(160, ge=32)
    seed: int = 0
    device: str = "auto"


AnyConfig = FewShotConfig | ContinualConfig | SSLConfig


def load_config(path: str | Path) -> AnyConfig:
    raw = yaml.safe_load(Path(path).read_text())
    if not isinstance(raw, dict) or "kind" not in raw:
        raise ValueError(f"{path}: config must be a mapping with a 'kind' key")
    kinds: dict[str, type[AnyConfig]] = {
        "fewshot": FewShotConfig,
        "continual": ContinualConfig,
        "ssl": SSLConfig,
    }
    if raw["kind"] not in kinds:
        raise ValueError(f"{path}: unknown kind {raw['kind']!r}")
    return kinds[raw["kind"]].model_validate(raw)
