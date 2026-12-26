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
    # Training-free arms of normal-centred prototypes (fscl.fewshot.ncp, PREREGISTRATION §3)
    "simpleshot",
    "ncp_global",
    "ncp_center",
    "ncp_weight",
    "ncp",
]
TUNABLE_METHODS = {"finetune", "supervised_base", "protonet_meta", "maml", "fomaml", "anil"}

# Hyper-parameters each method accepts in ``method_params`` (and that ``fscl tune`` searches).
_MAML_KEYS = (
    "outer_lr",
    "inner_lr",
    "inner_lr_top",
    "inner_steps",
    "meta_batch",
    "iterations",
    "weight_decay",
)
METHOD_PARAM_KEYS: dict[str, tuple[str, ...]] = {
    "protonet_frozen": (),
    "linear_probe": ("lr", "steps", "weight_decay"),
    "finetune": ("steps", "lr_top", "lr_head", "weight_decay"),
    "supervised_base": ("lr", "epochs", "weight_decay"),
    "protonet_meta": ("lr", "weight_decay", "iterations", "train_shot"),
    "maml": _MAML_KEYS,
    "fomaml": _MAML_KEYS,
    "anil": tuple(k for k in _MAML_KEYS if k != "inner_lr_top"),
    "simpleshot": (),
    "ncp_global": (),
    "ncp_center": (),
    # lam: variance shrinkage; omitted = selected on validation (PREREGISTRATION §3)
    "ncp_weight": ("lam",),
    "ncp": ("lam",),
}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class MetaTrainConfig(_Strict):
    iterations: int = Field(1500, ge=1)
    val_every: int = Field(250, ge=1)
    val_episodes: int = Field(100, ge=10)
    # Checkpoint selection on N-way episodes within one product (0 = mixed-product episodes).
    val_within_way: int = Field(0, ge=0)
    train_shot: int = Field(5, ge=1)
    train_query: int = Field(3, ge=1)
    # Stop meta-training after this many validations without a new best (None = never).
    patience: int | None = Field(None, ge=1)
    # Convergence study: also evaluate MAML-family methods at the best checkpoint within
    # each of these iteration budgets (as extra methods named "<method>@<budget>").
    budgets: list[int] = []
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


class AugmentConfig(_Strict):
    """Training-time image augmentation (see :mod:`fscl.data.augment`)."""

    policy: Literal["none", "basic", "extended"] = "none"
    views: int = Field(8, ge=2, le=32)  # augmented views per image in the feature bank
    seed: int = 0


def _check_method_params(params: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    for method, kv in params.items():
        if method not in METHOD_PARAM_KEYS:
            raise ValueError(f"method_params: unknown method {method!r}")
        bad = set(kv) - set(METHOD_PARAM_KEYS[method])
        if bad:
            raise ValueError(f"method_params[{method}]: unknown keys {sorted(bad)}")
        if any(not isinstance(v, int | float) or v < 0 for v in kv.values()):
            raise ValueError(f"method_params[{method}]: values must be non-negative numbers")
    return params


# Must match fscl.data.splits.CLASS_SPLITS (checked by a test).
ClassSplitName = Literal["default", "fold0", "fold1", "fold2", "fold3", "fold4"]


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
    # Per-method hyper-parameters (e.g. from ``fscl tune``). A method listed here uses these
    # values instead of the defaults above; fine-tuning then skips its per-seed grid.
    method_params: dict[str, dict[str, float]] = {}
    augment: AugmentConfig = AugmentConfig()
    # Restrict the evaluated settings (keys like "5w1s", "wc4w5s"); None = all combinations.
    settings: list[str] | None = None
    # Cross-domain evaluation: datasets whose classes are *all* novel. Methods are trained and
    # selected on MVTec base/val exactly as before; the same fitted predictors are then also
    # evaluated on episodes of these datasets (keys "<dataset>:{N}w{K}s", N-way capped by the
    # dataset's class count, no within-product settings).
    extra_novel: list[str] = []
    # Class split: the original fixed split or a product-disjoint fold (docs/SPLITS.md).
    class_split: ClassSplitName = "default"
    # Also save, per seed, the best ProtoNet checkpoint *after* training (iteration >= 1).
    save_trained_checkpoints: bool = False
    device: str = "auto"

    @field_validator("method_params")
    @classmethod
    def _method_params(cls, v: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
        return _check_method_params(v)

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


class TuneConfig(_Strict):
    """Equal-budget random search on validation categories (``fscl tune``)."""

    kind: Literal["tune"] = "tune"
    name: str
    dataset: str = "mvtec_ad"
    resolution: int = Field(224, ge=32)
    backbone: str = "resnet18_imagenet"
    methods: list[FewShotMethod]
    trials: int = Field(10, ge=1)  # configurations per method: the same for every method
    seed: int = 100  # tuning seed: disjoint from evaluation seeds
    class_split: ClassSplitName = "default"  # tune on this split's validation products
    score_shots: list[int] = [1, 5]  # validation score = mean accuracy over these K
    score_way: int = Field(5, ge=2)
    # Score trials on N-way episodes within one product (the study's endpoint); 0 = mixed.
    score_within_way: int = Field(0, ge=0)
    score_episodes: int = Field(150, ge=10)
    n_query: int = Field(5, ge=1)
    meta: MetaTrainConfig = MetaTrainConfig()
    device: str = "auto"

    @field_validator("methods")
    @classmethod
    def _tunable(cls, v: list[str]) -> list[str]:
        empty = [m for m in v if not METHOD_PARAM_KEYS[m]]
        if empty:
            raise ValueError(f"methods without hyper-parameters cannot be tuned: {empty}")
        return v


STRATEGY_PARAM_KEYS = ("steps", "lr_top", "lr_head", "ewc_lambda", "lwf_alpha")


class ContinualConfig(_Strict):
    kind: Literal["continual"] = "continual"
    name: str
    dataset: str = "mvtec_ad"
    resolution: int = Field(224, ge=32)
    backbone: str = "resnet18_imagenet"
    init_top: Literal["imagenet", "protonet_meta"] = "imagenet"
    # ProtoNet initialisation: checkpoints of the few-shot config ``init_source``; seed index
    # i uses checkpoint ``init_checkpoints[i % len]`` (several independently meta-trained
    # networks, so results are not conditional on one checkpoint). ``init_trained`` uses the
    # best checkpoint after >= 1 training iteration rather than the validation-selected one.
    init_source: str = "fewshot_main"
    init_checkpoints: list[int] = [0, 1, 2]
    init_trained: bool = False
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
    # Per-strategy values of steps, lr_top, lr_head, ewc_lambda or lwf_alpha (also "joint"),
    # e.g. from ``scripts/tune_continual_fair.py``; anything not given uses the shared value.
    strategy_params: dict[str, dict[str, float]] = {}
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

    @field_validator("strategy_params")
    @classmethod
    def _strategy_params(cls, v: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
        for strat, kv in v.items():
            if strat not in (*STRATEGIES, "joint"):
                raise ValueError(f"strategy_params: unknown strategy {strat!r}")
            if bad := set(kv) - set(STRATEGY_PARAM_KEYS):
                raise ValueError(f"strategy_params[{strat}]: unknown keys {sorted(bad)}")
            if any(x < 0 for x in kv.values()) or kv.get("steps", 1) < 1:
                raise ValueError(f"strategy_params[{strat}]: values out of range")
        return v

    @model_validator(mode="after")
    def _consistent(self) -> ContinualConfig:
        if self.strategy_params and self.include_adaptive:
            raise ValueError("the adaptive selector needs one shared setting for all strategies")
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


AnyConfig = FewShotConfig | ContinualConfig | SSLConfig | TuneConfig


def load_config(path: str | Path) -> AnyConfig:
    raw = yaml.safe_load(Path(path).read_text())
    if not isinstance(raw, dict) or "kind" not in raw:
        raise ValueError(f"{path}: config must be a mapping with a 'kind' key")
    kinds: dict[str, type[AnyConfig]] = {
        "fewshot": FewShotConfig,
        "continual": ContinualConfig,
        "ssl": SSLConfig,
        "tune": TuneConfig,
    }
    if raw["kind"] not in kinds:
        raise ValueError(f"{path}: unknown kind {raw['kind']!r}")
    return kinds[raw["kind"]].model_validate(raw)
