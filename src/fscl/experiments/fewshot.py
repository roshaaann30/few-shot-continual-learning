"""Few-shot experiment: representation x adaptation method x (N-way, K-shot) x seed.

Protocol
--------
* Classes are split by MVTec category into base / val / novel (``cfg.class_split``: the
  original fixed split or a product-disjoint fold, see ``fscl.data.splits``).
* Meta-trained and supervised-transfer methods learn on base classes only; checkpoints are
  selected on validation-class episodes; fine-tuning hyper-parameters are chosen on
  validation-class episodes. Novel classes are touched only for the final evaluation.
* For each (seed, N, K) a single list of novel-class episodes is sampled and **every
  method is evaluated on exactly the same episodes** (paired comparison).
* Reported: mean accuracy with 95% CI over episodes per seed, and mean/std/t-CI over seeds,
  plus adaptation time per episode, meta-training time and peak GPU memory.
"""

from __future__ import annotations

import copy
import functools
import hashlib
import itertools
import json
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from fscl.config import (
    TUNABLE_METHODS,
    AugmentConfig,
    FewShotConfig,
    FineTuneGrid,
    MetaTrainConfig,
)
from fscl.data.episodes import Episode, EpisodeSampler
from fscl.data.splits import resolve_class_split
from fscl.experiments.common import (
    Prepared,
    checkpoint_path,
    prepare,
    prepare_views,
    save_checkpoint,
)
from fscl.fewshot import ncp
from fscl.fewshot.bank import FeatureBank
from fscl.fewshot.core import (
    embed,
    finetune_predict,
    linear_probe_predict,
    prototype_predict,
    set_bn_eval,
)
from fscl.fewshot.meta import MAMLLearner, ProtoNetLearner, episodic_accuracy, meta_train
from fscl.metrics import episode_summary, seed_summary
from fscl.models.backbones import SplitBackbone, cached_trunk_features
from fscl.tracking import RunRecord, Tracker, results_dir
from fscl.utils import Timer, get_device, long_path, peak_gpu_mb, seed_everything

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------- resume support
def _partial_path(cfg: FewShotConfig, fingerprint: str, backbone: str, seed: int) -> Path:
    """Per-seed checkpoint of results, keyed by everything that determines them.

    The key hashes the config (minus the seed list and device), the dataset fingerprint and
    the backbone, so a changed setting never reuses stale results. Seeds are independent
    (episodes and training are seeded per seed), so resuming at a seed boundary yields the
    same experiment as an uninterrupted run.
    """
    conf = cfg.model_dump(exclude={"seeds", "device"})
    key = json.dumps({"cfg": conf, "fp": fingerprint, "bb": backbone}, sort_keys=True)
    digest = hashlib.sha256(key.encode()).hexdigest()[:12]
    return results_dir() / "partial" / f"{cfg.name}-{backbone}-{digest}-s{seed}.json"


def _load_partial(path: Path) -> dict[str, Any] | None:
    path = long_path(path)
    if not path.is_file():
        return None
    try:
        data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:  # truncated write: recompute the seed
        log.warning("ignoring unreadable partial result %s: %s", path, exc)
        return None
    return data if {"train", "results", "git_commit"} <= data.keys() else None


def _save_partial(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    final = long_path(path)
    tmp = final.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, default=float), encoding="utf-8")
    tmp.replace(final)  # atomic: a crash never leaves a half-written partial


Predictor = Callable[[Episode], torch.Tensor]
PredictorFactory = Callable[[FeatureBank], Predictor]  # pool -> predictor on that pool

MAML_VARIANTS: dict[str, tuple[str, bool]] = {
    "maml": ("all", True),
    "fomaml": ("all", False),
    "anil": ("head", True),
}


# ------------------------------------------------------------------ pools and parameters
@dataclass
class Pools:
    """Base / validation / novel feature banks of one backbone (optionally augmented)."""

    base: FeatureBank
    base_y: np.ndarray
    val: FeatureBank
    val_y: np.ndarray
    novel: FeatureBank
    novel_y: np.ndarray
    groups: dict[int, str] = field(default_factory=dict)  # class label -> product

    @property
    def augmented(self) -> bool:
        return self.base.n_views > 1


def _pool_idx(p: Prepared, classes: tuple[str, ...]) -> np.ndarray:
    wanted = {p.class_names.index(c) for c in classes}
    return np.flatnonzero(np.isin(p.labels, list(wanted)))


def make_pools(p: Prepared, split: Any, device: torch.device, augment: AugmentConfig) -> Pools:
    all_views = prepare_views(p, augment, device)
    banks = {}
    for part in ("base", "val", "novel"):
        idx = _pool_idx(p, getattr(split, part))
        banks[part] = (FeatureBank.from_views(all_views, idx, device), p.labels[idx])
    groups = {i: c.split("/", 1)[0] for i, c in enumerate(p.class_names)}
    return Pools(*banks["base"], *banks["val"], *banks["novel"], groups=groups)


def default_params(meta: MetaTrainConfig, ft: FineTuneGrid | None = None) -> dict[str, dict]:
    """Hyper-parameters used when a method has no ``method_params`` entry."""
    maml = {
        "outer_lr": meta.maml_outer_lr,
        "inner_lr": meta.maml_inner_lr,
        "inner_lr_top": meta.maml_inner_lr_top,
        "inner_steps": meta.maml_inner_steps,
        "meta_batch": meta.maml_meta_batch,
        "iterations": meta.iterations,
        "weight_decay": 0.0,
    }
    return {
        "protonet_frozen": {},
        "linear_probe": {"lr": 0.1, "steps": 100, "weight_decay": 1e-3},
        "finetune": {
            "steps": 50,
            "lr_top": 1e-4,
            "lr_head": ft.lr_head if ft else 1e-2,
            "weight_decay": 0.0,
        },
        "supervised_base": {
            "lr": meta.supervised_lr,
            "epochs": meta.supervised_epochs,
            "weight_decay": 0.0,
        },
        "protonet_meta": {
            "lr": meta.protonet_lr,
            "weight_decay": 0.0,
            "iterations": meta.iterations,
            "train_shot": meta.train_shot,
        },
        "maml": maml,
        "fomaml": maml,
        "anil": {k: v for k, v in maml.items() if k != "inner_lr_top"},
        **{m: {} for m in ncp.NCP_METHODS},
    }


# ------------------------------------------------------------------ predictors
def _embedding_predictor(
    top: nn.Module,
    bank: FeatureBank,
    device: torch.device,
    method: str,
    normalize: bool = True,
    lp: dict[str, float] | None = None,
) -> Predictor:
    """Prototypes or linear probe on embeddings computed once for the whole pool.

    With an augmented bank, the support side uses every view of each support image (the
    prototypes average them; the probe trains on all of them). Queries are always plain.
    """
    emb = embed(top, bank.plain, device)
    views = None
    if bank.views is not None:
        # bank.views is dataset-wide: take this pool's rows so positions match ``emb``
        pool_views = bank.views[:, bank.rows]
        views = torch.stack([embed(top, pool_views[v], device) for v in range(bank.n_views)])

    def predict(ep: Episode) -> torch.Tensor:
        sy = ep.support_y.to(device)
        q = emb[ep.query_idx]
        if views is None:
            s = emb[ep.support_idx]
        else:
            s, sy = views[:, ep.support_idx].flatten(0, 1), sy.repeat(len(views))
        n = len(ep.classes)
        if method == "linear_probe":
            assert lp is not None
            return linear_probe_predict(
                s, sy, q, n, steps=int(lp["steps"]), lr=lp["lr"], weight_decay=lp["weight_decay"]
            )
        return prototype_predict(s, sy, q, n, normalize=normalize)

    return predict


def _finetune_predictor(
    top: nn.Module, bank: FeatureBank, device: torch.device, prm: dict[str, float], seed: int
) -> Predictor:
    gen = torch.Generator().manual_seed(seed)

    def predict(ep: Episode) -> torch.Tensor:
        return finetune_predict(
            top,
            bank.plain[ep.support_idx],
            ep.support_y,
            bank.plain[ep.query_idx],
            len(ep.classes),
            device,
            steps=int(prm["steps"]),
            lr_top=prm["lr_top"],
            lr_head=prm["lr_head"],
            weight_decay=prm["weight_decay"],
            s_views=bank.views_of(ep.support_idx) if bank.n_views > 1 else None,
            gen=gen,
        )

    return predict


def _maml_predictor(ml: MAMLLearner, bank: FeatureBank) -> Predictor:
    def predict(ep: Episode) -> torch.Tensor:
        return ml.predict(bank.plain, ep, len(ep.classes))

    return predict


def val_accuracy(
    make: PredictorFactory,
    pools: Pools,
    way: int,
    shot: int,
    n_query: int,
    episodes: int,
    sampler_seed: int,
    within_product: bool = False,
) -> float:
    """Mean accuracy on validation-category episodes (never novel classes)."""
    groups = pools.groups if within_product else None
    sampler = EpisodeSampler(pools.val_y, way, shot, n_query, seed=sampler_seed, groups=groups)
    return float(np.mean(episodic_accuracy(make(pools.val), sampler, episodes)))


# ------------------------------------------------------------------ fitting
@dataclass
class Fitted:
    make: PredictorFactory
    info: dict[str, Any] = field(default_factory=dict)
    top: nn.Module | None = None  # trained layer4 (meta/supervised methods)
    trained_state: dict[str, torch.Tensor] | None = None  # ProtoNet: best after training
    # Extra predictors evaluated as methods of their own (e.g. "maml@1500", D30).
    variants: dict[str, PredictorFactory] = field(default_factory=dict)


def _train_supervised(
    top: nn.Module,
    feats: Any,
    labels: np.ndarray,
    validate: Callable[[nn.Module], float],
    prm: dict[str, float],
    device: torch.device,
    seed: int,
    feature_dim: int,
) -> tuple[nn.Module, dict[str, Any]]:
    """Conventional supervised transfer: CE over all base classes, then prototypes."""
    model = copy.deepcopy(top).to(device)
    uniq = np.unique(labels)
    remap = {int(c): i for i, c in enumerate(uniq)}
    y = torch.as_tensor([remap[int(c)] for c in labels])
    head = nn.Linear(feature_dim, len(uniq)).to(device)
    opt = torch.optim.Adam(
        [*model.parameters(), *head.parameters()], lr=prm["lr"], weight_decay=prm["weight_decay"]
    )
    gen = torch.Generator().manual_seed(seed)
    batch = 64
    steps_per_epoch = max(1, len(y) // batch)

    def step() -> tuple[float, float]:
        model.train()
        set_bn_eval(model)
        pick = torch.randint(len(y), (batch,), generator=gen)
        logits = head(model(feats[pick].to(device).float()))
        loss = F.cross_entropy(logits, y[pick].to(device))
        opt.zero_grad()
        loss.backward()
        opt.step()
        return float(loss), 0.0

    result, state = meta_train(
        step,
        lambda: validate(model),
        model,
        int(prm["epochs"]) * steps_per_epoch,
        steps_per_epoch * 5,
    )
    model.load_state_dict(state)
    return model, {
        "best_val_acc": result.best_val_acc,
        "best_iteration": result.best_iteration,
        "train_seconds": result.train_seconds,
        "history": result.history,
    }


@dataclass
class NCPContext:
    """Per-backbone inputs of the NCP arms (fscl.fewshot.ncp), built once per run."""

    ref: ncp.NormalReference
    base_mean: torch.Tensor
    lam: dict[str, float]  # arm -> selected (or configured) shrinkage
    info: dict[str, Any]


def _ncp_val_score(
    method: str,
    lam: float,
    ctx_ref: ncp.NormalReference,
    base_mean: torch.Tensor,
    val_emb: torch.Tensor,
    val_y: np.ndarray,
    groups: dict[int, str],
) -> float:
    """Mean accuracy over within-product 4-way 1- and 5-shot validation episodes."""
    z = ncp.transform(method, val_emb, ctx_ref, lam, base_mean)
    accs = []
    for shot in (1, 5):
        sampler = EpisodeSampler(val_y, 4, shot, 5, seed=ncp.VAL_SEED, groups=groups)
        for _ in range(ncp.VAL_EPISODES):
            ep = sampler.sample()
            q_y = ep.query_y.to(z.device)
            pred = ncp.predict(
                z[ep.support_idx], ep.support_y.to(z.device), z[ep.query_idx], len(ep.classes)
            )
            accs.append(float((pred == q_y).float().mean()))
    return float(np.mean(accs))


def build_ncp_context(
    p: Prepared,
    pools: Pools,
    methods: Sequence[str],
    params: Mapping[Any, dict],
    device: torch.device,
) -> NCPContext:
    """Reference statistics, base mean, validation choice of lambda, product assignment."""
    products, images = ncp.normal_images(p.resolution)
    digest = ncp.reference_digest(ncp.normal_image_paths())
    trunk = cached_trunk_features(p.bb, images, f"{ncp.NORMAL_DIR}_{digest}_{p.resolution}", device)
    ref = ncp.build_reference(p.bb.top, trunk, products, device)
    with torch.no_grad():
        base_mean = embed(p.bb.top, pools.base.plain, device).float().mean(0)
        val_emb = embed(p.bb.top, pools.val.plain, device).float()
        novel_emb = embed(p.bb.top, pools.novel.plain, device).float()
    product_of = {i: c.split("/", 1)[0] for i, c in enumerate(p.class_names)}
    info: dict[str, Any] = {"reference_images": len(products), "reference_digest": digest}
    for part, emb, ys in (("val", val_emb, pools.val_y), ("novel", novel_emb, pools.novel_y)):
        got = [ref.products[int(i)] for i in ref.assign(emb)]
        info[f"assign_acc_{part}"] = float(
            np.mean([g == product_of[int(y)] for g, y in zip(got, ys, strict=True)])
        )
    lam: dict[str, float] = {}
    scores: dict[str, dict[str, float]] = {}
    for m in ("ncp_weight", "ncp"):
        if m not in methods:
            continue
        if "lam" in params.get(m, {}):
            lam[m] = float(params[m]["lam"])
            continue
        scores[m] = {
            str(g): _ncp_val_score(m, g, ref, base_mean, val_emb, pools.val_y, product_of)
            for g in ncp.LAMBDA_GRID
        }
        lam[m] = float(max(ncp.LAMBDA_GRID, key=lambda g: (scores[m][str(g)], -g)))
    info.update(lam=lam, lam_val_scores=scores)
    log.info("NCP context: %s", info)
    return NCPContext(ref, base_mean, lam, info)


def _ncp_predictor(
    top: nn.Module, bank: FeatureBank, device: torch.device, method: str, ctx: NCPContext
) -> Predictor:
    if bank.views is not None and bank.n_views > 1:
        raise ValueError("NCP arms are defined on plain features (no augmentation)")
    with torch.no_grad():
        emb = embed(top, bank.plain, device).float()
        z = ncp.transform(method, emb, ctx.ref, ctx.lam.get(method, 0.5), ctx.base_mean)

    def predict(ep: Episode) -> torch.Tensor:
        sy = ep.support_y.to(device)
        return ncp.predict(z[ep.support_idx], sy, z[ep.query_idx], len(ep.classes))

    return predict


def fit_method(
    method: str,
    prm: dict[str, float],
    pools: Pools,
    bb: SplitBackbone,
    device: torch.device,
    seed: int,
    meta: MetaTrainConfig,
    ncp_ctx: NCPContext | None = None,
) -> Fitted:
    """Train ``method`` on base classes (if it trains) and return a predictor factory.

    Checkpoints of iterative methods are selected on validation-category episodes at the
    training shot; novel classes are never touched here. With an augmented pool, training
    draws a random view of every image at every step.
    """
    val_way = min(5, len(np.unique(pools.val_y)))
    train_feats = pools.base.train_indexer(seed) if pools.augmented else pools.base.plain

    def validator(make: PredictorFactory, shot: int) -> Callable[[], float]:
        return lambda: val_accuracy(
            make,
            pools,
            meta.val_within_way or val_way,
            shot,
            meta.train_query,
            meta.val_episodes,
            10_000 + seed,
            within_product=meta.val_within_way > 0,
        )

    if method in ncp.NCP_METHODS:
        if ncp_ctx is None:
            raise ValueError(f"{method} needs an NCP context (build_ncp_context)")
        ctx = ncp_ctx
        return Fitted(lambda bank: _ncp_predictor(bb.top, bank, device, method, ctx))
    if method in ("protonet_frozen", "linear_probe"):
        lp = prm if method == "linear_probe" else None
        return Fitted(lambda bank: _embedding_predictor(bb.top, bank, device, method, lp=lp))
    if method == "finetune":
        return Fitted(lambda bank: _finetune_predictor(bb.top, bank, device, prm, seed))
    if method == "supervised_base":

        def sup_val(top: nn.Module) -> float:
            return validator(
                lambda bank: _embedding_predictor(top, bank, device, "protonet_frozen"),
                meta.train_shot,
            )()

        top, info = _train_supervised(
            bb.fresh_top(),
            train_feats,
            pools.base_y,
            sup_val,
            prm,
            device,
            seed,
            bb.feature_dim,
        )
        return Fitted(
            lambda bank: _embedding_predictor(top, bank, device, "protonet_frozen"), info, top
        )
    if method == "protonet_meta":
        learner = ProtoNetLearner(
            bb.fresh_top(), device, lr=prm["lr"], weight_decay=prm["weight_decay"]
        )
        shot = int(prm["train_shot"])
        sampler = EpisodeSampler(pools.base_y, val_way, shot, meta.train_query, seed)

        def pn_make(bank: FeatureBank) -> Predictor:
            return _embedding_predictor(learner.top, bank, device, "protonet", normalize=False)

        trained: dict[str, dict[str, torch.Tensor]] = {}
        res, state = meta_train(
            lambda: learner.train_step(train_feats, sampler.sample(), val_way),
            validator(pn_make, shot),
            learner.top,
            int(prm["iterations"]),
            meta.val_every,
            trained_state=trained,
            patience=meta.patience,
        )
        learner.top.load_state_dict(state)
        top = learner.top

        def make(bank: FeatureBank) -> Predictor:
            return _embedding_predictor(top, bank, device, "protonet", normalize=False)

        return Fitted(make, vars(res), top, trained.get("state"))
    if method in MAML_VARIANTS:
        inner, second = MAML_VARIANTS[method]
        ml = MAMLLearner(
            bb.fresh_top(),
            bb.feature_dim,
            val_way,
            device,
            inner=inner,
            inner_lr=prm["inner_lr"],
            inner_steps=int(prm["inner_steps"]),
            outer_lr=prm["outer_lr"],
            second_order=second,
            meta_batch=int(prm["meta_batch"]),
            inner_lr_top=prm.get("inner_lr_top", prm["inner_lr"]),
            weight_decay=prm["weight_decay"],
        )
        sampler = EpisodeSampler(pools.base_y, val_way, meta.train_shot, meta.train_query, seed)
        budget_states: dict[int, dict[str, torch.Tensor]] = {}
        res, state = meta_train(
            lambda: ml.train_step(train_feats, sampler),
            validator(lambda bank: _maml_predictor(ml, bank), meta.train_shot),
            ml.model,
            int(prm["iterations"]),
            meta.val_every,
            patience=meta.patience,
            budgets=tuple(meta.budgets),
            budget_states=budget_states,
        )
        variants: dict[str, PredictorFactory] = {}
        for b, b_state in sorted(budget_states.items()):
            variants[f"{method}@{b}"] = functools.partial(
                _maml_predictor, ml.copy_with_state(b_state)
            )
        ml.model.load_state_dict(state)
        return Fitted(
            lambda bank: _maml_predictor(ml, bank),
            {**vars(res), "peak_gpu_mb": peak_gpu_mb(reset=True)},
            ml.model,
            variants=variants,
        )
    raise ValueError(f"unknown method {method!r}")


# ------------------------------------------------------------------ runner
def run_fewshot(cfg: FewShotConfig) -> RunRecord:
    device = get_device(cfg.device)
    first = prepare(cfg.dataset, cfg.backbones[0], cfg.resolution, device)
    split = resolve_class_split(first.ds, cfg.class_split)
    record = RunRecord(
        kind="fewshot",
        name=cfg.name,
        config=cfg.model_dump(),
        dataset=cfg.dataset,
        dataset_fingerprint=first.ds.fingerprint(),
        split_ids=[split.split_id],
        seeds=list(cfg.seeds),
    )
    results: dict[str, Any] = {}
    with Tracker(record) as tracker:
        for backbone in cfg.backbones:
            p = (
                first
                if backbone == first.bb.name
                else prepare(cfg.dataset, backbone, cfg.resolution, device)
            )
            results[backbone] = _run_backbone(cfg, p, split, device, tracker, record)
        for backbone in cfg.backbones:  # run complete: per-seed partials are now redundant
            for seed in cfg.seeds:
                long_path(_partial_path(cfg, record.dataset_fingerprint, backbone, seed)).unlink(
                    missing_ok=True
                )
        record.metrics = _aggregate(results)
        record.details["per_seed"] = results
        record.details["class_split"] = {
            "name": cfg.class_split,
            "base": split.base,
            "val": split.val,
            "novel": split.novel,
        }
    return record


def _settings(cfg: FewShotConfig, p: Prepared) -> list[tuple[str, int, int, Any]]:
    groups = {i: c.split("/", 1)[0] for i, c in enumerate(p.class_names)}
    settings: list[tuple[str, int, int, Any]] = [
        (f"{n}w{k}s", n, k, None) for n, k in itertools.product(cfg.n_way, cfg.k_shot)
    ]
    if cfg.within_n_way:
        wc = cfg.within_n_way
        settings += [(f"wc{wc}w{k}s", wc, k, groups) for k in cfg.k_shot]
    if cfg.settings is not None:
        unknown = set(cfg.settings) - {s[0] for s in settings}
        if unknown:
            raise ValueError(f"settings not produced by n_way/k_shot/within_n_way: {unknown}")
        settings = [s for s in settings if s[0] in cfg.settings]
    return settings


def _select_finetune(
    cfg: FewShotConfig, pools: Pools, bb: SplitBackbone, device: torch.device, seed: int
) -> tuple[dict[str, float], dict[str, Any]]:
    """Legacy per-seed grid for fine-tuning (used only without ``method_params``)."""
    mc = cfg.meta
    val_way = min(5, len(np.unique(pools.val_y)))
    best, choice = -1.0, None
    base = default_params(mc, cfg.finetune)["finetune"]
    for steps, lr_top in itertools.product(cfg.finetune.steps, cfg.finetune.lr_top):
        prm = {**base, "steps": steps, "lr_top": lr_top}
        fitted = fit_method("finetune", prm, pools, bb, device, seed, mc)
        acc = val_accuracy(
            fitted.make,
            pools,
            val_way,
            mc.train_shot,
            mc.train_query,
            mc.val_episodes // 2,
            10_000 + seed,
        )
        if acc > best:
            best, choice = acc, prm
    assert choice is not None
    return choice, {
        "selected_steps": choice["steps"],
        "selected_lr_top": choice["lr_top"],
        "val_acc": best,
    }


def _run_backbone(
    cfg: FewShotConfig,
    p: Prepared,
    split: Any,
    device: torch.device,
    tracker: Tracker,
    record: RunRecord,
) -> dict[str, Any]:
    pools = make_pools(p, split, device, cfg.augment)
    extra = _extra_banks(cfg, p, device)
    methods = [m for m in cfg.methods if p.bb.tunable or m not in TUNABLE_METHODS]
    out: dict[str, Any] = {"methods": methods, "seeds": {}, "train": {}}
    defaults = default_params(cfg.meta, cfg.finetune)
    params = {m: {**defaults[m], **cfg.method_params.get(m, {})} for m in methods}
    out["params"] = params
    ncp_ctx = None
    if any(m in ncp.NCP_METHODS for m in methods):
        ncp_ctx = build_ncp_context(p, pools, methods, params, device)
        out["ncp"] = ncp_ctx.info

    resumed: list[int] = record.details.setdefault("resumed_seeds", {}).setdefault(p.bb.name, [])
    for seed in cfg.seeds:
        partial = _partial_path(cfg, record.dataset_fingerprint, p.bb.name, seed)
        done = _load_partial(partial)
        if done is not None:
            log.info(
                "%s seed=%d: resumed from %s (commit %s)",
                p.bb.name,
                seed,
                partial,
                done["git_commit"],
            )
            out["train"][str(seed)] = done["train"]
            out["seeds"][str(seed)] = done["results"]
            resumed.append(seed)
            continue
        seed_everything(seed)
        torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
        fitted: dict[str, Fitted] = {}
        train_info: dict[str, Any] = {}
        for m in methods:
            prm = params[m]
            if m == "finetune" and "finetune" not in cfg.method_params:
                prm, train_info[m] = _select_finetune(cfg, pools, p.bb, device, seed)
            fitted[m] = fit_method(m, prm, pools, p.bb, device, seed, cfg.meta, ncp_ctx)
            if fitted[m].info:
                train_info[m] = fitted[m].info
            for name, make in fitted[m].variants.items():
                fitted[name] = Fitted(make)
            if m == "protonet_meta":
                _save_protonet(cfg, p, split, seed, fitted[m])
        out["train"][str(seed)] = train_info

        seed_res: dict[str, Any] = {}
        targets = [("", pools.novel, pools.novel_y, _settings(cfg, p))]
        for ds_name, (bank, labels) in extra.items():
            plain = [s for s in _settings(cfg, p) if s[3] is None]
            targets.append((f"{ds_name}:", bank, labels, plain))
        for prefix, bank, labels, settings in targets:
            _evaluate(cfg, p, fitted, bank, labels, settings, prefix, seed, seed_res, tracker)
        out["seeds"][str(seed)] = seed_res
        _save_partial(
            partial,
            {"train": train_info, "results": seed_res, "git_commit": record.git_commit},
        )
    return out


def _extra_banks(
    cfg: FewShotConfig, p: Prepared, device: torch.device
) -> dict[str, tuple[FeatureBank, np.ndarray]]:
    """Cross-domain evaluation pools: every image of each ``extra_novel`` dataset."""
    out = {}
    for ds_name in cfg.extra_novel:
        q = prepare(ds_name, p.bb.name, cfg.resolution, device)
        all_idx = np.arange(len(q.labels))
        views = prepare_views(q, cfg.augment, device)
        out[ds_name] = (FeatureBank.from_views(views, all_idx, device), q.labels)
    return out


def _evaluate(
    cfg: FewShotConfig,
    p: Prepared,
    fitted: dict[str, Fitted],
    bank: FeatureBank,
    labels: np.ndarray,
    settings: list[tuple[str, int, int, Any]],
    prefix: str,
    seed: int,
    seed_res: dict[str, Any],
    tracker: Tracker,
) -> None:
    """Evaluate every fitted method on the same episodes of each setting of one pool."""
    n_classes = len(np.unique(labels))
    for base_key, n_way, k, grp in settings:
        key = prefix + base_key
        if n_way > n_classes:
            log.warning("skip %s: %d-way needs more than %d classes", key, n_way, n_classes)
            continue
        try:
            sampler = EpisodeSampler(labels, n_way, k, cfg.n_query, seed=seed, groups=grp)
        except ValueError as exc:
            log.warning("skip %s: %s", key, exc)
            continue
        episodes = [sampler.sample() for _ in range(cfg.episodes)]
        seed_res[key] = {}
        for name, f in fitted.items():
            predict = f.make(bank)
            timer = Timer()
            accs, f1s = [], []
            for ep in episodes:
                with timer.measure():
                    query_pred = predict(ep).cpu()
                accs.append(float((query_pred == ep.query_y).float().mean()))
                f1s.append(macro_f1(query_pred, ep.query_y, len(ep.classes)))
            summ = episode_summary(accs)
            seed_res[key][name] = {
                **summ.as_dict(),
                "macro_f1": float(np.mean(f1s)),
                "ms_per_episode": 1000 * timer.elapsed / len(episodes),
            }
            tracker.log_metrics({f"{p.bb.name}.{key}.{name}.acc": summ.mean}, step=seed)
            log.info(
                "%s seed=%d %s %-16s acc=%.4f +- %.4f",
                p.bb.name,
                seed,
                key,
                name,
                summ.mean,
                summ.ci95,
            )


def protonet_checkpoint(cfg_name: str, backbone: str, seed: int, trained: bool = False) -> Path:
    kind = "protonet_meta_trained" if trained else "protonet_meta"
    return checkpoint_path("fewshot", cfg_name, f"{kind}_{backbone}_s{seed}.pt")


def _save_protonet(cfg: FewShotConfig, p: Prepared, split: Any, seed: int, f: Fitted) -> None:
    assert f.top is not None
    meta = {
        "best_val_acc": f.info["best_val_acc"],
        "best_iteration": f.info["best_iteration"],
        "seed": seed,
        "backbone": p.bb.name,
        "split": split.split_id,
    }
    save_checkpoint(protonet_checkpoint(cfg.name, p.bb.name, seed), f.top, meta)
    if cfg.save_trained_checkpoints and f.trained_state is not None:
        top = p.bb.fresh_top()
        top.load_state_dict(f.trained_state)
        save_checkpoint(
            protonet_checkpoint(cfg.name, p.bb.name, seed, trained=True),
            top,
            {
                **meta,
                "best_val_acc": f.info["best_trained_val_acc"],
                "best_iteration": f.info["best_trained_iteration"],
            },
        )


def macro_f1(pred: torch.Tensor, y: torch.Tensor, n: int) -> float:
    """Macro-averaged F1 over the ``n`` episode classes (balanced queries)."""
    f1 = []
    for c in range(n):
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        f1.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1))


def _aggregate(results: dict[str, Any]) -> dict[str, Any]:
    """Mean/std/t-CI across seeds for every (backbone, setting, method)."""
    agg: dict[str, Any] = {}
    for bb, res in results.items():
        per: dict[tuple[str, str], list[float]] = {}
        for seed_res in res["seeds"].values():
            for key, methods in seed_res.items():
                for m, v in methods.items():
                    per.setdefault((key, m), []).append(v["mean"])
        for (key, m), vals in per.items():
            agg.setdefault(bb, {}).setdefault(key, {})[m] = seed_summary(vals).as_dict()
    return agg
