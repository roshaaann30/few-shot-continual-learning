# Few-Shot & Continual Learning for Industrial Defects

[![ci](https://github.com/roshaaann30/few-shot-continual-learning/actions/workflows/ci.yml/badge.svg)](https://github.com/roshaaann30/few-shot-continual-learning/actions/workflows/ci.yml)

**Question.** Can a system learn new kinds of industrial defect from a handful of labelled
images, and keep recognising the defects it learned before?

This repository answers that question experimentally on MVTec AD (73 defect types across
15 products) and NEU-CLS (6 steel-surface defects). It compares representation sources,
few-shot learners (prototypes, linear probe, fine-tuning, ProtoNet, MAML/FOMAML/ANIL),
continual-learning strategies (replay, EWC, LwF and combinations), and a meta-learned
selector that picks a strategy per learning session. Every number is reproducible from the
configs in `configs/` and every hypothesis is stated before its result.

## Key results

Full tables, significance tests and caveats: **[EXPERIMENTS.md](EXPERIMENTS.md)**.

* **Pre-registered result on five product splits.** Normal-centred prototypes (NCP), which
  re-centre and re-weight frozen features using defect-free images of the same product, beat
  plain prototypes at telling apart defects *within* a product: +2.9 points on ResNet-18 and
  +4.1 on DINO (5/5 folds each, Holm p = 0.011), with no training and no extra cost per
  episode. They are *worse* when a task mixes products (−7.5 and −3.0 points at 1 shot, 5/5
  folds), and fine-tuning is still ahead on ResNet-18. Against a **linear probe** the gain is
  small and not established (+1.0 and +1.5 points, both intervals include zero). Using normal images for this task is
  not new; see [EXPERIMENTS.md §7](EXPERIMENTS.md) for limits and prior work.
* **Fine-tuning beats prototypes on new products** (+5.8 points over the five splits, Holm
  p = 0.006).
* **ProtoNet meta-training did not help.** ProtoNet is 1.2 points below plain prototypes
  (p = 0.037), but validation kept the *untrained* weights in 22 of 25 runs, so this mostly
  compares Euclidean with cosine distance, not trained with untrained features.
* **Representation matters most.** On within-product 4-way 5-shot episodes (distinguishing
  defect types of the same product), frozen features score 42 % from a random network,
  54 % from ImageNet ResNet-18 and 66 % from self-supervised DINO ViT-S/16. DINO beats
  supervised DeiT of the same architecture in 18/18 paired comparisons.
* **In-domain self-supervision did not help:** SimCLR on the 745 base-category images
  degraded ImageNet features (17/18 comparisons).
* **Plain fine-tuning beats prototypes and every meta-learner, even at 1 shot.** With
  hyper-parameters from an equal-budget search and 10 seeds, fine-tuning the last ResNet
  stage beats frozen prototypes on all 60 paired (setting × seed) comparisons (+5.2 points),
  at ~700× the adaptation cost. ProtoNet, MAML, first-order MAML and ANIL all lose to frozen
  ImageNet prototypes (60/60); ordinary supervised training on the base categories helps
  (+1.6). With 10 seeds and 56 comparisons, Holm correction cannot reach p < 0.05 on this
  single split (floor 0.109); the five-split study above can.
* **A better backbone narrows the gaps.** On self-supervised DINO ViT-S/16 (5 seeds) every
  transfer method gains 1 to 12 points on every seed, fine-tuning's lead over prototypes
  shrinks to +1.1 points, and supervised base pre-training + prototypes becomes the best
  MVTec method at 2 ms per episode on this split (not over the five splits, §7.5). No meta-learner beats prototypes there either.
* **Augmentation is method-specific.** Image-space augmentation raises fine-tuning by up to
  6.7 points (within-product 5-shot, every seed) but lowers every prototype-based method by
  3 to 12 points, on every seed.
* **The ranking holds on an unseen domain.** The same MVTec-trained models, evaluated on
  NEU-CLS steel defects without retraining, rank the same way (fine-tuning 97.8 % at 5-way
  5-shot); first-order MAML collapses there on 8 of 10 seeds.
* **Replay stops catastrophic forgetting.** In 5-session few-shot class-incremental learning
  on MVTec, naive fine-tuning ends at 11 % accuracy (64 points forgotten); keeping two images
  per class gives 60 %, and replay+EWC 61 %, against 63 % for joint training.
* **EWC is fragile:** helpful on MVTec, no better than naive fine-tuning on NEU with the
  same tuned strength.
* **Negative result:** the adaptive per-session strategy selector always chose replay, and
  even an oracle selector gains ≤ 2 points. A fixed combination (replay+EWC) is better.
* **Negative result:** starting the continual learner from a meta-trained ProtoNet network
  lowers final accuracy for 6 of 7 strategies (−1.9 to −8.4 points, significant after Holm
  correction across 10 independent checkpoints), and which checkpoint you start from matters.

## How it works

```mermaid
flowchart LR
    D["MVTec AD / NEU-CLS<br/>pinned, fingerprinted"] --> T["frozen trunk<br/>features cached once"]
    T --> V["augmented views<br/>optional"]
    T & V --> L["learners<br/>few-shot + continual"]
    C["configs + tuned<br/>hyper-parameters"] --> L
    L --> R[("run records<br/>JSON + MLflow")]
    R --> S["statistics<br/>Wilcoxon + Holm"]
    R --> DB[("database")] --> A["FastAPI<br/>runs, jobs, /predict"]
    A -- "queue" --> W["worker process"] --> L
```

Each backbone is split into a frozen trunk, whose features are computed once and cached,
and a small tunable top (ResNet-18 `layer4`, or the last ViT block). Every method adapts
only the top and a head, on the same seeded episodes, with hyper-parameters chosen by an
equal-budget search on validation categories that are never used for testing. Component
details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quick start

```bash
# Python 3.12 + uv. On Windows keep the venv and data on short paths (MAX_PATH):
export UV_PROJECT_ENVIRONMENT="$HOME/fscl-venv" FSCL_DATA_DIR="$HOME/fscl-data"
uv sync --all-groups

uv run fscl data download mvtec_ad          # ~1.1 GB, pinned mirror revision
uv run fscl data download neu_cls
uv run fscl data download mvtec_ad_normal   # ~0.75 GB, defect-free images, fold study only
uv run pytest -m "not gpu and not data"     # unit + integration tests, CPU, ~6 min

uv run fscl run configs/continual_smoke.yaml   # minutes; exercises the whole pipeline
bash scripts/run_all.sh                        # the first studies (~5 h, RTX 2050)
bash scripts/run_mission.sh                    # tuned 10-seed studies (resumable)
bash scripts/run_folds.sh                      # pre-registered fold study (~3 GPU days, resumable)
uv run fscl report --out docs/figures          # figures + docs/figures/RESULTS.md

uv run fscl db init && uv run fscl db ingest   # load results into SQLite/PostgreSQL
uv run fscl api                                # REST API on :8000 (docs at /docs)
uv run fscl worker                             # runs queued experiment jobs
```

Docker (API + worker + PostgreSQL): `cp .env.example .env`, edit it, then `docker compose up`.
The image build, container start, health check and prediction smoke test were run locally
(Docker 29.1.3 in WSL2); see docs/REPRODUCIBILITY.md §6 for what was and was not verified.

## Repository map

| Path | Contents |
|---|---|
| `src/fscl/data` | dataset registry, pinned downloads, class/sample splits, episode sampler, image cache |
| `src/fscl/models` | backbones split into frozen trunk + tunable top (`layer4` / last ViT block), cached features |
| `src/fscl/fewshot` | prototypes, linear probe, fine-tuning, ProtoNet, MAML/FOMAML/ANIL, augmented feature bank |
| `src/fscl/continual` | class-incremental learner (NCM, fine-tune, replay, EWC, LwF, combinations), protocol |
| `src/fscl/adaptive` | session features and the meta-learned strategy selector |
| `src/fscl/ssl` | SimCLR |
| `src/fscl/metrics.py` | accuracy, forgetting, BWT/FWT, CIs, Holm adjustment |
| `src/fscl/experiments` | runners driven by YAML configs; tuning; calibration; per-seed resume |
| `src/fscl/analysis.py` | seed-level statistics, Wilcoxon + Holm, checkpoint-level variance |
| `src/fscl/tracking.py`, `db/`, `api/` | JSON + MLflow run records, SQLAlchemy/Alembic schema, FastAPI |
| `src/fscl/inference.py`, `worker.py` | prediction engine for `/predict`; job worker process |
| `src/fscl/viz/report.py` | all figures and result tables, generated from run records |
| `configs/` | one YAML per experiment; `*_smoke.yaml` for fast checks |
| `scripts/` | study-config generation from tuning results, GPU queue, smoke tests |
| `tests/` | unit, integration (end-to-end on synthetic data) and platform tests |

## Documentation

| Document | What it covers |
|---|---|
| [EXPERIMENTS.md](EXPERIMENTS.md) | results, significance, findings, negative results |
| [docs/RESEARCH.md](docs/RESEARCH.md) | hypotheses, methods, protocols, metrics, threats to validity |
| [docs/PREREGISTRATION.md](docs/PREREGISTRATION.md) | the registered fold study, its tests and every amendment |
| [docs/METHOD.md](docs/METHOD.md), [docs/SPLITS.md](docs/SPLITS.md) | normal-centred prototypes; the class splits |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | components, data flow, persistence |
| [docs/DATASETS.md](docs/DATASETS.md) | sources, licences, splits, statistics |
| [docs/MODELS.md](docs/MODELS.md) | backbones and trained artefacts, intended use, limitations |
| [docs/API.md](docs/API.md) | REST endpoints and security boundaries |
| [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) | environment, pinned data, seeds, tuning protocol |
| [ENGINEERING_DECISIONS.md](ENGINEERING_DECISIONS.md) | design decisions and bugs found by experiments |
| [CONTRIBUTING.md](CONTRIBUTING.md) | development workflow and quality gates |

## Licences

Code: MIT ([LICENSE](LICENSE)). MVTec AD is CC BY-NC-SA 4.0 (non-commercial). NEU-CLS's licence is not
stated by its distributor; treat it as research-only. Neither dataset is redistributed here;
see docs/DATASETS.md.
