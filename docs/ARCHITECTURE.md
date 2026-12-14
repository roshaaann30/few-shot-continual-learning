# Architecture

```
                      ┌──────────────────────── fscl (Python package) ────────────────────────┐
 configs/*.yaml ──►   │ config.py (pydantic, strict)                                          │
                      │      │                                                                │
 fscl data download ─►│ data/  download ─► registry (scan, validate, fingerprint)             │
                      │        splits (class split by category / per-class sample split)      │
                      │        images (decode once ─► uint8 cache)   episodes (N-way K-shot)  │
                      │      │                                                                │
                      │ models/backbones: frozen trunk ─► cached features ─► tunable top      │
                      │      │                         (ResNet-18 layer4; ViT: none)          │
                      │      ├─► fewshot/core   prototypes, linear probe, fine-tune           │
                      │      ├─► fewshot/meta   ProtoNet, MAML/FOMAML/ANIL, meta_train loop   │
                      │      ├─► ssl/simclr     in-domain SimCLR ─► resnet18_simclr backbone  │
                      │      ├─► continual/     learner (ncm/finetune/replay/ewc/lwf), protocol│
                      │      └─► adaptive/      meta-features, branching, strategy selector   │
                      │ metrics.py  (few-shot CI, ACC/AIA/forgetting/BWT/FWT)                 │
                      │ experiments/ fewshot, continual, ssl runners ─► tracking.RunRecord    │
                      │ tracking.py ─► results/runs/*.json (truth)  +  MLflow file store      │
                      │ db/ (SQLAlchemy models, ingestion)  ◄── Alembic migrations            │
                      │ api/app.py (FastAPI)  viz/report.py (figures + RESULTS.md)  cli.py    │
                      └───────────────────────────────────────────────────────────────────────┘
```

## Components

| Module | Responsibility | Key invariants |
|---|---|---|
| `data.registry` | named datasets → records `(path, label, group)`; validation; content fingerprint | only registered names are loadable; duplicates/empty/invalid labels rejected |
| `data.splits` | base/val/novel by category; per-class train/test | disjoint (asserted), order-independent, seeded, content-addressed ids |
| `data.episodes` | balanced N-way K-shot episodes | support ∩ query = ∅; same seed ⇒ same episodes for all methods |
| `data.images` | decode + resize once, cache; GPU SimCLR augmentation | decode errors raise `DatasetError` with the path |
| `models.backbones` | build backbone; split trunk/top; cache trunk features | cache key = dataset fingerprint + backbone weights hash |
| `fewshot.core` | episode-level adaptation | never sees query labels; originals never mutated (deep copies) |
| `fewshot.meta` | episodic meta-training with val-based checkpoint selection | non-finite loss raises; MAML gradients verified by finite differences |
| `continual.learner` | single learner state, per-session strategy | one head over all seen classes; buffer budget per class; Fisher maintained when needed |
| `continual.protocol` | sessions, accuracy matrix R, probe matrix P | R upper triangle NaN; test images never in train/buffer |
| `adaptive.selector` | meta-features, branching outcomes, ridge gain regressors | branching is side-effect free (tested) |
| `tracking` | run record with config, seeds, splits, env, git commit, timings | JSON is the source of truth; MLflow failures never abort a run |
| `db`, `api` | relational index of runs/metrics/stages/models; HTTP API | no endpoint takes a filesystem path; one GPU job at a time |

## Data flow

1. `fscl data download` fetches pinned sources into `FSCL_DATA_DIR/raw` with a `SOURCE.json`.
2. `prepare()` loads the registry, decodes images once (`cache/images_*.pt`), builds the
   backbone and computes trunk features once (`cache/trunk_*.pt`, fp16).
3. Runners index into the cached features: few-shot pools by class split; continual sessions
   by per-class sample split.
4. All learnable adaptation touches only the `top` module (layer4) and heads.
5. Results → `RunRecord` → `results/runs/<run_id>.json` (+ MLflow) → `fscl db ingest` →
   database → API; `fscl report` → `docs/figures/*.png` + `docs/figures/RESULTS.md`.

## Experiment lifecycle

`load_config` (strict validation) → `Tracker.__enter__` (record created, env captured,
MLflow run opened) → training with validation-based selection → evaluation on held-out
classes/images → metrics aggregated (episode CI, seed t-CI, paired tests) →
`Tracker.__exit__` writes the record with status `finished`/`failed` (+ error) atomically.
Checkpoints are written atomically (temp file + rename) with a format version; loading
an incompatible checkpoint raises `CheckpointError`.

## Persistence

* Files: raw data, caches, checkpoints (outside Git); run records (in Git, small).
* Database (SQLite default, PostgreSQL via `FSCL_DATABASE_URL`): `datasets`
  (unique name+fingerprint), `runs`, `metrics` (unique run/method/setting/key, lookup index),
  `continual_stages` (unique run/method/seed/stage), `model_versions` (unique name+version),
  `jobs`. Schema managed by Alembic (`migrations/`); ingestion is idempotent.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | liveness |
| GET | `/datasets` | registered datasets + registered version |
| POST | `/datasets/{name}/register` | scan, fingerprint and record a dataset version |
| GET | `/experiments/configs` | vetted config names |
| POST | `/experiments` | start a job from a config name (202; 409 if busy) |
| GET | `/jobs/{id}` | job status, run id, error |
| GET | `/runs`, `/runs/{id}` | run metadata (config, env, seeds, fingerprint) |
| GET | `/runs/{id}/metrics` | aggregated metrics |
| GET | `/runs/{id}/history?method=` | per-stage accuracies and strategies (learning history) |
| GET | `/runs/{id}/forgetting` | forgetting/BWT/FWT/ACC per method |
| GET | `/compare?key=&setting=` | cross-run comparison |
| GET/POST | `/models`, `/models/{name}/{version}` | model version registry (checkpoint ids confined to artifacts dir) |

Mutating endpoints require `X-API-Key` when `FSCL_API_KEY` is set. Interactive docs at `/docs`.
