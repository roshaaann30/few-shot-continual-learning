# Architecture

```mermaid
flowchart TB
    subgraph inputs[Inputs]
        CFG["configs/*.yaml<br/>(strict pydantic)"]
        RAW["MVTec AD, NEU-CLS<br/>pinned downloads"]
    end
    subgraph data[data/]
        REG["registry<br/>validate + fingerprint"]
        SPL["splits<br/>base / val / novel"]
        EPI["episode sampler<br/>N-way K-shot"]
    end
    subgraph feats[features]
        TRUNK["frozen trunk<br/>ResNet-18 to layer3 or ViT blocks 1-11"]
        AUG["augmentation view bank<br/>V views per image, view 0 plain"]
        CACHE[("fp16 feature cache")]
        TOP["tunable top<br/>ResNet layer4 or last ViT block"]
    end
    subgraph learn[learners]
        FS["fewshot/<br/>prototypes, linear probe, fine-tune,<br/>ProtoNet, MAML, FOMAML, ANIL"]
        CL["continual/<br/>NCM, replay, EWC, LwF"]
        AD["adaptive/<br/>strategy selector"]
    end
    subgraph exp[experiments/]
        TUNE["tune<br/>equal-budget search"]
        RUN["fewshot / continual / ssl<br/>runners, per-seed resume"]
        CAL["calibrate<br/>temperature"]
    end
    subgraph out[records]
        JSON[("results/runs/*.json<br/>source of truth")]
        MLF[("MLflow")]
        DB[("SQLite / PostgreSQL<br/>Alembic")]
    end
    subgraph serve[serving]
        API["FastAPI<br/>runs, jobs, models, /predict"]
        WRK["fscl worker<br/>claims jobs, heartbeats"]
        RPT["analysis + report<br/>Wilcoxon, Holm, figures"]
    end
    RAW --> REG --> SPL --> EPI
    REG --> TRUNK --> CACHE
    TRUNK --> AUG --> CACHE
    CACHE --> TOP --> FS & CL
    EPI --> FS
    CL --> AD
    CFG --> TUNE --> RUN
    FS & CL & AD --> RUN
    RUN --> JSON & MLF
    JSON --> DB --> API
    JSON --> RPT
    API -- queue --> DB
    DB -- claim --> WRK --> RUN
    CAL --> API
```

The trunk is computed once per dataset and cached; everything learnable (heads and the
tunable top) trains on cached trunk outputs, which is what makes 10-seed studies with
fine-tuning and meta-learning feasible on a 4 GB GPU.

## Components

| Module | Responsibility | Key invariants |
|---|---|---|
| `data.registry` | named datasets → records `(path, label, group)`; validation; content fingerprint | only registered names are loadable; duplicates/empty/invalid labels rejected |
| `data.splits` | base/val/novel by category; per-class train/test | disjoint (asserted), order-independent, seeded, content-addressed ids |
| `data.episodes` | balanced N-way K-shot episodes | support ∩ query = ∅; same seed ⇒ same episodes for all methods |
| `data.images` | decode + resize once, cache; GPU SimCLR augmentation | decode errors raise `DatasetError` with the path |
| `data.augment` | image-space policies `none` / `basic` / `extended` (no mirroring: `metal_nut/flip` is a mirrored-nut defect) | versioned; view 0 is always the plain image |
| `models.backbones` | build backbone; split trunk/top (ResNet-18: `layer4`; ViT-S/16: last block + norm + pooling); cache trunk features and augmented views | cache key = dataset fingerprint + trunk weights digest (+ policy, views, seed); `top(trunk(x))` equals the unsplit model (tested) |
| `fewshot.bank` | feature bank shared by all methods: plain features for evaluation, a random view per image per training step | evaluation never sees augmented views |
| `fewshot.core` | episode-level adaptation | never sees query labels; originals never mutated (deep copies) |
| `fewshot.meta` | episodic meta-training with val-based checkpoint selection | non-finite loss raises; MAML gradients verified by finite differences |
| `continual.learner` | single learner state, per-session strategy | one head over all seen classes; buffer budget per class; Fisher maintained when needed |
| `continual.protocol` | sessions, accuracy matrix R, probe matrix P | R upper triangle NaN; test images never in train/buffer |
| `adaptive.selector` | meta-features, branching outcomes, ridge gain regressors | branching is side-effect free (tested) |
| `experiments.tune` | equal-budget random search per method on validation categories | same number of trials for every method; trial 0 = defaults; scoring episodes seeded apart from selection episodes |
| `experiments.calibrate` | temperature for the cosine-similarity softmax, fitted on validation episodes; ECE before/after | probabilities are `null` when no calibration file exists |
| `inference` | embedding, prototype models, scoring for the prediction API | uploads validated (size, type, decode); labels validated |
| `analysis` | per-setting summaries, paired Wilcoxon tests with Holm correction, checkpoint-level variance (H6) | the analysed unit is the seed (or the checkpoint), never the episode |
| `worker` | runs queued jobs in a separate process | atomic claim (conditional UPDATE); heartbeat every 15 s; job failed as "worker lost" after 120 s without one |
| `tracking` | run record with config, seeds, splits, env, git commit, timings | JSON is the source of truth; MLflow failures never abort a run |
| `db`, `api` | relational index of runs/metrics/stages/models; HTTP API | no endpoint takes a filesystem path; the API only queues jobs, one queued or running at a time |

## Data flow

1. `fscl data download` fetches pinned sources into `FSCL_DATA_DIR/raw` with a `SOURCE.json`.
2. `prepare()` loads the registry, decodes images once (`cache/images_*.pt`), builds the
   backbone and computes trunk features once (`cache/trunk_*.pt`, fp16). With an
   augmentation policy, `prepare_views()` also caches V augmented views per image.
3. Runners index into the cached features: few-shot pools by class split; continual sessions
   by per-class sample split.
4. All learnable adaptation touches only the `top` module (ResNet `layer4` or the last ViT
   block) and heads. Hyper-parameters come from `fscl run configs/tune_*.yaml`, whose
   `best.json` generates the study configs (`scripts/make_mission_configs.py`).
5. Results → `RunRecord` → `results/runs/<run_id>.json` (+ MLflow) → `fscl db ingest` →
   database → API; `fscl report` → `docs/figures/*.png` + `docs/figures/RESULTS.md`.

Jobs: `POST /experiments` inserts a `queued` row; a `fscl worker` process (the `worker`
service in Docker Compose, or `FSCL_EMBEDDED_WORKER=1` for a single process) claims it,
runs the config, heartbeats while it runs, and records `finished` with the run id or
`failed` with the error. Restarting the API never interrupts a job.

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
| POST | `/experiments` | queue a job from a config name (202; 409 if one is already queued or running) |
| GET | `/jobs/{id}` | job status, run id, error, worker id, last heartbeat |
| GET | `/runs`, `/runs/{id}` | run metadata (config, env, seeds, fingerprint) |
| GET | `/runs/{id}/metrics` | aggregated metrics |
| GET | `/runs/{id}/history?method=` | per-stage accuracies and strategies (learning history) |
| GET | `/runs/{id}/forgetting` | forgetting/BWT/FWT/ACC per method |
| GET | `/compare?key=&setting=` | cross-run comparison |
| GET/POST | `/models`, `/models/{name}/{version}` | model version registry (checkpoint ids confined to artifacts dir) |
| GET | `/predict/info` | backbone, device, calibration in use |
| POST/GET | `/prototype-models`, `/prototype-models/{id}` | build a prototype classifier from labelled uploads; list / inspect |
| POST | `/predict` | classify images with a stored prototype model (calibrated probabilities) |
| POST | `/predict/episodic` | one-shot request: support images + labels and query images together |

Mutating endpoints require `X-API-Key` when `FSCL_API_KEY` is set (constant-time comparison).
Details, limits and examples: [API.md](API.md). Interactive docs at `/docs`.
