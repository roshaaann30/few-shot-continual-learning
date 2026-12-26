# Technical Evaluation — Few-Shot & Continual Learning Intelligence System

> **Superseded** by [docs/EVALUATION_2026-12-20.md](docs/EVALUATION_2026-12-20.md). Kept as the
> 2026-12-16 record; its scores describe the project before the 10-seed, tuning, augmentation
> and DINO studies.

_Evaluated 2026-12-16 against the "FAANG-level" rubric (10 points). Conflict of interest:
the evaluator also wrote this code, so every claim below is tied to something run or read
during this audit, and scores were set before writing the roadmap._

> **Update (2026-12-16, after this evaluation):** Fixes 1 and 2 (the two P0 job-system bugs)
> are implemented and verified: regression tests fail on the old code and pass on the new,
> and both reproductions below now behave correctly against a live server (D20). The
> scores below are the pre-fix baseline and have not been re-assessed.

## How it was verified

| Check | Result | Status |
|---|---|---|
| `pytest -m "not gpu and not data" --cov=fscl` (the CI command) | 62 passed, 218 s, **82 % line coverage** | Verified |
| `ruff check`, `ruff format --check`, `mypy` | clean | Verified |
| `pip-audit` on the locked requirements | no known vulnerabilities (CUDA torch wheels not auditable) | Partially verified |
| `alembic upgrade head` → `downgrade base` → `upgrade head` (SQLite) | clean | Verified |
| `fscl db ingest` twice | 8 records both times (idempotent) | Verified |
| API started with an API key; 17 requests probed | auth, path validation and limits correct (details §4.G) | Verified |
| Three simultaneous `POST /experiments` | **all three accepted** (rule says one) | **Bug verified** |
| Server killed mid-job, restarted | jobs stuck at running/queued; every new experiment refused (409) | **Bug verified** |
| All 7 experiment studies end to end on real data | completed on RTX 2050; numbers in EXPERIMENTS.md trace to `results/runs/` | Verified (earlier in this project) |
| Docker image build, docker-compose with PostgreSQL | Docker not installed on this machine | **Unverified** |
| GitHub Actions workflow | no remote; workflow has never run | **Unverified** |
| PostgreSQL backend | only SQLite exercised | **Unverified** |

## 1. Executive summary

**What it is.** A research system that measures how well industrial-defect classifiers
learn new defect types from 1–10 images (few-shot) and keep old ones across sessions
(continual), on MVTec AD (73 defect types) and NEU-CLS (6). Around it: a FastAPI service
for launching experiments and querying results, a SQL store with migrations, experiment
tracking and a report generator. ~4,800 lines of source, ~1,100 lines of tests.

**Maturity.** Research-grade ML with intermediate-grade production engineering.

**Biggest strengths.**
* Leakage control is real and tested: product-level class splits (`src/fscl/data/splits.py`),
  disjoint support/query sampling (`data/episodes.py`), all selection on validation
  categories only, hyper-parameters tuned on base categories only (`results/tuning/`).
* Correct implementations of non-trivial algorithms: second-order MAML through
  `torch.func.functional_call` with `create_graph=True` (`fewshot/meta.py`), online EWC with
  head-row protection and Fisher padding (`continual/learner.py`), LwF, replay, ProtoNet.
* Unusually honest research: six hypotheses stated in advance, four refuted or unsupported
  and reported as such, paired Wilcoxon tests with Holm correction, and confounds found and
  decomposed (ProtoNet distance metric vs. meta-training).

**Biggest weaknesses.**
* Two verified reliability bugs in the job system: a crash permanently blocks the API, and
  the "one job at a time" rule is not atomic.
* No inference path: nothing in the API or CLI classifies an image. The "model registry"
  stores file paths.
* Docker, compose, PostgreSQL and CI have never been executed.
* Research depth is limited by 3 few-shot seeds, one meta-trained checkpoint for H6, one
  backbone for the method study, and no data augmentation.

**Overall.** A strong research-engineering portfolio piece whose ML methodology is ahead of
its production engineering. It does not meet the 9.0 bar.

## 2. Final score

| Category | Score | Maximum |
|---|---:|---:|
| ML/AI Excellence | 1.45 | 2.0 |
| Software Engineering | 1.00 | 1.5 |
| Data Engineering | 0.75 | 1.0 |
| Testing and Reliability | 0.70 | 1.0 |
| MLOps | 0.45 | 1.0 |
| Performance | 0.50 | 0.75 |
| Security | 0.50 | 0.75 |
| Documentation | 0.45 | 0.5 |
| Innovation | 0.30 | 0.5 |
| Research Rigor | 0.75 | 1.0 |
| **TOTAL** | **6.85** | **10.0** |

**Band: 6.5–7.4, "good intermediate-level project"**, at the upper end. The ML and research
categories alone would sit in the 7.5–8.4 band; the score is pulled down by verified
reliability bugs, an absent serving path and unexecuted deployment artefacts, which the
rubric weights at 3.5 points combined (MLOps, Security, Performance, Testing).

This is lower than the 7.4 I gave in my earlier self-assessment. The difference is the two
bugs found by actually stress-testing the API today, and this rubric's heavier weighting of
production readiness.

## 3. Top 10 critical weaknesses

| # | Priority | Weakness | Evidence |
|---|---|---|---|
| 1 | **P0** | A crash or restart leaves jobs at `running`/`queued` forever; the API then refuses all experiments (409) until someone edits the database | reproduced: kill server mid-job → restart → `POST /experiments` = 409; no startup reconciliation in `api/app.py` |
| 2 | **P0** | "One job at a time" is a check-then-insert race; 3 concurrent POSTs all got 202 | `api/app.py:163-172`; reproduced |
| 3 | P1 | No inference: no `/predict`, no `fscl predict`; registry rows point at files nobody loads | `api/app.py` routes; `GET /predict` → 404 |
| 4 | P1 | Experiments run in daemon threads inside the web process: killed on shutdown, invisible across multiple uvicorn workers, GPU work in the request server | `api/app.py:172` |
| 5 | P1 | Docker/compose/PostgreSQL/CI never executed; CI triggers on pushes to `main` but the branch is `master` | `.github/workflows/ci.yml:3-5`; `git branch` |
| 6 | P1 | H6 rests on one checkpoint; few-shot uses 3 seeds; meta-learners got far less tuning than the baselines they lose to | EXPERIMENTS.md §2, §5; `configs/fewshot_main.yaml` |
| 7 | P1 | No augmentation anywhere: all adaptation trains on cached features of one fixed resize, which handicaps fine-tuning and meta-learning alike | `data/images.py:31`, `models/backbones.py` cache |
| 8 | P2 | Auth is optional and off unless `FSCL_API_KEY` is set; key compared with `!=` (not constant time); all reads public; no rate limiting | `api/app.py:50-53`; `docker-compose.yml` `${FSCL_API_KEY:-}` |
| 9 | P2 | Test gaps: SimCLR, CLI and download at 0 % coverage; no PostgreSQL, concurrency or restart tests (which is why #1 and #2 shipped) | coverage report |
| 10 | P2 | Licence contradiction: `pyproject.toml` says MIT, there is no LICENSE file, and MVTec-derived artefacts are CC BY-NC-SA | `pyproject.toml:7` |

Also noted, lower priority: GPU non-determinism (continual runs differ by up to 0.5 pts);
`create_app()` calls `create_all` even though Alembic owns the schema; `/compare` has no
pagination (132 rows today); Swagger UI loads from a CDN; the `resnet18_random` results are
not bit-reproducible (documented, D17).

## 4. Detailed technical audit

### A. ML/AI excellence — 1.45 / 2.0
**Correct.** Algorithm choice fits the problem (metric learning, fine-tuning, MAML family,
replay/EWC/LwF). Splits prevent leakage at the product level, which is the leakage that
matters for "new defect type" claims. Baselines are strong (linear probe, supervised
pre-training, NCM, joint training), and the within-product 4-way benchmark removes the
"recognise the product" shortcut that makes mixed episodes trivially easy (random network:
69.7 % on mixed 5-way 1-shot, 37.0 % on within-product 4-way 1-shot). Imbalance is handled: episodes are balanced and the
continual metrics report both mean-per-class and sample-weighted accuracy.

**Missing / weak.**
* No augmentation, because features are cached once per image (`backbones.py`). Cheap and
  reproducible, but every gradient-based method trains on 1–10 fixed vectors per class.
* Only `layer4` is trainable; no ablation of that choice.
* Meta-learners: 1,500 iterations, one learning rate each, validation curves that never
  stabilise; the baselines they lose to got a step × lr grid. The comparison is fair in
  selection protocol but not in tuning budget.
* No error analysis: per-class accuracies are stored (`per_class_acc`) but no confusion
  matrices or failure cases are reported.
* Absolute performance is modest: 61 % on within-product 4-way 5-shot for the best ResNet
  method; DINO features were never combined with the best adapter.

### B. Software engineering — 1.00 / 1.5
**Correct.** Clear package boundaries (`data`, `models`, `fewshot`, `continual`, `adaptive`,
`experiments`, `db`, `api`, `viz`). Pydantic configs with validation (`config.py`), typed
code (mypy clean), atomic checkpoint writes, transactional session scope.

**Weak.**
* Job execution is coupled to the web process (P0/P1 above).
* No service layer: route handlers query the ORM directly; fine at this size, but the job
  logic is untestable without HTTP.
* `create_app()` runs `Base.metadata.create_all` while production uses Alembic, so schema
  drift can be masked.
* Windows path-length handling (`utils.long_path`) is a correct fix but a sign that
  artefact paths are long by construction.

### C. Data engineering — 0.75 / 1.0
**Correct.** Downloads pinned to a mirror revision with SHA-256 manifests
(`data/download.py`), dataset fingerprints stored with every run, deterministic splits with
content-derived ids, feature cache keyed by dataset fingerprint + resolution.
**Weak.** Download code is untested (0 %); no corrupt-image validation pass; the image
cache is invalidated by fingerprint only, not by preprocessing version.

### D. Testing and reliability — 0.70 / 1.0
**Correct.** 62 tests, 82 % coverage, real algorithms on synthetic data (no mocks of
learners), negative API tests, migration round-trip in CI, an interruption-and-resume test
that found a real bug (D17).
**Weak.** No test for concurrent submission or restart recovery, which is how bugs #1 and #2
went unnoticed; SimCLR/CLI/download untested; SQLite only; one flaky test was found and
de-flaked during this project.

### E. MLOps — 0.45 / 1.0
**Correct.** Every run writes a JSON record (config, dataset fingerprint, git commit,
environment, per-seed results), mirrored to MLflow; model versions in SQL; configs are the
unit of reproducibility; resume at seed boundaries.
**Missing.** Serving, monitoring (`/metrics` → 404), structured request logging, any drift
check, rollback. Docker and CI are written but unexecuted.

### F. Performance — 0.50 / 0.75
**Correct.** Trunk features computed once and kept on the GPU (peak 0.74–0.90 GB on a 4 GB
card); adaptation cost measured per method (1.6 ms prototypes vs 1.2 s fine-tuning per
episode); read endpoints answered in 4–36 ms locally.
**Weak.** Single in-process worker for jobs; no pagination on `/compare`; no load test.

### G. Security — 0.50 / 0.75
**Correct (verified).** Missing or wrong key → 401; config names restricted to
`^[a-z0-9_]{1,64}$` (path traversal → 422); checkpoint ids must resolve inside `artifacts/`
(`../pyproject.toml` → 422); query limits enforced; Docker runs as non-root; compose binds
to 127.0.0.1; secrets come from `.env` (git-ignored); SQLAlchemy parameterises all queries.
**Weak.** Auth off by default; non-constant-time comparison; no rate limiting; unauthenticated
reads expose configs and environment details; licence inconsistency.

### H. Documentation — 0.45 / 0.5
Thorough and unusually honest (EXPERIMENTS.md caveats, ENGINEERING_DECISIONS D1–D19).
Slightly sprawling; README quick start uses bash syntax only.

### I. Innovation and impact — 0.30 / 0.5
The within-product benchmark and the decomposition of meta-learning failures are genuine
insights. But the task (classify the defect type of an image already known to be
defective, on two academic datasets) is a research framing; there is no deployment,
latency budget or user.

### J. Research rigour — 0.75 / 1.0
**Correct.** Pre-stated hypotheses with falsification criteria, paired designs, Holm
correction, confidence intervals, negative results reported, confounds decomposed.
**Weak.** 3 seeds for few-shot (CIs up to ±19 pts for MAML); H6 has one checkpoint; no
ablations of the shared design choices (layer4-only, imprinting, cached features); a single
backbone for the method comparison; GPU non-determinism.

## 5. Exact implementation roadmap

### Fix 1 (P0, Low) — Recover jobs after a crash
* **Why:** a single crash turns the service into a permanent 409. Any on-call engineer
  would treat this as an outage bug.
* **Files:** `src/fscl/api/app.py`, `tests/test_platform.py`.
* **Change:** on startup, mark every `queued`/`running` job as `failed` with
  `error="interrupted: server restarted"`.
```python
def _recover_orphaned_jobs() -> int:
    with session_scope() as s:
        rows = s.scalars(select(JobRow).where(JobRow.status.in_(["queued", "running"]))).all()
        for j in rows:
            j.status, j.error = "failed", "interrupted: server restarted"
        return len(rows)

def create_app() -> FastAPI:
    init_db()
    n = _recover_orphaned_jobs()
    if n:
        log.warning("marked %d interrupted job(s) as failed", n)
```
* **Expected:** after a restart the stuck jobs read `failed`, new submissions get 202.
* **Test:** insert `JobRow(status="running")`, call `create_app()`, assert status `failed`
  and that `POST /experiments` returns 202.

### Fix 2 (P0, Low) — Make "one job at a time" atomic
* **Why:** the invariant protects a single 4 GB GPU; a race breaks it.
* **Files:** `src/fscl/api/app.py`, a new Alembic migration, `tests/test_platform.py`.
* **Change:** enforce at the database level with a partial unique index (PostgreSQL and
  SQLite both support it), and translate the violation into 409.
```python
# migration 0002
op.create_index("uq_one_active_job", "jobs", ["active"], unique=True,
                sqlite_where=sa.text("status IN ('queued','running')"),
                postgresql_where=sa.text("status IN ('queued','running')"))
```
  Simplest equivalent: an `active` column constant `1`, unique where active. Catch
  `IntegrityError` on insert → `HTTPException(409)`.
* **Test:** fire 10 concurrent POSTs with `concurrent.futures` against `TestClient`;
  assert exactly one 202 and nine 409.

### Fix 3 (P1, Medium) — Move experiment execution out of the web process
* **Files:** new `src/fscl/worker.py`; `api/app.py`; `docker-compose.yml`; `cli.py`.
* **Change:** the API only inserts a `queued` row. A separate `fscl worker` process polls
  for queued jobs (`SELECT … FOR UPDATE SKIP LOCKED` on PostgreSQL; a single worker on
  SQLite), runs them, and heartbeats `updated_at`; jobs whose heartbeat is older than N
  minutes are failed. No new infrastructure (no Celery/Redis) is needed for one GPU.
* **Expected:** API restarts never kill experiments; multiple API workers are safe.
* **Test:** integration test that starts the worker in a subprocess, submits a smoke job,
  kills the API, and asserts the job still finishes.

### Fix 4 (P1, Medium) — Add an inference path
* **Files:** new `src/fscl/inference.py`; `api/app.py`; `cli.py`; `tests/test_platform.py`.
* **Change:** a `Predictor` that loads a registered model version (backbone name + `layer4`
  state + prototype/head tensor + class names, all saved by the continual runner at the end
  of a sequence) and exposes `predict(image) -> {label, scores}`. Endpoint
  `POST /models/{name}/{version}/predict` with an `UploadFile` (size-limited, PIL-validated),
  plus `fscl predict --model NAME:VERSION image.png`.
* **Expected:** the registry becomes meaningful; latency can be measured.
* **Test:** register a tiny synthetic model, post a generated PNG, assert a valid label;
  assert 413 on oversized uploads and 422 on non-images.

### Fix 5 (P1, Low) — Execute Docker and CI for real
* **Files:** `.github/workflows/ci.yml`.
* **Change:** trigger on `push: branches: [main, master]` (or rename the branch); push to
  a GitHub repository; fix whatever the first run reports. Add a compose job in CI that
  runs `docker compose up -d`, waits for `/health`, and runs the API tests against
  PostgreSQL.
* **Expected:** a green badge that means the documented deployment works.

### Fix 6 (P1, Medium) — Strengthen the research claims
* **Files:** `configs/fewshot_main.yaml`, `configs/continual_mvtec_protoinit.yaml`,
  `src/fscl/fewshot/meta.py`, EXPERIMENTS.md.
* **Change:** 5 seeds for few-shot; give ProtoNet and MAML the same small learning-rate
  grid that fine-tuning gets (selected on validation); for H6, either forbid selecting
  iteration 0 when testing "meta-trained" initialisation or train until each seed's
  checkpoint differs, and report the selection rule. Add one ablation table: trainable
  `layer3+layer4` vs `layer4` only.
* **Expected:** confidence intervals that can separate MAML variants; H6 tested on 3+
  distinct checkpoints.

### Fix 7 (P1, Medium) — Feature-space or cached-augmentation training
* **Files:** `models/backbones.py`, `experiments/common.py`.
* **Change:** cache features for M augmented views per image (e.g. M = 8 flips/rotations,
  which suit textures and industrial parts) and sample a view per step. Memory grows M×
  (about 1 GB at M = 8 for MVTec at fp16), so make M a config field.
* **Test:** unit test that two views of an image differ and that the cache key includes M.

### Fix 8 (P2, Low) — Harden authentication
* **Files:** `api/app.py`, `docker-compose.yml`.
* **Change:** `secrets.compare_digest`; refuse to start when `FSCL_ENV=production` and no
  key is set; make compose require the key (`${FSCL_API_KEY:?set in .env}`); optionally
  protect reads too. A rate limit is only worth adding if the API is exposed beyond
  localhost.

### Fix 9 (P2, Low) — Close the test gaps
* SimCLR: one CPU step on 4 synthetic images, loss finite and weights change.
* CLI: `fscl run configs/fewshot_smoke.yaml` against the synthetic fixture via
  `subprocess`.
* Download: verify checksum failure path with a local file server fixture.
* PostgreSQL: the CI compose job from Fix 5.

### Fix 10 (P2, Low) — Licence
Add a LICENSE file (MIT for the code) and a NOTICE stating that MVTec-derived artefacts are
CC BY-NC-SA 4.0 and that NEU-CLS terms are unstated by its distributor.

### Smaller items (P3)
Remove `create_all` from `create_app()` in production; paginate `/compare`; serve Swagger
assets locally; set `torch.use_deterministic_algorithms(True)` behind a config flag and
document the speed cost; add a `/metrics` Prometheus endpoint only after Fix 3 exists.

## 6. 9+ achievement plan

| Milestone | Tasks | Acceptance criteria | Depends on |
|---|---|---|---|
| **1. Critical fixes** | Fixes 1, 2, 8, 10 | restart and race tests pass; compose refuses to start without a key | — |
| **2. Engineering excellence** | Fixes 3, 9; drop `create_all` in prod | worker survives API restart in an integration test; coverage ≥ 90 %, no module at 0 % | 1 |
| **3. ML excellence** | Fixes 6, 7; DINO + fine-tuning; confusion matrices and failure gallery in the report | 5 seeds; H6 on ≥ 3 distinct checkpoints; ablation table; all numbers regenerated by `fscl report` | 1 |
| **4. Production maturity** | Fixes 4, 5; `/metrics`; structured request logs | green CI on GitHub including a PostgreSQL compose job; `/predict` p95 latency reported | 2 |
| **5. Final polish** | README with PowerShell and bash commands; one-page results summary; architecture diagram generated from code | a new user reproduces a smoke run from README alone | 1–4 |

## 7. Expected score progression (estimates, not results)

| Stage | Expected score | Conditions |
|---|---:|---|
| Current | **6.85** | verified baseline |
| After Milestone 1 | ~7.3 | both P0 bugs fixed and tested |
| After Milestone 2 | ~7.8 | worker process, coverage ≥ 90 % |
| After Milestone 3 | ~8.4 | stronger evidence, augmentation, ablations |
| After Milestone 4 | ~8.9 | serving, CI and Docker actually green |
| Final | 9.0+ possible | only after the above is independently re-verified |

## 8. Hiring-committee assessment

* **Would it impress a Google-level ML hiring committee?** The research half would: leakage
  discipline, paired statistics, and the willingness to publish refuted hypotheses are rarer
  in portfolios than any framework. The production half would draw questions; an
  interviewer who kills the server mid-job finds bug #1 in two minutes.
* **Level:** advanced in ML methodology, intermediate in production engineering.
* **Convincingly demonstrated:** experimental design, statistical testing, PyTorch
  implementation of meta-learning and continual learning, debugging (several real bugs found
  by its own tests and documented), typed Python, API design basics.
* **Gaps an interviewer would probe:** job orchestration and failure recovery, concurrency,
  model serving, running the system outside one Windows laptop, why meta-learning was given
  a smaller tuning budget than its baselines.
* **What would make it stand out:** Milestones 1 and 4 together — the same rigour applied
  to the serving path, with a reproducible `docker compose up` that runs a prediction.

## 9. Final verdict

* **Score:** 6.85 / 10.
* **Meets 9+:** no.
* **Three most important changes:** (1) crash-safe, atomic job handling in a separate
  worker; (2) an inference endpoint plus Docker and CI that have actually run green;
  (3) stronger evidence for the meta-learning claims (more seeds, matched tuning, distinct
  checkpoints).
* **Portfolio-ready:** yes, with the P0 fixes; they are small.
* **Interview-worthy:** yes, especially for Research Engineer and Applied Scientist roles.
