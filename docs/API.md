# REST API

FastAPI service over the experiment database (`fscl.api.app:create_app`). Interactive schema at
`/docs` (Swagger) and `/openapi.json` when the server runs.

```bash
uv run fscl db init && uv run fscl db ingest     # create tables, load results/runs/*.json
FSCL_API_KEY=... uv run fscl api --port 8000
```

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `FSCL_DATABASE_URL` | `sqlite:///fscl.db` | SQLAlchemy URL; PostgreSQL in `docker-compose.yml` |
| `FSCL_API_KEY` | unset | If set, write endpoints require header `X-API-Key: <value>` |
| `FSCL_DATA_DIR` | `./data` | Dataset root (`raw/mvtec_ad`, `raw/neu_cls`) |

Read endpoints are open; endpoints marked 🔒 require the key when one is configured
(401 otherwise). The schema is managed with Alembic (`alembic upgrade head`).

## Security boundaries

* **No path arguments.** Experiments are started by config *name*
  (`^[a-z0-9_]{1,64}$`, resolved inside `configs/`); models are registered by a checkpoint id
  that must resolve to an existing file *inside* `artifacts/` (traversal and absolute paths are
  rejected with 422). Datasets are registered by registry name only.
* **One job at a time.** A second `POST /experiments` while one is queued or running returns 409,
  protecting the single GPU. The database enforces this (a unique `jobs.active` slot), so it
  holds even when requests arrive simultaneously.
* **Restart recovery.** Jobs run inside the API process, so a restart ends them. On startup the
  API marks any job still `queued`/`running` as `failed` with
  `error: "interrupted: server restarted"`; resubmit it if needed. This assumes a single
  API process.
* Secrets come from the environment (`.env` for Docker Compose, git-ignored).

## Endpoints

| Method | Path | Purpose | Errors |
|---|---|---|---|
| GET | `/health` | liveness | |
| GET | `/datasets` | registered datasets with fingerprint and statistics | |
| POST 🔒 | `/datasets/{name}/register` | validate a registry dataset on disk and record it | 404 unknown name, 409 invalid data |
| GET | `/experiments/configs` | available config names | |
| POST 🔒 | `/experiments` `{"config": "continual_smoke"}` | queue a background run → `202 {job_id}` | 404, 409 busy, 422 bad name/config |
| GET | `/jobs/{job_id}` | job status (`queued`/`running`/`finished`/`failed`), run id, error | 404 |
| GET | `/runs?kind=&limit=` | runs, newest first (`limit` 1–500) | |
| GET | `/runs/{run_id}` | run metadata, config, environment, git commit | 404 |
| GET | `/runs/{run_id}/metrics?method=` | flat metric rows (setting, method, key, value, CI) | 404 |
| GET | `/runs/{run_id}/history?method=&seed=` | continual learning history: per stage, strategy used, accuracy on every session's classes so far (`task_accuracies`), adaptation seconds | 404 |
| GET | `/runs/{run_id}/forgetting` | final forgetting / BWT / FWT per strategy | 400 not continual, 404 |
| GET | `/compare?key=acc&setting=&kind=` | one metric across runs and methods | |
| GET | `/models` | registered model versions | |
| POST 🔒 | `/models` `{"name","run_id","checkpoint_id","description"}` | register a checkpoint as the next version of `name` → 201 | 404 run, 422 checkpoint |
| GET | `/models/{name}/{version}` | one model version: checkpoint id, description, source run and that run's metrics | 404 |

## Example

```bash
curl -s localhost:8000/runs?kind=continual | jq '.[0].run_id'
curl -s "localhost:8000/runs/<run_id>/history?method=replay&seed=0" | jq '.[] | {stage, task_accuracies}'
curl -s -X POST localhost:8000/experiments -H "X-API-Key: $FSCL_API_KEY" \
     -H 'content-type: application/json' -d '{"config":"continual_smoke"}'
```

Tests: `tests/test_platform.py` exercises every endpoint in-process against a temporary
SQLite database, including key enforcement, path-traversal rejection, the job lifecycle and the busy (409) case.
