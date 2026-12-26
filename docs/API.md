# REST API

FastAPI service over the experiment database, plus few-shot prediction from uploaded images
(`fscl.api.app:create_app`, `fscl.api.predict`). Interactive schema at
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
| `FSCL_ARTIFACTS_DIR` | `./artifacts` | Checkpoints and stored prototype models (`prototype_models/`) |
| `FSCL_PREDICT_BACKBONE` | `resnet18_imagenet` | Embedding network for prediction |
| `FSCL_DEVICE` | `auto` | `cpu`, `cuda` or `auto` (CUDA if available); `cpu` in the Docker image |
| `FSCL_CALIBRATION` | `results/calibration/<backbone>.json` | Temperature file; without it no probabilities are returned |
| `FSCL_MAX_UPLOAD_BYTES` | `10485760` | Per-file upload limit (413 above it) |
| `FSCL_HUB_DIR` | `$FSCL_DATA_DIR/hub` | Where pretrained weights are cached (baked into the image) |

Read endpoints are open; endpoints marked 🔒 (every POST) require the key when one is
configured (401 otherwise; compared in constant time). The schema is managed with Alembic (`alembic upgrade head`).

## Security boundaries

* **No path arguments.** Experiments are started by config *name*
  (`^[a-z0-9_]{1,64}$`, resolved inside `configs/`); models are registered by a checkpoint id
  that must resolve to an existing file *inside* `artifacts/` (traversal and absolute paths are
  rejected with 422). Datasets are registered by registry name only.
* **One job at a time.** A second `POST /experiments` while one is queued or running returns 409,
  protecting the single GPU. The database enforces this (a unique `jobs.active` slot), so it
  holds even when requests arrive simultaneously.
* **Jobs run in a worker, not in the API.** The API only queues; `fscl worker` (the `worker`
  service in Docker Compose) claims jobs atomically, runs them and refreshes a heartbeat every
  15 s. A running job whose heartbeat is older than 120 s is failed as `worker lost`; queued
  and healthy running jobs survive API restarts. Without a worker, jobs stay `queued`. For a
  single-machine setup, `FSCL_EMBEDDED_WORKER=1` runs a worker thread inside the API.
* Secrets come from the environment (`.env` for Docker Compose, git-ignored).

## Endpoints

| Method | Path | Purpose | Errors |
|---|---|---|---|
| GET | `/health` | liveness | |
| GET | `/datasets` | registered datasets with fingerprint and statistics | |
| POST 🔒 | `/datasets/{name}/register` | validate a registry dataset on disk and record it | 404 unknown name, 409 invalid data |
| GET | `/experiments/configs` | configs that can run as jobs (not tuning configs) | |
| POST 🔒 | `/experiments` `{"config": "continual_smoke"}` | queue a background run → `202 {job_id}` | 404, 409 busy, 422 bad name/config, or a tuning config |
| GET | `/jobs/{job_id}` | job status (`queued`/`running`/`finished`/`failed`), run id, error, worker id, last heartbeat | 404 |
| GET | `/runs?kind=&limit=` | runs, newest first (`limit` 1–500) | |
| GET | `/runs/{run_id}` | run metadata, config, environment, git commit | 404 |
| GET | `/runs/{run_id}/metrics?method=` | flat metric rows (setting, method, key, value, CI) | 404 |
| GET | `/runs/{run_id}/history?method=&seed=` | continual learning history: per stage, strategy used, accuracy on every session's classes so far (`task_accuracies`), adaptation seconds | 404 |
| GET | `/runs/{run_id}/forgetting` | final forgetting / BWT / FWT per strategy | 400 not continual, 404 |
| GET | `/compare?key=acc&setting=&kind=` | one metric across runs and methods | |
| GET | `/models` | registered model versions | |
| POST 🔒 | `/models` `{"name","run_id","checkpoint_id","description"}` | register a checkpoint as the next version of `name` → 201 | 404 run, 422 checkpoint |
| GET | `/models/{name}/{version}` | one model version: checkpoint id, description, source run and that run's metrics | 404 |
| GET | `/predict/info` | backbone, device, whether it is loaded, calibration, upload limits | |
| POST 🔒 | `/prototype-models` (multipart: `files`, `labels`, `name`) | embed support images, store class prototypes → 201 `{model_id, classes, support_counts}` | 400/413/415 upload, 422 support set |
| GET | `/prototype-models` | stored prototype models | |
| GET | `/prototype-models/{model_id}` | one prototype model | 404, 422 malformed id |
| POST 🔒 | `/predict` (multipart: `file`, `model_id`) | classify one query image against a stored model | 400/413/415, 404 model, 409 backbone mismatch, 503 |
| POST 🔒 | `/predict/episodic` (multipart: `support_files`, `support_labels`, `query_files`) | one N-way K-shot episode in a single request, up to 64 queries | as above, 422 |

## Prediction

Method: the cosine nearest-prototype classifier (`protonet_frozen` in the study) on the
ImageNet ResNet-18. Preprocessing is the training pipeline's: RGB, whole-image bilinear resize
to 224 px (no crop), ImageNet normalisation inside the network. A prototype is the mean
L2-normalised embedding of a class's support images.

**Upload validation, in order:** empty file → 400; larger than `FSCL_MAX_UPLOAD_BYTES` → 413
(read stops at the limit); not PNG/JPEG/BMP/TIFF/WEBP → 415; sides outside 16–8192 px or more
than 40 MP → 400; `PIL.Image.verify()` integrity check, then a full decode → 400 if corrupt.
Support sets need ≥ 2 classes, one label per file, labels of 1–64 characters from
`[A-Za-z0-9_-./ ]`, at most 50 classes and 500 images (422 otherwise).

**Scores.** `cosine_similarity` is the raw similarity and is *not* a probability. `probability`
is `softmax(cosine / T)`, with `T` fitted on validation-category episodes by `fscl calibrate`
(`results/calibration/resnet18_imagenet.json`: T = 0.0437; ECE on held-out validation episodes
0.387 → 0.059; on novel categories, reported only, 0.515 → 0.074). Without that file every
`probability` is `null` and `calibration.calibrated` is `false`.
`calibration.matches_fitted_episode_size` is `false` when the request's N-way/K-shot differs
from the fitted 5-way {1, 5}-shot; probabilities are then returned but their calibration is
unverified.

**Model cache.** The backbone loads on the first prediction (lazily, so `/health` stays cheap;
about 1.5 s on CPU in the container, plus weights download outside Docker) and is reused. Prototype models
are written to `artifacts/prototype_models/<id>.pt` (id = content hash) and survive restarts;
in Docker Compose that directory is the `fscl-artifacts` volume.

Real exchange (local server, CPU, five MVTec `leather` defect types, five support images each,
query `leather/glue/007.png` not in the support set); full response in
[`examples/predict_response.json`](examples/predict_response.json):

```bash
L=~/fscl-data/raw/mvtec_ad/leather
args=(); for c in color cut fold glue poke; do for f in $(ls $L/$c | head -5); do
  args+=(-F "files=@$L/$c/$f" -F "labels=leather/$c"); done; done
curl -s -X POST localhost:8000/prototype-models -F name=leather_5shot "${args[@]}"
# {"model_id":"bd94510c5b671fa4","classes":["leather/color",...],"support_counts":{...: 5},...}
curl -s -X POST localhost:8000/predict -F model_id=bd94510c5b671fa4 -F "file=@$L/glue/007.png"
```
```json
{"model_id": "bd94510c5b671fa4", "backbone": "resnet18_imagenet", "device": "cpu",
 "predictions": [{"predicted_class": "leather/glue", "scores": [
   {"class": "leather/glue",  "cosine_similarity": 0.964468, "probability": 0.476995},
   {"class": "leather/cut",   "cosine_similarity": 0.912529, "probability": 0.14527},
   {"class": "leather/color", "cosine_similarity": 0.911448, "probability": 0.141722},
   {"class": "leather/poke",  "cosine_similarity": 0.909595, "probability": 0.135836},
   {"class": "leather/fold",  "cosine_similarity": 0.896292, "probability": 0.100177}]}],
 "calibration": {"calibrated": true, "temperature": 0.0437, "matches_fitted_episode_size": true, "...": "..."},
 "timing_ms": {"decode": 50.2, "inference": 87.0, "total": 137.2}}
```

In that session 19 of 25 held-out leather queries (5 per class) were classified correctly at
135–180 ms each on CPU. That is one illustrative episode, not an accuracy estimate; the
evaluated accuracy of this method is in EXPERIMENTS.md. Note how close the cosines are
(0.90–0.96): raw cosine says little about confidence, which is why only calibrated
probabilities are offered.

CLI equivalents: `fscl predict --support <dir with one folder per class> --query a.png b.png`
and `fscl calibrate`. `scripts/smoke_predict.py` checks a running server using only the Python
standard library (used by CI against the Docker image).

## Example

```bash
curl -s localhost:8000/runs?kind=continual | jq '.[0].run_id'
curl -s "localhost:8000/runs/<run_id>/history?method=replay&seed=0" | jq '.[] | {stage, task_accuracies}'
curl -s -X POST localhost:8000/experiments -H "X-API-Key: $FSCL_API_KEY" \
     -H 'content-type: application/json' -d '{"config":"continual_smoke"}'
```

Tests: `tests/test_platform.py` exercises every experiment/registry endpoint in-process against
a temporary SQLite database, including key enforcement, path-traversal rejection, the job
lifecycle and the busy (409) case. `tests/test_predict.py` covers prediction on CPU with a fixed
random-init backbone: valid requests and response schema, persistence across restarts, episodic
requests, calibrated vs uncalibrated scores, empty / wrong-format / corrupt / too-small /
oversized uploads, missing and malformed model ids, invalid support sets, key enforcement, and
that upload decoding equals the training decoder bit for bit.
