# Progress

_Last updated: 2026-12-14 (session 1, evening)_

## Done (verified)
- Environment audit; empty-repo start (ENGINEERING_DECISIONS D1).
- Datasets downloaded with pinned sources and manifests: MVTec AD defects (1,258 images,
  73 classes, fingerprint `98dc36e7c900abc3`), NEU-CLS (1,800 images, SHA-256 checked).
- Package `fscl`: data registry/splits/episodes/image cache, backbones with cached trunk
  features, few-shot methods, ProtoNet, MAML/FOMAML/ANIL, SimCLR, continual learner
  (ncm/finetune/replay/ewc/lwf/replay_ewc/joint), protocol + metrics, adaptive selector,
  tracking (JSON + MLflow), DB + Alembic, FastAPI, report generator, CLI.
- Quality gates: ruff (lint+format), mypy (strict defs) clean; unit + integration tests pass.
- Smoke runs on real data: few-shot smoke exposed (and fixed) MAML divergence and an
  `embed()` device bug; continual smoke ran end to end.
- Windows path-length issues worked around (venv, data, MLflow store outside repo; short run ids).

## In progress
- Hyper-parameter tuning on non-evaluation categories: continual budget/EWC λ/LwF α;
  MAML inner-loop step sizes.

## Next
1. SimCLR in-domain pre-training (`configs/ssl_simclr.yaml`).
2. `fewshot_main`, `fewshot_representations`.
3. `continual_mvtec`, `continual_neu`, `continual_mvtec_1shot`, `continual_mvtec_protoinit`.
4. `fscl report`; EXPERIMENTS.md with actual numbers; README; final evaluation.

## Known gaps
- Docker image and GitHub Actions workflow are written but **not executed** here (no Docker
  on this machine, no remote). They are validated only by review.
