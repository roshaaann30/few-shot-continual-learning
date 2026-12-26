# Progress

_Last updated: 2026-12-16_

## Done (verified)
- Environment audit; empty-repo start (ENGINEERING_DECISIONS D1).
- Datasets downloaded with pinned sources and manifests: MVTec AD defects (1,258 images,
  73 classes, fingerprint `98dc36e7c900abc3`), NEU-CLS (1,800 images, SHA-256 checked).
- Package `fscl`: data registry/splits/episodes/image cache, backbones with cached trunk
  features, few-shot methods, ProtoNet, MAML/FOMAML/ANIL, SimCLR, continual learner
  (ncm/finetune/replay/ewc/lwf/replay_ewc/joint), protocol + metrics, adaptive selector,
  tracking (JSON + MLflow), DB + Alembic, FastAPI, report generator, CLI.
- Hyper-parameter tuning on non-evaluation categories only (`results/tuning/`): continual
  steps/learning rate/EWC λ/LwF α; MAML inner-loop step sizes.
- All studies run to completion: `ssl_simclr`, `fewshot_representations`, `fewshot_main`,
  `continual_mvtec`, `continual_neu`, `continual_mvtec_1shot`, `continual_mvtec_protoinit`.
  `fscl report` regenerated `docs/figures/`; EXPERIMENTS.md, README and the model card hold
  the numbers, each checked against the run records.
- Few-shot runs resume per seed after an interruption (tested); results, checkpoints and
  report files are written through `long_path()` so deep checkouts on Windows do not hit
  MAX_PATH (two real crashes, both fixed and tested).
- Quality gates: ruff (lint + format), mypy clean; unit + integration tests pass;
  pip-audit reports no known vulnerabilities (CUDA torch builds cannot be audited).

## Known gaps
- Docker image and GitHub Actions workflow are written but **not executed** here (no Docker
  on this machine, no remote). They are validated only by review.
- H6 rests on a single meta-trained checkpoint (EXPERIMENTS.md §5).
- The `resnet18_random` representation results predate the seeded initialisation (D17) and
  will not reproduce bit-for-bit.
- Continual runs on GPU are not bit-deterministic (differences up to 0.5 pts observed
  between identical configurations).
