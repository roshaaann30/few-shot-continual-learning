# Implementation plan

Research question: *can a system learn unseen industrial defect types from very few labelled
examples while preserving knowledge of previously learned defect types?*

## Phases and acceptance criteria

| Phase | Deliverable | Acceptance check |
|---|---|---|
| 1 Audit | environment + (empty) repo audit | hardware/software recorded in ENGINEERING_DECISIONS D1 |
| 2 Foundation | registry, splits, episodes, image cache, backbones, tracking, config, CLI | unit tests; dataset stats from real data |
| 3 Algorithms | prototypes, linear probe, fine-tune, supervised transfer, ProtoNet, MAML/FOMAML/ANIL, naive/replay/EWC/LwF/NCM/joint | algorithm tests incl. MAML finite-difference gradient check, Fisher check, forgetting sanity test |
| 4 Experiments | few-shot (paired episodes, 3 seeds), representations (SSL vs supervised), continual (10 seeds) | JSON run records in `results/runs`, generated tables/figures |
| 5 Adaptive | meta-learned strategy selector vs fixed, random and oracle | paired Wilcoxon tests; honest negative result if no gain |
| 6 Platform | FastAPI + SQLAlchemy/Alembic, Docker, CI | API tests; migration up/down; image build in CI |
| 7 Hardening | lint, format, mypy, tests, dependency audit | all green, numbers in PROGRESS.md |
| 8 Evaluation | rubric self-assessment with evidence | `docs/EVALUATION.md` |

## Experiment matrix (what answers which hypothesis)

| Hypothesis | Config | Comparison |
|---|---|---|
| H1 SSL representations help few-shot | `fewshot_representations` | DINO vs DeiT (ViT-S/16, matched); SimCLR-in-domain vs ImageNet (ResNet-18, matched); random-init floor |
| H2 prototypes beat fine-tuning at 1–5 shots | `fewshot_main` | protonet_frozen / linear_probe vs finetune per K, paired episodes |
| H3 meta-learning beats transfer on unseen categories | `fewshot_main` | protonet_meta, maml, fomaml, anil vs supervised_base vs frozen |
| H4 replay/EWC reduce forgetting | `continual_mvtec`, `continual_neu` | finetune vs replay/ewc/lwf/replay_ewc vs ncm vs joint |
| H5 adaptive selection beats fixed strategies | `continual_*` with `include_adaptive` | adaptive vs best fixed, random, oracle; Wilcoxon over 10 seeds |
| H6 meta-learned representation helps continual | `continual_mvtec_protoinit` | init_top imagenet vs protonet_meta |
| Ablation: shots | `continual_mvtec_1shot` | K=1 vs K=5 |
