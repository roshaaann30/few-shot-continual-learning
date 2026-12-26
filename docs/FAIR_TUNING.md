# Fair-tuning follow-up: plan

**Status: not run.** The queue was started on 2026-12-26 and stopped by the project owner during
part A tuning, before any evaluation run. There are no results, so the two tuning biases below
remain limitations of the published numbers. `bash scripts/run_fair.sh` resumes it.

Written on 2026-12-26, before any run below. It is a **follow-up, not a confirmatory
pre-registration**: the original results were already known, and an audit of them (which had
computed NCP − linear probe) prompted it. The registered study and its results are unchanged.

## Why

* **Continual learning.** `steps` and `lr_top` were chosen by the accuracy of replay and then
  given to every strategy (`scripts/tune_continual.py`), which favours replay.
* **Few-shot baselines.** Linear probe, fine-tuning and supervised pre-training were tuned on
  *mixed-product* validation episodes, while the endpoint and NCP's λ use *within-product*
  episodes, which favours NCP.

## A. Continual learning

Fine-tuning, replay, EWC, LwF, replay+EWC and joint training each get 12 configurations
(trial 0 = the old shared setting), scored by their own final accuracy on sequences of MVTec
base categories, 3 seeds. NCM has nothing to tune. The search spaces are in
`scripts/tune_continual_fair.py`. The selected values are then used in the three original
protocols (MVTec 5-shot, MVTec 1-shot, NEU) with the original 10 seeds and sessions.

Tests, per protocol: paired Wilcoxon over seeds on final accuracy for EWC, LwF, replay and
replay+EWC against naive fine-tuning, and replay+EWC against replay; Holm over those 5. All
seeds share one product split, so this says nothing about other products.

## B. Few-shot baselines over five folds

The three baselines are re-tuned per fold and backbone with the original budget (10 trials)
and search spaces, now scored on within-product 4-way 1- and 5-shot validation episodes. The
supervised model's checkpoint is selected on such episodes too. Evaluation: seeds 0–4, 300
episodes, the endpoint settings only, on the same episodes as the NCP runs (checked through
identical frozen-prototype accuracies).

Primary family (fold as unit, two-sided t-test, df = 4, Holm over 4): NCP − linear probe and
NCP − fine-tune, on ResNet-18 and DINO. Everything else is descriptive.

**Not re-tuned:** ProtoNet, MAML, first-order MAML and ANIL. Their comparisons keep the
mixed-episode tuning, which stays a stated limitation.

All results are reported whatever their direction.
