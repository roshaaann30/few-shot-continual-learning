# Research design

## Motivation

In visual inspection, new defect types appear continually: a new product line, a new
supplier, a process change. Each new defect type is rare, so a labelled set of 1–10 images is
realistic. Retraining from scratch whenever one appears is slow and needs the old data. A
deployed recogniser should therefore (a) learn a new defect type from a handful of examples
and (b) keep recognising the defect types it already knows, without being told which product
an image comes from.

**Research question.** Can a machine-learning system learn previously unseen industrial defect
categories from very few labelled examples while preserving its knowledge of previously learned
categories?

## Hypotheses

| id | hypothesis | falsified if |
|---|---|---|
| H1 | Self-supervised representations transfer better to unseen defect types than supervised ones | DINO ≤ DeiT and SimCLR-in-domain ≤ ImageNet (matched architectures), at 1/5/10 shots |
| H2 | With ≤ 5 shots, prototype-based adaptation beats gradient fine-tuning | fine-tune ≥ prototypes at K ∈ {1, 5} (paired episodes) |
| H3 | Meta-learning on base categories beats plain transfer on novel categories | ProtoNet/MAML ≤ frozen prototypes / supervised transfer |
| H4 | Replay (and EWC) reduce catastrophic forgetting relative to naive fine-tuning | forgetting(replay) ≥ forgetting(finetune) |
| H5 | A meta-learned per-session strategy selector beats every fixed strategy | adaptive ≤ best fixed strategy (paired Wilcoxon over 10 seeds) |
| H6 | A meta-learned (ProtoNet) representation improves the continual learner | final acc (protonet init) ≤ (ImageNet init) |

## Methods

Reproduced (from the literature, re-implemented here): nearest-prototype classification
(Snell et al., 2017; Wang et al., 2019), logistic-regression probe (Tian et al., 2020),
fine-tuning with a cosine classifier (Chen et al., 2019), Prototypical Networks (Snell et al.,
2017), MAML (Finn et al., 2017), first-order MAML, ANIL (Raghu et al., 2020), SimCLR (Chen et
al., 2020), experience replay (Chaudhry et al., 2019), online EWC (Kirkpatrick et al., 2017;
Schwarz et al., 2018), LwF (Li & Hoiem, 2017), weight imprinting (Qi et al., 2018).

Adapted: all methods operate on a shared frozen ResNet-18 trunk with a tunable `layer4`
(compute constraint, see ENGINEERING_DECISIONS D3); MAML uses separate inner-loop step sizes
for `layer4` and the head (D5), and a zero-initialised head per episode instead of a
meta-learned head initialisation ("zeroing trick", Kao et al., 2022), so that one model serves
any N; the inner and outer loops are otherwise exact second-order MAML. EWC anchors the old
classifier rows as well as `layer4` (D13).

Original engineering contribution (not claimed as a novel algorithm): a single continual
learner state on which strategies are interchangeable per session, and a **meta-learned
strategy selector** trained by branching simulations on base categories (`fscl.adaptive`).
Whether it is useful is an empirical question answered in EXPERIMENTS.md.

## Protocols

### Few-shot (H1–H3)
* MVTec AD defect types; class split **by product category**: base (9 categories, 46 defect
  types), validation (toothbrush, wood: 6), novel (leather, metal_nut, screw, zipper: 21).
* Two episode types on novel classes, Q = 5 queries per class, 300 episodes per
  (seed, setting) × 3 seeds; the same episodes for every method:
  * **mixed** N-way K-shot (N ∈ {5, 10}): classes drawn from any novel product. Comparable
    with the usual few-shot protocol, but largely solvable by recognising the *product*
    (a randomly initialised network reaches ~70 % at 5-way 1-shot).
  * **within-product** 4-way K-shot: all four classes are defect types of one product. This
    measures defect discrimination proper and is the primary few-shot benchmark here.
* K ∈ {1, 5, 10} (classes without K + Q images are not eligible for that K).
* Learned components use base classes only; checkpoints and fine-tuning hyper-parameters
  are selected on validation episodes.

### Continual (H4–H6)
* MVTec-FSCIL: session 0 = validation categories (6 defect types), then the 4 novel
  categories one per session in seed-dependent order (T = 5 sessions, 27 classes).
  K shots per defect type; every remaining image is test data.
* NEU-CIL: NEU-CLS steel defects, 3 sessions × 2 classes, 5 shots, ≥ 295 test images/class.
* Class-incremental: one head over all classes seen so far; no task identity at test time.
* 10 seeds (session order, shot selection, initialisation); all strategies share sessions.
* Property of MVTec-FSCIL found in the results: each session is one product, and frozen
  features never confuse products, so forgetting here means losing *within-product* defect
  discrimination, not confusing old with new classes (NCM's old-session accuracy is exactly
  constant). NEU-CIL, where all classes are steel-surface defects, does not have this property.
* Significance: paired Wilcoxon signed-rank over the 10 seeds, Holm-adjusted within each run.

## Metrics
Defined with formulas in `src/fscl/metrics.py` and tested against hand-computed values:
episode accuracy with 95% CI; across-seed mean, std and t-CI; final accuracy; average
incremental accuracy; forgetting (Chaudhry et al.); backward transfer and forward transfer
(Lopez-Paz & Ranzato; FWT computed on a task-local prototype probe because it is degenerate
in class-incremental learning); adaptation time; per-episode latency; exemplar memory in
bytes; label-efficiency AUC.

## Threats to validity
* Small test sets per class in MVTec (3–25 images) → wide per-seed variance; mitigated by
  many episodes/seeds and paired tests, not eliminated.
* Images are resized to 224 px; MVTec images are 700–1024 px, so very small defects lose
  detail. All methods share this handicap.
* §1–§6 of EXPERIMENTS.md use one fixed category partition. The pre-registered study (§7)
  repeats the main few-shot comparisons over five product-disjoint folds; continual learning,
  augmentation and the DINO meta-learners were not repeated over folds.
* Five folds give a t-test 4 degrees of freedom and an exact permutation test a floor of
  p = 0.0625; the folds share base products. All 15 products come from one dataset.
* NCP was not compared with other methods that use normal images (PatchProto, Liu et al.
  2024, MVREC).
* The continual learners share a training budget (steps, `layer4` learning rate) chosen by the
  accuracy of replay, which favours replay; few-shot baselines were tuned on mixed-product episodes
  while NCP's λ was chosen on within-product ones, which favours NCP. A fairer re-tuning is planned
  but not run (docs/FAIR_TUNING.md).
* Meta-training uses 5-way 5-shot episodes only; other shot counts reuse that model.
* The MVTec copy comes from a mirror (pinned revision, file count and bytes recorded),
  not from the official download.
