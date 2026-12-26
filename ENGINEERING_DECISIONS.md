# Engineering decisions

Each entry: decision, alternatives considered, reason. Ordered by impact.

## D1. Starting point: empty repository
No pre-existing code was available (the owner chose "start from scratch"); the audit phase therefore
consisted of an environment audit: Windows 11, i5-12450H, 16 GB RAM, RTX 2050 **4 GB VRAM**,
CUDA driver 621 (CUDA 12.x), Python 3.12 (via uv), 73 GB free disk.

## D2. Datasets
* **MVTec AD, anomalous test images only (73 defect types, 1,258 images)** is the primary
  benchmark. Classes = (category, defect type). This is naturally a few-shot problem
  (8–30 images per class) and its 15 categories give a principled unit for leakage-free
  base/val/novel splitting. Normal ("good") images are not used: the research question is
  *which defect* (recognition), not *whether a defect* (anomaly detection).
  Source: Hugging Face mirror `foersben/mvtec-ad`, pinned to revision `c75b3961…` (licence
  CC BY-NC-SA 4.0 permits redistribution with attribution, non-commercial). The official
  MVTec download requires accepting terms on mvtec.com, which an automated agent must not do.
* **NEU-CLS** (6 steel defect classes × 300) supports a second, cross-domain continual
  protocol with enough test images per class for low-variance estimates.
* Rejected: Omniglot/miniImageNet/CIFAR-100. They would answer generic few-shot questions,
  not the industrial one, and would multiply compute without strengthening the core claim.

## D3. Fixed frozen trunk + tunable `layer4`
With 4 GB VRAM, back-propagating through the full ResNet-18 for thousands of episodes,
second-order MAML and dozens of continual runs is not feasible. The trunk (stem→layer3) is
frozen; its 256×14×14 output is cached once per image (fp16, ~100 KB/image). Every method that
adapts the representation (fine-tuning, ProtoNet/MAML meta-training, supervised transfer,
continual strategies) adapts **the same `layer4` block (8.4 M of 11.7 M parameters)**, so
comparisons are fair. Cost: no pixel-level augmentation during adaptation. ViT backbones are
evaluated as frozen extractors only.

## D4. BatchNorm statistics frozen during adaptation
Support sets of 5–50 images yield meaningless batch statistics; all adaptation runs BN in
eval mode (`set_bn_eval`). This also makes MAML's `functional_call` stateless.

## D5. MAML variants
Exact second-order MAML (inner loop over `layer4` + head), first-order MAML and ANIL
(inner loop over the head only) share one implementation (`torch.func.functional_call`).
Gradient correctness is verified against central finite differences in float64
(`tests/test_fewshot.py`). Meta-training uses 5-way 5-shot episodes; other shot counts are
evaluated with the 5-shot-trained model (documented; avoids 3× training cost).

## D6. Model selection only on validation categories
Checkpoints (meta-training, supervised transfer) and fine-tuning hyper-parameters are chosen
on episodes from the validation categories (toothbrush, wood). Novel categories (leather,
metal_nut, screw, zipper) are only used for final evaluation. Every method sees the **same
600 episodes** per (seed, N, K) → paired comparisons.

## D7. Continual protocol: few-shot class-incremental, single head
Industrially, new product lines with new defect types arrive over time, each with few labelled
examples, and the deployed model must recognise *all* defect types without being told the
product (class-incremental). Task-incremental evaluation would be unrealistically easy.
Sessions: [val categories] → leather → metal_nut → screw → zipper (order permuted per seed).
Base categories are reserved for learning the representation and the strategy selector, so
**no learned component has seen any evaluation category**.

## D8. One learner state, interchangeable strategies
`ContinualLearner` keeps one state (layer4, growing cosine head, exemplar buffer, online-EWC
Fisher). Strategies differ only in how a session updates it. This is what makes per-session
adaptive strategy selection possible and keeps fixed-strategy baselines identical in every
other respect (same imprinting, steps, learning rates, buffer budget).

## D9. Adaptive selector = meta-learned gain regressor, not rules
Hand-written if/else rules were rejected. The selector regresses each strategy's accuracy
gain over prototype-only updating from 7 meta-features, trained by *branching simulations*
on base categories. It is compared against every fixed strategy, a random selector and a
greedy hindsight oracle (upper bound of any one-step selector).

## D10. Persistence: JSON records + SQLite/PostgreSQL
JSON run records (`results/runs`) are the source of truth (diffable, versioned, consumed by
the report generator). The relational DB (SQLite locally, PostgreSQL in Docker) indexes them
for the API's cross-run queries; Alembic manages the schema. MLflow (local file store) is the
browsable tracker; it is optional at runtime so tracking can never break an experiment.

## D11. Data outside the repository
Raw data and caches live in `FSCL_DATA_DIR` (default `~/fscl-data`). Besides keeping Git
clean, this is required on Windows, where deep repository paths exceed MAX_PATH.

## D12. SimCLR for in-domain SSL
The unlabelled in-domain pool is ~0.8 k images. MoCo's queue and BYOL's long schedules bring
little at this scale; SimCLR (from ImageNet init, 160 px, batch 64, AMP) fits in 4 GB.
DINO ViT-S/16 vs DeiT-S/16 gives an architecture-matched off-the-shelf SSL comparison.

## D13. EWC protects the classifier head as well as `layer4` (found by experiment)
First implementation anchored only `layer4`. Tuning on base categories gave a flat 6–7 %
final accuracy for λ ∈ [10, 10⁹] – identical to naive fine-tuning. Diagnosis: the empirical
Fisher is tiny (mean 7·10⁻⁹, the support set is fitted almost perfectly), and, decisively,
even λ = 10⁹ (which freezes `layer4`) did not help, so forgetting was **head-driven** (old
class rows receive only "push-away" gradients from new-class data). Anchoring the old head
rows too raised EWC to 51.7 % at λ = 10⁸ (replay: 53.4 %). Both grids are kept in
`results/tuning/continual.json`.

## D14. Hyper-parameters tuned only on non-evaluation data
* Continual: shared budget (30 steps, lr 1e-4 for `layer4`, 1e-2 head) chosen by replay on
  base-category sequences; EWC λ = 10⁸ and LwF α = 2 chosen per strategy on the same data.
* MAML: inner-loop step sizes chosen on validation categories (`scripts/tune_maml.py`).
* Fine-tuning baseline: steps and learning rate chosen on validation episodes inside each run.

## D15. Cached features live on the GPU; learner copies share them
Profiling showed ~35 % of a continual run spent on host→device copies. The trunk features
(~130 MB for MVTec) are moved to the GPU once, and `ContinualLearner.__deepcopy__` shares
this read-only store so that branching (selector, oracle) does not duplicate it.

## D16. Few-shot runs resume at seed boundaries
After each seed the runner writes its results atomically to `results/partial/`, keyed by a
hash of the config (minus seeds/device), dataset fingerprint and backbone. A restarted run
reuses finished seeds (recorded in `details.resumed_seeds`, with the commit that produced them)
and deletes the partials when complete. `test_fewshot_runner_resumes_after_interruption` kills a
run after seed 0 and checks the resumed result equals an uninterrupted one.

## D17. `resnet18_random` has a fixed initialisation (bug found by the resume test)
The random-init control drew its weights from the global RNG at build time, so it was a
different network in every run. It is now built under `torch.manual_seed(0)` in a forked RNG.
The `fewshot_representations` results produced before this fix used one (unrecorded) random
initialisation; they are a valid sample of a random network but not bit-for-bit reproducible.

## D18. Long paths on Windows go through `long_path()`
Two full runs crashed with a `FileNotFoundError` on write, once for a per-seed partial and
once when MLflow copied a run record: the absolute paths reached 260 characters, Windows'
MAX_PATH, in this deeply nested checkout. Enabling `LongPathsEnabled` is a system setting we
do not change for the user. Instead `fscl.utils.long_path()` adds the `\?\` extended-length
prefix to paths of 240+ characters, and every write and read under `results/`, checkpoints
and report figures goes through it. The MLflow mirror is also wrapped so that it can never
fail a run whose JSON record has already been saved.

## D19. Meta-learner checkpoint selection may keep the untrained weights
Validation-based selection includes iteration 0. When meta-training never beats the
starting point on the validation categories, the "meta-trained" checkpoint equals the
ImageNet weights. This happened for ProtoNet on 2 of 3 seeds. We kept the rule (it is
the honest early-stopping choice) and report the consequence: H6 effectively tests one
checkpoint (EXPERIMENTS.md §5).

## D20. One active job is a database constraint; interrupted jobs fail on startup
Found by stress-testing the API (docs/history/EVALUATION.md): three simultaneous `POST /experiments` were
all accepted, because "nothing is active" was checked before inserting (a race), and a crash
mid-job left the job `running` for ever, so every later submission got 409. Now `jobs.active`
is 1 for the queued/running job and NULL otherwise, under a unique constraint (any number of
NULLs, a single 1, in both SQLite and PostgreSQL; migration 0002); a losing insert becomes
409. On startup the API fails every job still queued/running, since jobs are threads of the
API process and cannot survive it. This assumes one API process; a separate worker with
heartbeats is the multi-process design and is not implemented.

## D21. Augmentation happens in image space, before the frozen trunk, via a view bank
The trunk (ResNet-18 stem to layer3) is frozen and its features are cached, which made
image-space augmentation impossible: augmenting cached features is not the same thing. Each
image now gets `V` views (`augment.views`, default 8): view 0 is the plain image, views
1..V-1 are augmented in pixel space (`fscl.data.augment`) and pushed through the trunk once;
the `[V, N, 256, 14, 14]` fp16 bank is cached on disk, keyed by policy, V, seed, trunk hash
and `AUGMENT_VERSION`. Training draws a fresh random view per image per step (base-class
training, meta-training, fine-tuning on the support set); prototypes and the linear probe
use every view of the support images; queries and all validation use view 0 only. The cost:
variety is bounded by V rather than infinite. On-the-fly augmentation would need the trunk
in every training step (stem to layer3 is roughly three quarters of ResNet-18's FLOPs; the
slowdown was not measured) although the frozen trunk's outputs differ only through the view.
MVTec has 1,258 defect images, so 8 views take 1 GB and 13-34 s to build.

Policies avoid mirroring: MVTec's `metal_nut/flip` defect *is* a mirrored nut, so a flip can
change the label. Known side effects, measured by the ablation rather than assumed harmless:
a random crop (scale >= 0.75 basic, >= 0.6 extended) can cut a small defect out of a view,
and reflection padding after arbitrary rotation (extended) mirrors content into corners.

## D22. Hyper-parameters: equal-budget random search on validation categories
Fine-tuning previously re-tuned a 6-point grid per seed while the meta-learners ran with
hand-set values: an unequal budget that favoured the baseline. `fscl tune` now gives every
trainable method the same number of configurations (10), trial 0 being its previous default
and the rest random draws from a declared search space. Training uses base categories;
scoring uses validation-category episodes drawn with a different sampler seed from the
episodes used for checkpoint selection. Selected values go into `method_params` of the
10-seed config and are fixed for all seeds; fine-tuning no longer re-tunes per seed when
`method_params.finetune` is set. Limitation: validation has only 6 classes (toothbrush and
wood), so selection is noisy; failed trials (OOM, divergence) count towards the budget.

## D23. Prediction probabilities are temperature-calibrated or absent
`/predict` returns the cosine similarity to each prototype, which is not a probability.
`probability = softmax(cosine / T)` is returned only when `results/calibration/<backbone>.json`
exists. `T` is fitted by NLL on validation-category episodes; ECE is reported on disjoint
validation episodes and, for information only, on novel categories. The response states
whether the request's N-way/K-shot matches the fitted episode sizes, since calibration does
not transfer to other sizes automatically.

## D24. Prototype models are files keyed by content hash
A prototype model (class names, L2-normalised prototypes, support counts, backbone) is saved
to `artifacts/prototype_models/<sha256[:16]>.pt` and cached in memory. Ids are validated as
16 hex characters before any filesystem access, so a request can never name a path. A
model built with a different backbone than the server runs is refused (409) rather than
silently compared in the wrong embedding space.

## D25. Jobs run in a separate worker process with heartbeats (supersedes D20's recovery)
D20 ran jobs as threads of the API and failed every queued/running job on API startup, so
restarting the API killed work and one process did both serving and GPU training. Now the
API only queues (`POST /experiments` still takes the unique active slot, so at most one job
is queued or running). `fscl worker` (a separate process, or the `worker` service in Docker
Compose) claims the oldest queued job with a conditional `UPDATE ... WHERE status='queued'`,
so two workers can never run the same job, and refreshes `jobs.heartbeat_at` every 15 s
while it runs. A running job with a heartbeat older than 120 s belongs to a dead worker and
is failed as `worker lost` by any worker or by the API at startup; queued jobs and healthy
running jobs survive API restarts. `FSCL_EMBEDDED_WORKER=1` runs a worker thread inside the
API for single-machine development. Migration 0003 adds `worker_id` and `heartbeat_at`.
Limitation: a job interrupted by a worker crash is failed, not retried automatically.

## D26. ViT-S/16 is split like ResNet-18: the last transformer block is tunable
ViTs were frozen end to end, so fine-tuning and the meta-learners could only be compared on
ResNet-18, while DINO had the best frozen features in the study. `split_vit` caches patch
embedding + blocks 1-11 (`[197, 384]` tokens, fp16) and makes block 12 + the final norm +
the model's own pooling the tunable top (1.78M parameters). `top(trunk(x))` equals the
unsplit model's embedding exactly (difference 0.0 for the DINO and DeiT weights; tested
without downloads on random weights). DINO is tuned separately (`tune_dino`, 5 trials per
method instead of ResNet's 10, to fit the compute budget; equal across methods).

## D27. Cross-domain few-shot evaluation on NEU-CLS
NEU-CLS has 6 classes, too few to split into base/validation/novel for meta-training. It is
used as a pure *novel* domain instead: methods are trained and selected on MVTec base and
validation categories exactly as in the main study, and the same fitted predictors are then
also evaluated on episodes over all 6 NEU steel-defect classes (`extra_novel`, keys
`neu_cls:{N}w{K}s`). N-way is capped by the class count (10-way is skipped, not faked).
This tests whether the MVTec conclusions transfer to an unseen domain without retraining.

## B. Bug found by an experiment: augmented support sets used the wrong images
The first augmentation-ablation seeds showed every fixed-embedding method (frozen
prototypes, linear probe, supervised pre-training, ProtoNet) at chance level, while
fine-tuning and the MAML family were normal. Frozen prototypes do not train, so the cause
had to be in evaluation. `_embedding_predictor` embedded the *dataset-wide* view tensor and
indexed it with *pool* positions, so support images were paired with other images' features.
The fine-tuning path maps positions through `FeatureBank.rows` and was unaffected, as were
all runs without augmentation (no view tensor exists): the main study, H6 and tuning.
Fix: embed `bank.views[:, bank.rows]`. Regression test (`tests/test_feature_bank.py`):
with every view identical to the plain image, predictions must equal the un-augmented ones;
it failed before the fix. The two invalid seeds were moved to `results/invalid/` (not
reported) and the ablation was rerun from seed 0.

## C. Bug found by an experiment: second-order MAML could not train a ViT top
All five MAML tuning trials on `vits16_dino` failed, and the DINO main study then crashed
at seed 0, with `derivative for aten::_scaled_dot_product_efficient_attention_backward is
not implemented`. Second-order MAML differentiates through the inner-loop gradients; the
fused attention kernels (flash / memory-efficient) have no double backward. Fix: the
second-order outer loss runs under `sdpa_kernel(SDPBackend.MATH)`. ResNet tops contain no
attention, so every ResNet result is unaffected. Regression test
(`tests/test_vit_split.py::test_second_order_maml_trains_a_vit_top`) failed before the fix.
The five failed trials were a code bug, not a property of their hyper-parameters, so they
were moved to `results/invalid/tune_dino_sdpa_bug/` and MAML was re-tuned with the full
five-trial budget; the other methods' DINO trials are unchanged.

## D28. MAML meta-batches are back-propagated in chunks (gradient accumulation)
The math attention kernel needs far more memory than the fused one. A meta-batch of 4
second-order ViT episodes overflowed the 4 GB GPU into shared system memory and ran ~4x
slower per episode. `MAMLLearner.train_step` now back-propagates
`episodes_per_backward = 1` episode at a time, each chunk's loss weighted by its share of
the batch, and clips and steps once on the summed gradient. This is the same update as one
backward over the whole batch (`tests/test_fewshot.py::
test_maml_gradient_accumulation_matches_full_meta_batch` compares losses, gradients and
parameters for chunk sizes 1, 3 and 4, and fails if the reweighting is removed). Episode
and view sampling use their own RNG streams in the same order, so seeded runs are unchanged
up to floating-point summation order. The search spaces and trial budget are untouched. (The DINO MAML re-tuning ran with
chunks of 2; the main study still spilled 0.8 GB with a meta-batch of 2, so the default
became 1. Episodes were already processed one after another, so this costs no speed.)

## D29. The DINO main study runs 5 seeds, not 10
Seed 0 of `fewshot_main10_dino` took about 5.8 h on the RTX 2050 (second-order MAML
about 3.1 h, other methods' training about 1.1 h, evaluation about 1.5 h). With the
one-episode MAML chunks (D28) a seed is estimated at about 3.8 h, so 10 seeds would need
about 34 more GPU hours. The study was cut to seeds 0–4 (about 15 h) on 2026-12-20. The
reason is compute alone: the decision was made from seed 0's timings. Seed 0's per-method
accuracies had appeared in the run log, but no comparison or analysis had been run. The
DINO study is a second-backbone robustness check of the ResNet main study, which keeps
its 10 seeds. Costs: wider intervals, and the smallest exact two-sided Wilcoxon p with 5
seeds is 2/32 = 0.0625, so no DINO comparison can be significant at 0.05 even before
correction. DINO results are reported as seed counts and paired-difference intervals.
The config keeps the name `fewshot_main10_dino` so that seed 0's saved partial (keyed on
the config minus its seed list) is reused.

Measured afterwards: with one-episode chunks, seeds 1–4 took about 72 min each (MAML about
35 min of that), not the estimated 3.8 h; the whole study finished on 2026-12-21 after about
10.6 GPU hours. Ten seeds would therefore have cost about 6 more hours rather than 34. The
decision stands as made (it was taken before the faster timing was known and before any
analysis), and the remaining 5 seeds can be added later by extending the seed list: the
resume key reuses the finished seeds.

## D30. Checkpoint selection explains itself; patience and budgets for convergence studies
`meta_train` kept the untrained weights silently whenever validation never improved (ResNet
MAML on every seed, ProtoNet on 8 of 10, §2). The stored curves show why: training loss fell
from 0.31 to 0.07 while validation accuracy fell too, on 6 validation classes. Selection by
validation was doing its job (training made the network worse for unseen classes), but the
record did not say so. Now every result carries `selection_reason`
(`trained_best` / `untrained_initial_best`), `selected_untrained`, `gain_over_initial` and
`iterations_run`; selecting the untrained start logs a warning; a non-finite validation
accuracy raises instead of losing every comparison. Optional `meta.patience` stops after
that many validations without a new best, and `meta.budgets` evaluates MAML-family methods
at the best checkpoint within each budget (extra methods `maml@1500`, ...), so one run gives
the convergence curve without choosing a budget by test accuracy. Defaults keep the old
behaviour exactly (tested). The real fix for the cause was expected to be a larger validation set (D32); it was not:
with 14-16 validation classes most meta-trained runs still kept the untrained weights
(EXPERIMENTS.md §7.4).

## D31. Defect-free reference images: 50 MVTec training images per product
Normal-centred prototypes (PREREGISTRATION §3) need defect-free images of each product.
`fscl data download mvtec_ad_normal` fetches a fixed sample of 50 `train/good` images per
product (750 images, 0.74 GB) from the same pinned mirror revision, ranked by a seeded
sha256 of the file name. They live in `raw/mvtec_ad_normal/`, apart from the defect images,
so the defect dataset's classes and fingerprint are unchanged. MVTec's `train/` holds only
defect-free images and every few-shot image comes from `test/`, so they never overlap.
50 (of 209-391 per product) was a disk/time choice made before any result.

## D32. Five product-disjoint folds replace the single split as the primary evidence
One split (21 novel classes from 4 products, 6 validation classes) cannot show that a
conclusion generalises to other products. Five folds, generated blind to results
(docs/SPLITS.md), make every product novel once and validation once, with 14-16 validation
classes. The original split stays as `default`, so every earlier result remains valid and
reproducible. Hyper-parameters are re-tuned per fold because the original tuning used
products that are novel in two folds. Inference treats the fold as the unit
(PREREGISTRATION §5). DINO meta-learners are not run on folds (about 30 GPU hours).
