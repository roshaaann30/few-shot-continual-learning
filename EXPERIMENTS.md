# Experiments and results

Every number below is taken from the generated report [`docs/figures/RESULTS.md`](docs/figures/RESULTS.md),
which `fscl report` builds from the run records in `results/runs/`, or from the analysis
tables that `fscl analyze` writes to `results/analysis/` (raw per-seed CSV + summaries). Protocols, metrics and
hypotheses are defined in [`docs/RESEARCH.md`](docs/RESEARCH.md); commands are in
[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

Accuracies are in percent. "±" is a 95 % t-interval over seeds (3 seeds for the
representation study, 5 for the DINO few-shot study, 10 for the ResNet few-shot study, the
augmentation ablation and continual learning). Paired
comparisons use the same episodes or sessions for every method.

**How to read the significance tests.** Tests are paired Wilcoxon signed-rank over seeds,
Holm-adjusted over all comparisons of one run, as specified in RESEARCH.md before the runs.
With 10 seeds the exact two-sided Wilcoxon p-value cannot go below 2/1024 = 0.00195, and
the main few-shot study makes 56 comparisons against each reference, so its smallest
attainable Holm-adjusted p is 56 × 0.00195 = 0.109. **No comparison in §2 can therefore
reach p < 0.05 after correction, however consistent it is.** We report this as a design
limitation and do not redefine the family after seeing the data; §2 instead reports how many
of the 10 seeds favour each method and the 95 % interval of the paired difference.

## Summary of findings

| | Hypothesis | Verdict | Evidence |
|---|---|---|---|
| H1 | Self-supervised representations transfer better | **Supported for DINO vs DeiT; refuted for in-domain SimCLR** | DINO > DeiT in 18/18 cells (+3.0 pts); SimCLR < ImageNet in 17/18 (−3.1 pts) |
| H2 | Prototypes beat fine-tuning at ≤ 5 shots | **Refuted** | fine-tuning beats frozen prototypes on 60/60 MVTec and 20/20 NEU (setting × seed) pairs (+5.2 / +6.0 pts), including every 1-shot setting, at ~700× the adaptation cost; not significant after Holm correction (floor 0.109, see above). On DINO (5 seeds) the lead shrinks to +1.1 (27/30) and mixed 5-way 1-shot is a tie. **Confirmed over five product splits on ResNet-18: +5.8 pts, 5/5 folds, Holm p = 0.006 (§7)** |
| H3 | Meta-learning beats plain transfer | **Not supported** | every meta-learner loses to frozen prototypes on 60/60 MVTec pairs; supervised base pre-training wins 60/60 (+1.6). On DINO no meta-learner beats prototypes on average; first-order MAML wins only at 1 shot. Over five splits, meta-trained ProtoNet is 1.2 pts below prototypes (Holm p = 0.037, §7) |
| — | Centring on the product's own defect-free images helps (NCP, pre-registered) | **Supported within a product; harmful across products** | +2.9 (ResNet-18) and +4.1 pts (DINO) within-product, 5/5 folds, Holm p = 0.011; −7.5 and −3.0 at mixed 1-shot, 5/5 folds, not significant after correction (§7) |
| — | DINO MAML only needed more training | **No** | four times the budget adds at most 3.7 pts; still 5–29 pts below prototypes; 2 of 3 seeds converged (§8) |
| — | Conclusions hold on a second backbone (DINO ViT-S/16, 5 seeds) | **Mostly** | DINO lifts 54/64 (setting × method) cells on all seeds; supervised base pre-training becomes the best MVTec method (30/30 over prototypes), fine-tuning stays best on NEU |
| — | Image augmentation helps few-shot adaptation | **Only for methods that train on the support set** | fine-tuning +2.2 to +6.7 pts at 5 shots (10/10 seeds); every prototype method −3 to −12 pts (0/10) |
| — | Conclusions transfer to an unseen domain (NEU-CLS, no retraining) | **Yes, for the ranking** | fine-tune > linear probe ≈ supervised base > prototypes > ProtoNet on NEU as on MVTec; first-order MAML collapses on NEU on 8/10 seeds |
| H4 | Replay/EWC reduce forgetting vs fine-tuning | **Supported** (EWC only on MVTec) | forgetting 63.6 → 3.3 (replay), 5.4 (EWC) on MVTec 5-shot |
| H5 | Adaptive per-session selector beats every fixed strategy | **Not supported** | selector chose replay at every session; replay+EWC ≥ adaptive |
| H6 | ProtoNet initialisation helps the continual learner | **Refuted** (10 checkpoints) | lowers final accuracy for 6 of 7 strategies (−1.9 to −8.4 pts, Holm p ≤ 0.039 with checkpoints as the unit); no effect on naive fine-tuning; which checkpoint matters for 4 strategies |

---

## 1. Representations (H1) — `configs/fewshot_representations.yaml`

Training-free methods only (frozen prototypes, linear probe), so differences come from the
representation. 300 paired episodes × 3 seeds per setting, MVTec novel categories.

Within-product 4-way (the defect-discrimination benchmark), frozen prototypes:

| backbone | 1-shot | 5-shot | 10-shot |
|---|---|---|---|
| ResNet-18, random init | 37.0 ± 1.9 | 42.3 ± 2.4 | 44.2 ± 6.2 |
| ResNet-18, ImageNet supervised | 43.5 ± 3.7 | 53.9 ± 4.5 | 57.6 ± 3.6 |
| ResNet-18, ImageNet + in-domain SimCLR | 43.0 ± 4.2 | 51.9 ± 2.5 | 53.3 ± 3.6 |
| ViT-S/16 DeiT (supervised) | 49.2 ± 5.5 | 61.3 ± 4.6 | 64.8 ± 5.2 |
| ViT-S/16 DINO (self-supervised) | **53.2 ± 3.7** | **65.6 ± 5.6** | **68.9 ± 3.7** |

Chance is 25 %. Mixed 5-way results are in the generated report; the ranking is identical.

Paired comparisons over all 18 (setting × seed) cells, mixed and within-product:

| comparison | method | cells favouring first | mean diff (pts) |
|---|---|---|---|
| DINO − DeiT | prototypes | 18/18 | +3.0 |
| DINO − DeiT | linear probe | 18/18 | +3.1 |
| SimCLR − ImageNet | prototypes | 1/18 | −3.1 |
| SimCLR − ImageNet | linear probe | 1/18 | −3.0 |
| ImageNet − random | prototypes | 18/18 | +9.2 |

**Findings.**
* At a matched architecture and training set (ViT-S/16, ImageNet-1k), self-supervised DINO
  features beat supervised DeiT features in every cell.
* Continuing training with SimCLR on the base-category images (46 defect types, 745 images,
  100 epochs from ImageNet weights) made the features **worse** in 17 of 18 cells. The most
  likely cause is too little in-domain data for contrastive learning; this was not ablated
  (e.g. fewer epochs, or including the defect-free MVTec images).
* Mixed episodes are easy for the wrong reason: a **random** network reaches 69.7 % at 5-way
  1-shot, because products differ globally. Within-product episodes remove that shortcut
  (random: 37.0 %), which is why they are the primary benchmark.
* The `resnet18_random` row used an initialisation that was not seeded in this run
  (ENGINEERING_DECISIONS D17, fixed since); it is a valid random network, but re-running
  will draw a different one.

## 2. Few-shot methods (H2, H3) — `configs/fewshot_main10.yaml`

ImageNet ResNet-18, 10 seeds, 300 paired episodes per seed and setting on the novel MVTec
categories. The run was paused once at a seed boundary and resumed (seeds are independent
and every seed's training and episodes are seeded, so this does not change results). Hyper-parameters come from an **equal-budget random
search** (`configs/tune_main.yaml`: 10 trials per method, trial 0 = the defaults, scored on
validation categories with episodes seeded apart from the checkpoint-selection episodes;
`results/tuning/tune_main/`). Base-category training selects its checkpoint on the
validation categories. Test episodes are never used for tuning or selection.

| method | 5w1s | 5w5s | 10w5s | within 4w1s | within 4w5s | within 4w10s | ms / episode (5w5s) |
|---|---|---|---|---|---|---|---|
| frozen prototypes | 74.2 ± 0.5 | 80.2 ± 0.7 | 65.0 ± 0.3 | 43.7 ± 0.8 | 54.9 ± 1.3 | 58.3 ± 0.7 | 1.8 |
| linear probe | 74.5 ± 0.4 | 81.7 ± 0.6 | 67.3 ± 0.3 | 44.4 ± 1.0 | 58.2 ± 1.3 | 64.0 ± 0.6 | 102 |
| fine-tune (layer4 + head) | 75.3 ± 0.4 | **83.0 ± 0.8** | **70.3 ± 0.3** | **47.2 ± 1.0** | **61.5 ± 1.2** | **70.1 ± 0.8** | 1237 |
| supervised base pre-training + prototypes | **75.6 ± 0.5** | 81.2 ± 0.7 | 66.5 ± 0.5 | 46.3 ± 0.9 | 56.7 ± 1.4 | 59.7 ± 0.6 | 1.6 |
| ProtoNet (meta-trained) | 73.4 ± 0.7 | 79.2 ± 1.0 | 63.4 ± 1.3 | 42.3 ± 1.2 | 53.2 ± 2.0 | 56.6 ± 2.2 | 1.3 |
| MAML (second order) | 67.2 ± 0.4 | 68.9 ± 1.0 | 60.8 ± 0.2 | 34.5 ± 0.7 | 37.0 ± 0.5 | 37.2 ± 0.6 | 108 |
| first-order MAML | 68.1 ± 2.2 | 71.1 ± 2.4 | 47.7 ± 2.9 | 35.1 ± 2.9 | 39.3 ± 3.8 | 41.6 ± 4.5 | 108 |
| ANIL | 69.1 ± 0.8 | 72.0 ± 1.4 | 60.2 ± 1.3 | 34.8 ± 0.9 | 40.2 ± 1.1 | 41.9 ± 1.2 | 53 |

Chance: 20 % (5-way), 10 % (10-way), 25 % (within-product 4-way). Macro-F1, median, min and
max per setting: `results/analysis/fewshot_main10/summary_*.csv`.

Paired against frozen prototypes, every (setting × seed) pair; NEU rows are §2b:

| comparison | pairs favouring first | mean diff (pts), range over settings |
|---|---|---|
| MVTec: fine-tune − prototypes | 60/60 | +5.2 (+1.1 to +11.8) |
| MVTec: linear probe − prototypes | 59/60 | +2.3 (+0.3 to +5.7) |
| MVTec: supervised base − prototypes | 60/60 | +1.6 (+1.0 to +2.6) |
| MVTec: ProtoNet (meta) − prototypes | 0/60 | −1.4 (−1.8 to −0.8) |
| MVTec: ANIL − prototypes | 0/60 | −9.7 (−16.4 to −4.8) |
| MVTec: MAML − prototypes | 0/60 | −11.8 (−21.1 to −4.2) |
| MVTec: first-order MAML − prototypes | 0/60 | −12.2 (−17.3 to −6.1) |

Every one of these 95 % intervals of the paired difference excludes zero. Holm-adjusted p is
0.109 for all of them, the floor explained at the top.

**Findings.**
* **H2 is refuted: fine-tuning beats prototypes even at 1 shot,** on every seed of both
  MVTec 1-shot settings (+1.1 pts mixed 5-way, +3.5 within-product) and of NEU 1-shot
  (+7.2), and the margin
  grows with shots (+11.8 at within-product 10-shot). It is the best method in 5 of 6
  settings; at mixed 5-way 1-shot, supervised base pre-training is ahead by 0.4 pts (8/10
  seeds). The price is adaptation cost: 1.24 s per episode against 1.8 ms, about 700×.
* **H3 is not supported: no meta-learner beats plain transfer.** All four lose to frozen
  ImageNet prototypes on every pair. The only base-category training that helps is ordinary
  supervised classification (+1.6 pts, 60/60), whose validation accuracy rose on every seed
  (selected at the last evaluation, iteration 330, on all 10).
* **Meta-training rarely improved validation accuracy at all.** Checkpoint selection on the
  validation categories kept the *untrained* ImageNet weights (iteration 0) for MAML on
  **all 10 seeds** and for ProtoNet on 8 of 10; first-order MAML kept them on 2 seeds, ANIL
  on none. The MAML row therefore measures MAML-style episodic adaptation (5 inner steps
  with a zero-initialised head, D15) starting from ImageNet weights, not a meta-trained
  network, and its deficit is a property of that adaptation rule on 745 base images.
  The ProtoNet row is mostly ImageNet weights evaluated with the unnormalised squared
  Euclidean distance ProtoNet is trained with, so its −1.4 pts are largely the distance
  metric. The effect of *meta-trained* weights is measured directly in §5.
* **Tuning moved the transfer methods little and the meta-learners a lot.** Against the
  earlier 3-seed study on default hyper-parameters (superseded; record kept in
  `results/runs/`), the five transfer methods moved by at most 2.3 pts in every setting
  (linear probe, within-product 10-shot). The meta-learners moved by up to +13.9 pts (MAML,
  10w5s) and +8.9 (ANIL, 10w5s), and down by up to 4.6 within-product. No method changed its
  position relative to frozen prototypes.

## 2b. Cross-domain: the same models on NEU-CLS steel defects (no retraining)

NEU-CLS has 6 classes, too few to split into base/validation/novel for meta-training. The
models of §2, trained and selected on MVTec only, were also evaluated on episodes over all
6 NEU classes, on the same 10 seeds (`extra_novel` in the config; D27). 10-way and
within-product settings do not exist for NEU and were skipped rather than approximated.

| method | NEU 5w1s | NEU 5w5s | MVTec 5w5s (same models) |
|---|---|---|---|
| frozen prototypes | 77.9 ± 0.5 | 93.1 ± 0.2 | 80.2 ± 0.7 |
| linear probe | 80.5 ± 0.4 | 95.5 ± 0.2 | 81.7 ± 0.6 |
| fine-tune (layer4 + head) | **85.1 ± 0.5** | **97.8 ± 0.1** | **83.0 ± 0.8** |
| supervised base pre-training + prototypes | 80.6 ± 1.1 | 94.5 ± 0.6 | 81.2 ± 0.7 |
| ProtoNet (meta-trained) | 74.2 ± 1.4 | 90.9 ± 2.1 | 79.2 ± 1.0 |
| MAML (second order) | 79.1 ± 0.6 | 91.4 ± 0.2 | 68.9 ± 1.0 |
| first-order MAML | 44.1 ± 11.6 | 49.1 ± 13.2 | 71.1 ± 2.4 |
| ANIL | 76.6 ± 0.9 | 90.3 ± 0.7 | 72.0 ± 1.4 |

| comparison (NEU) | pairs favouring first | mean diff (pts) |
|---|---|---|
| fine-tune − prototypes | 20/20 | +6.0 |
| linear probe − prototypes | 20/20 | +2.5 |
| supervised base − prototypes | 20/20 | +2.1 |
| MAML − prototypes | 10/20 | −0.2 |
| ANIL − prototypes | 1/20 | −2.0 |
| ProtoNet (meta) − prototypes | 0/20 | −2.9 |
| first-order MAML − prototypes | 0/20 | −38.9 |

**Findings.**
* **The ranking of the transfer methods carries over to an unseen domain:** fine-tuning
  first, then linear probe and supervised pre-training, then frozen prototypes, then
  ProtoNet, on every seed.
* **MAML is the exception that is not a contradiction:** on NEU it ties frozen prototypes
  (10/20 pairs) instead of losing by 12 pts. Since MAML kept the ImageNet weights on every
  seed (§2), this says its episodic head adaptation suits NEU's six visually distinct
  classes better than MVTec's fine-grained defect types; it is not a meta-learning effect.
* **First-order MAML collapses on NEU on 8 of 10 seeds** (5w5s: 32–50 % on 8 seeds, 82–83 %
  on the 2 seeds where checkpoint selection kept the ImageNet weights), while it is merely
  weak on MVTec. Its meta-trained weights overfit MVTec's base categories badly enough to
  break on a new domain, a failure that in-domain validation did not reveal.

## 2c. Second backbone: the same study on DINO ViT-S/16 — `configs/fewshot_main10_dino.yaml`

The §2 protocol repeated on self-supervised DINO ViT-S/16 (last transformer block tunable,
D26), with hyper-parameters from its own equal-budget search (`configs/tune_dino.yaml`,
`results/tuning/tune_dino/`; second-order MAML re-tuned after Bug C). **5 seeds (0–4), not
10**, for compute reasons only (D29): with 5 seeds the exact two-sided Wilcoxon p cannot go
below 0.0625, so nothing in this section is significant even before correction. Results are
seed counts and 95 % intervals of paired differences. Same class split and episodes as §2.

| method | 5w1s | 5w5s | 10w5s | within 4w1s | within 4w5s | within 4w10s | NEU 5w1s | NEU 5w5s | ms / ep. (5w5s) |
|---|---|---|---|---|---|---|---|---|---|
| frozen prototypes | 79.3 ± 0.8 | 85.1 ± 1.3 | 73.9 ± 0.6 | 53.3 ± 1.5 | 65.8 ± 2.3 | 69.2 ± 1.4 | 85.9 ± 0.5 | 98.2 ± 0.3 | 1.7 |
| linear probe | 79.6 ± 0.8 | 85.4 ± 1.3 | 74.0 ± 0.6 | 54.6 ± 1.4 | 66.6 ± 1.8 | 69.5 ± 1.7 | 88.2 ± 0.3 | 98.6 ± 0.2 | 101 |
| fine-tune (last block + head) | 79.4 ± 0.6 | **86.4 ± 1.2** | 74.4 ± 0.6 | 55.0 ± 1.7 | 67.1 ± 1.6 | **71.4 ± 1.3** | **88.6 ± 0.5** | **98.8 ± 0.2** | 420 |
| supervised base pre-training + prototypes | **80.8 ± 1.0** | 86.0 ± 0.9 | **75.8 ± 0.9** | **56.5 ± 1.1** | **67.7 ± 1.4** | 71.1 ± 1.9 | 84.6 ± 1.1 | 98.0 ± 0.3 | 1.9 |
| ProtoNet (meta-trained) | 79.3 ± 0.8 | 85.1 ± 1.3 | 73.9 ± 0.6 | 53.3 ± 1.5 | 65.9 ± 2.3 | 69.2 ± 1.4 | 85.6 ± 0.6 | 98.1 ± 0.3 | 1.5 |
| MAML (second order) | 74.2 ± 1.8 | 70.9 ± 2.0 | 54.2 ± 3.5 | 43.0 ± 3.0 | 36.5 ± 1.8 | 35.7 ± 2.5 | 80.7 ± 3.7 | 93.3 ± 5.4 | 201 |
| first-order MAML | 80.2 ± 1.1 | 82.9 ± 1.7 | 70.8 ± 1.3 | 55.6 ± 1.6 | 62.5 ± 0.7 | 64.6 ± 2.2 | 80.9 ± 2.8 | 91.2 ± 1.9 | 55 |
| ANIL | 75.1 ± 1.8 | 74.4 ± 1.9 | 71.3 ± 0.8 | 38.0 ± 2.6 | 39.1 ± 2.9 | 41.2 ± 4.2 | 79.9 ± 4.9 | 94.3 ± 3.4 | 75 |

"±" is a 95 % t-interval over 5 seeds. Source: `results/analysis/fewshot_main10_dino/`.

Paired against frozen DINO prototypes, every (setting × seed) pair:

| comparison | MVTec pairs favouring first | MVTec mean diff (range) | NEU pairs | NEU mean diff |
|---|---|---|---|---|
| supervised base − prototypes | 30/30 | +1.9 (+1.0 to +3.2) | 0/10 | −0.7 |
| fine-tune − prototypes | 27/30 | +1.1 (0.0 to +2.2) | 10/10 | +1.7 |
| linear probe − prototypes | 28/30 | +0.5 (+0.1 to +1.3) | 10/10 | +1.4 |
| ProtoNet (meta) − prototypes | 13/30 | −0.0 | 2/10 | −0.2 |
| first-order MAML − prototypes | 9/30 | −1.7 (−4.6 to +2.2) | 0/10 | −6.0 |
| ANIL − prototypes | 0/30 | −14.6 (−28.0 to −2.6) | 0/10 | −5.0 |
| MAML − prototypes | 0/30 | −18.7 (−33.5 to −5.1) | 0/10 | −5.0 |

DINO against ResNet-18, the same method on the same episodes and seeds 0–4
(`fscl analyze compare fewshot_main10_dino --base fewshot_main10`,
`results/analysis/fewshot_main10_dino_vs_fewshot_main10/`): DINO is better on all 5 seeds in
54 of the 64 (setting × method) cells, by +1.0 to +43.6 points. All 10 exceptions are MAML
or ANIL: MAML is worse at 10w5s (−6.5, 0/5 seeds); MAML and ANIL are roughly tied with their
ResNet versions within-product at 5 and 10 shots and on NEU (1 to 4 of 5 seeds).

**Findings.**
* **A better representation shrinks every gap between the transfer methods.** Fine-tuning's
  lead over frozen prototypes falls from +5.2 to +1.1 pts on MVTec and it no longer wins
  every pair (27/30). The best MVTec method is now **supervised base pre-training +
  prototypes** (30/30 over prototypes, ahead of fine-tuning on 23/30 pairs, +0.7), at 1.9 ms
  per episode against fine-tuning's 420 ms. On NEU, fine-tuning is still first on every
  seed, and supervised base pre-training falls *below* plain prototypes (0/10): the
  MVTec-specific training that helps in-domain hurts out of domain.
* **H2 stays refuted, but only just at 1 shot.** Fine-tuning beats prototypes on all 5
  seeds within-product at 1 shot (+1.7) and in every 5-shot setting, but at mixed 5w1s the
  two tie (mean 0.0 pts, per-seed −0.3 to +0.4, fine-tuning ahead on 2 of 5). The ResNet
  claim "fine-tuning beats prototypes on every seed even at 1 shot" does not hold for
  DINO's mixed 1-shot setting.
* **H3 is still not supported.** No meta-learner beats frozen DINO prototypes on average.
  ProtoNet's checkpoint selection kept the untrained DINO weights (iteration 0) on **all 5
  seeds**, so its row equals frozen prototypes up to the distance function. First-order
  MAML is much closer than on ResNet (−1.7 instead of −12.2, and it does not collapse on
  NEU) and wins 9 of 30 pairs, all at 1 shot (4/5 mixed, 5/5 within-product, +0.8 and
  +2.2), while losing every 5- and 10-shot pair.
* **Second-order MAML now trains, and is the worst method.** Unlike on ResNet, where
  selection kept the ImageNet weights on every seed, DINO MAML selected iteration 1250 or
  1500 on every seed, and its validation accuracy was still rising at 1500 (the largest
  value the tuning search allowed), so it is under-trained, not stuck. Its starting point
  is poor: 5 inner steps on a zero-initialised head give 46 % validation accuracy at
  iteration 0, against 76 % for first-order MAML's tuned inner loop. More iterations were
  not run.

## 2d. Augmentation ablation — `configs/fewshot_aug_basic.yaml`, `fewshot_aug_extended.yaml`

ResNet-18, 10 seeds, the §2 hyper-parameters, three settings (5w1s, 5w5s, within-product
4w5s); `none` is §2's run. Augmentation is image-space, through a bank of 8 views per image
(view 0 = the plain image, D21): training draws a random view per image per step;
prototypes and the linear probe use all 8 views of each support image; queries and
validation are always plain. `basic` = crop ≥ 0.75, 90° rotations, ±10 % brightness and
contrast; `extended` adds any-angle rotation, translation, saturation, blur and noise. No
flips (`metal_nut/flip` is a mirrored nut). Paired against no augmentation on the same
episodes (`fscl analyze compare`, `results/analysis/fewshot_aug_*_vs_fewshot_main10/`):

| method | basic − none: 5w1s | 5w5s | within 4w5s | extended − none: 5w1s | 5w5s | within 4w5s |
|---|---|---|---|---|---|---|
| fine-tune | +1.1 (10/10) | +2.2 (10/10) | **+5.4 (10/10)** | +0.0 (6/10) | +2.1 (10/10) | **+6.7 (10/10)** |
| linear probe | +0.5 (10/10) | +0.4 (9/10) | +2.0 (10/10) | +1.1 (10/10) | +1.0 (10/10) | +3.2 (10/10) |
| ANIL | +2.1 (9/10) | +3.2 (9/10) | −1.6 (2/10) | +2.2 (10/10) | +3.3 (9/10) | −0.2 (4/10) |
| first-order MAML | +1.6 (6/10) | +1.8 (6/10) | +3.0 (6/10) | +2.5 (7/10) | +3.1 (7/10) | +4.5 (7/10) |
| MAML | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| frozen prototypes | −3.4 (0/10) | −5.6 (0/10) | −5.8 (0/10) | −4.0 (0/10) | −5.8 (0/10) | −7.6 (0/10) |
| supervised base + prototypes | −2.7 (0/10) | −4.0 (0/10) | −4.5 (0/10) | −2.9 (0/10) | −4.1 (0/10) | −5.6 (0/10) |
| ProtoNet (meta) | −3.1 (0/10) | −5.4 (0/10) | −6.4 (0/10) | −4.9 (0/10) | −8.1 (0/10) | −12.0 (0/10) |

Points, with seeds favouring augmentation in brackets. With fine-tuning, the best §2 method
reaches 85.2 (basic) and 85.1 (extended) at 5w5s, and 68.2 (extended) within-product 5-shot,
against 83.0 and 61.5 without augmentation.

**Significance.** No analysis of the ablation was specified before it ran. Holm over the 24
comparisons of one policy against none (the family `fscl analyze compare` uses) has a floor
of 24 × 0.00195 = 0.047; every 10/10 or 0/10 row above reaches it. Over both policies
jointly (48 comparisons) the floor is 0.094 and nothing is significant. We report both and
rely on the seed counts and intervals (every 10/10 and 0/10 row's interval excludes zero).

**Findings.**
* **Augmentation helps methods that train on the support set and hurts methods that
  average it.** Fine-tuning gains on every seed and most in the hardest setting
  (within-product, +5.4 / +6.7). Every prototype-based method loses on every seed, by 3 to
  12 pts. The likely mechanism is a mismatch: prototypes average 7 augmented views with 1
  plain one, while queries are plain, so the prototypes move away from where the queries
  lie, and features of a rotated or cropped image differ from the plain image's (mean
  cosine 0.97 basic, 0.95 extended, on pooled trunk features). Fine-tuning instead sees
  views one at a time as training noise and predicts on plain features. Augmenting the
  prototypes with plain-image weight, or augmenting queries too (test-time augmentation),
  was not tested. This is not an indexing error: view 0 of the bank equals the plain
  features exactly, and each view is far closer to its own image (0.95–0.97) than to other
  images (0.80); Bug B was the indexing error, and is fixed and tested.
* **MAML is unaffected because it was never trained.** On ResNet its checkpoint selection
  kept the ImageNet weights on every seed of all three runs (§2), and its test-time
  adaptation uses plain support features, so all three runs predict identically.
* **Extended vs basic** (`results/analysis/fewshot_aug_extended_vs_fewshot_aug_basic/`):
  stronger augmentation helps fine-tuning within-product (+1.3, 10/10) but costs it 1.1 pts
  at 5w1s (0/10), and hurts prototypes further. No policy is best for every method.
* **Practical reading:** for the recommended method (fine-tuning), use augmentation; for
  the fast methods (prototypes, 1–2 ms per episode), do not.

## 3. Few-shot class-incremental learning (H4) — `configs/continual_mvtec.yaml`, `continual_neu.yaml`, `continual_mvtec_1shot.yaml`

MVTec-FSCIL: 5 sessions (validation products, then one novel product per session), 27 defect
types; NEU-CIL: 3 sessions × 2 steel-defect classes. Hyper-parameters were tuned on MVTec
**base** categories only (D14) and reused unchanged for NEU.

Final accuracy over all seen classes after the last session (10 seeds):

| strategy | MVTec 5-shot | MVTec 1-shot | NEU 5-shot | forgetting, MVTec 5-shot |
|---|---|---|---|---|
| NCM (frozen, prototypes only) | 56.2 ± 2.0 | 42.8 ± 1.3 | 91.7 ± 1.8 | 0.0 |
| fine-tune (naive) | 11.3 ± 2.8 | 8.4 ± 2.3 | 32.9 ± 0.5 | 63.6 |
| replay (2 exemplars/class) | 60.4 ± 2.0 | 44.4 ± 2.1 | **93.1 ± 2.0** | 3.3 |
| EWC | 57.9 ± 1.8 | 35.9 ± 1.7 | 34.7 ± 3.2 | 5.4 |
| LwF | 29.4 ± 3.0 | 24.2 ± 3.5 | 34.2 ± 1.5 | 40.2 |
| replay + EWC | **61.3 ± 2.5** | **47.0 ± 2.7** | 92.8 ± 2.0 | 0.9 |
| joint training (reference) | 62.8 ± 1.4 | 45.8 ± 1.4 | 97.7 ± 0.6 | 1.3 |

Significance (Wilcoxon over 10 seeds, Holm-adjusted per run; full tables in the report):

* Naive fine-tuning and LwF are significantly worse than NCM on all three benchmarks.
* MVTec 5-shot: replay (+4.2 pts) and replay+EWC (+5.1, 10/10 seeds) beat NCM significantly;
  EWC alone (+1.8, 8/10) does not survive correction (Holm p = 0.26).
* MVTec 1-shot: replay+EWC beats the adaptive selector (= replay) on 10/10 seeds (+2.6 pts,
  Holm p = 0.035); EWC alone is significantly *worse* than NCM (−6.9 pts).
* NEU: no strategy beats NCM significantly; only joint training does (+6.0 pts).

**Findings.**
* **Catastrophic forgetting is severe and replay removes most of it.** Naive fine-tuning
  forgets 64 points on MVTec. Two stored images per class cut that to 3, and adding EWC to
  replay to under 1.
* **EWC's benefit does not transfer across datasets.** With λ tuned on MVTec base categories
  it is useful on MVTec 5-shot but collapses to fine-tuning level on NEU (34.7 % vs 32.9 %)
  and hurts at 1-shot. The cause on NEU was not diagnosed; the Fisher information depends on
  the data, so a λ tuned on one dataset is not expected to transfer. Replay has no such
  sensitivity.
* **A frozen nearest-class-mean learner is a strong baseline** (1.4–5.1 points below the best
  method, at < 0.1 s of adaptation per sequence vs 5–8 s). On MVTec its forgetting is exactly
  zero, but that is a property of the protocol (one product per session; frozen features
  never confuse products), not a result about the method (RESEARCH.md, Protocols).
* With 1 shot, joint training is not an upper bound: replay+EWC exceeds it by 1.2 points
  (this pair was not tested for significance). A plausible (untested) explanation is that the
  extra regularisation matters more than seeing all data at once when there is one image per class.

## 4. Adaptive strategy selector (H5) — negative result

The selector predicts, from 7 session features, each strategy's gain over NCM and picks the
largest. It was trained on 200 simulated sessions built from base categories only.

* It chose **replay at every one of the 100 decisions** (40 MVTec 5-shot, 40 MVTec 1-shot,
  20 NEU). Its cross-validated "hit rate" of 81.5 % equals the share of simulated sessions
  in which replay is best, and its gain regressors explain little variance (CV R² = 0.08 for
  replay, 0.23 for EWC, 0.48 for LwF).
* So it equals the best *candidate* fixed strategy, and is significantly worse than
  replay+EWC at 1-shot (above). Replay+EWC was not among its candidates.
* Even a per-session **oracle** that picks the best candidate with hindsight gains little:
  +0.5 pts over the selector on MVTec 5-shot (Holm p = 0.48), +2.0 at 1-shot (Holm p = 0.11),
  −0.1 on NEU.

**Conclusion.** On these benchmarks the headroom for switching strategies between sessions
is small, and a combination applied throughout (replay+EWC) is worth more than choosing
per session. H5 is not supported. A selector would need either a candidate set with more
complementary strategies or richer session features; this was not attempted.

## 5. ProtoNet-initialised continual learner (H6) — `configs/continual_h6_protoinit.yaml`

Identical to the MVTec 5-shot study (§3) except that the learner's trainable `layer4` starts
from a meta-trained ProtoNet checkpoint instead of ImageNet. The earlier version of this
study could test only one checkpoint (selection kept the ImageNet weights on the other
seeds). This version uses, for each of the 10 seeds of §2, the best ProtoNet checkpoint
**after** at least one training iteration (iterations 250–1250, chosen on validation
categories), so every checkpoint is a genuinely meta-trained network. Each checkpoint
initialises 3 continual seeds (30 seeds in all); the baseline (`continual_h6_imagenet.yaml`)
runs the same 30 seeds from ImageNet. The analysed unit is the **checkpoint**: per
checkpoint, the effect is averaged over its 3 seeds, then tested across the 10 checkpoints
(Wilcoxon, Holm over the 7 strategies), and a one-way ANOVA asks whether checkpoints differ.

Final accuracy, ProtoNet start minus ImageNet start (pts; `results/analysis/continual_h6_protoinit/`):

| strategy | mean effect | 95 % CI over checkpoints | checkpoints with a positive effect | Holm p | checkpoints differ (ANOVA p) |
|---|---|---|---|---|---|
| NCM | −8.0 | −10.2 to −5.8 | 0/10 | 0.014 | 0.029 |
| fine-tune | +0.0 | −0.4 to +0.4 | 5/10 | 0.922 | 0.174 |
| replay | −2.7 | −4.2 to −1.2 | 1/10 | 0.020 | 0.003 |
| EWC | −8.4 | −12.4 to −4.4 | 1/10 | 0.020 | 0.0002 |
| LwF | −5.8 | −8.3 to −3.3 | 0/10 | 0.014 | 0.168 |
| replay + EWC | −2.1 | −3.6 to −0.5 | 2/10 | 0.039 | 0.005 |
| joint | −1.9 | −3.0 to −0.9 | 1/10 | 0.020 | 0.208 |

Forgetting rises with the ProtoNet start for EWC (+7.8 pts, 10/10 checkpoints, Holm p 0.014)
and LwF (+5.4, 9/10, p 0.029), and falls for naive fine-tuning (−2.4, p 0.014); the other
strategies show no significant change (`h6_forgetting.csv`).

**Findings.**
* **H6 is refuted.** Starting from meta-trained ProtoNet weights lowers final accuracy for
  every strategy that uses the features (6 of 7), significantly after correction, by 1.9 to
  8.4 pts. Naive fine-tuning is unaffected because it forgets almost everything either way.
* **The meta-trained features themselves are worse for these novel products:** NCM, which
  only uses the features, loses 8.0 pts. This agrees with §2, where validation-based
  selection preferred the ImageNet weights on 8 of 10 seeds.
* **Which checkpoint you start from matters.** For EWC, replay, replay+EWC and NCM the
  between-checkpoint variance exceeds the within-checkpoint (seed) variance (ANOVA p 0.0002
  to 0.03); EWC's effect ranges from −19.5 to +0.2 pts across checkpoints. A single
  checkpoint, as in the earlier version of this study, would have been misleading in size,
  though not in direction.

## 6. Compute

Measured on an RTX 2050 (4 GB). Continual: peak GPU memory 0.74–0.90 GB; adaptation time
per 5-session sequence is listed per strategy in the report (NCM 0.09 s, replay 5.6 s, joint
29 s on MVTec 5-shot). SimCLR pre-training: 100 epochs in about 4 minutes.

The registered fold study (§7) took 14.4 GPU hours for fold 0 and about 12 for fold 1; the
DINO MAML convergence run (§8) about 6.5 hours for three seeds. NCP itself needs about 3
minutes per fold and backbone for five seeds and all six arms.

## 7. Pre-registered fold study: five product splits and normal-centred prototypes

Questions, method, runs and tests were fixed in
[docs/PREREGISTRATION.md](docs/PREREGISTRATION.md) before any result; deviations are listed
there under *Amendments*. Five product-disjoint folds make each of the 15 products novel once
([docs/SPLITS.md](docs/SPLITS.md)). Five seeds per fold, 300 episodes per setting,
hyper-parameters re-tuned per fold on that fold's validation products. The **fold** is the
unit of inference (n = 5). The endpoint is mean accuracy over within-product 4-way 1- and
5-shot episodes. Method: [docs/METHOD.md](docs/METHOD.md).

### 7.1 Primary comparisons (confirmatory, Holm over 5)

| | comparison | mean diff (pts) | 95 % CI over folds | d_z | p (t, df = 4) | Holm p | folds |
|---|---|---|---|---|---|---|---|
| P1 | NCP − frozen prototypes, ResNet-18 | **+2.9** | +1.6 to +4.3 | 2.8 | 0.0034 | **0.011** | 5/5 |
| P2 | NCP − frozen prototypes, DINO | **+4.1** | +2.4 to +5.8 | 2.9 | 0.0028 | **0.011** | 5/5 |
| P3 | own-product centring − global centring, DINO | **+2.7** | +0.7 to +4.7 | 1.7 | 0.0186 | **0.037** | 5/5 |
| P4 | fine-tune − frozen prototypes, ResNet-18 | **+5.8** | +3.8 to +7.8 | 3.6 | 0.0013 | **0.006** | 5/5 |
| P5 | ProtoNet (meta) − frozen prototypes, ResNet-18 | **−1.2** | −2.2 to −0.3 | −1.6 | 0.0250 | **0.037** | 0/5 |

All five are significant after correction. The registered robustness check, an exact sign-flip
test over folds, gives p = 0.0625 for each, which is the smallest value five folds allow: the
significance therefore rests on the t-test's normality assumption, which five values cannot
check. The folds' novel products are disjoint, but their *base* products overlap, so P4 and
P5, which involve tuning or training on them, are not based on fully independent folds.

![Per-fold differences](docs/figures/prereg/primary_fold_differences.png)

### 7.2 Accuracy

Mean over folds ± standard deviation **between folds** (not an error bar on the comparison,
which is paired). wc4w10s has four folds: only one of fold 1's novel classes has the 15
images it needs.

| ResNet-18 | mixed 5w1s | mixed 5w5s | within 4w1s | within 4w5s | within 4w10s (4 folds) |
|---|---|---|---|---|---|
| frozen prototypes | 66.1 ± 4.4 | 74.6 ± 4.6 | 43.2 ± 4.7 | 56.1 ± 6.4 | 61.8 ± 7.0 |
| SimpleShot centring | 65.4 ± 3.9 | 74.2 ± 4.2 | 42.2 ± 4.1 | 55.2 ± 5.6 | 60.7 ± 5.5 |
| global normal centring | 65.5 ± 3.9 | 74.2 ± 4.3 | 42.4 ± 4.1 | 55.3 ± 5.7 | 60.7 ± 5.7 |
| NCP, centring only | 57.8 ± 7.4 | 69.1 ± 7.8 | 44.9 ± 5.2 | 56.1 ± 7.1 | 61.9 ± 6.9 |
| NCP, weighting only | 66.9 ± 4.2 | 75.7 ± 4.6 | 44.7 ± 4.6 | 57.9 ± 6.6 | 63.3 ± 7.7 |
| **NCP** | 58.5 ± 7.3 | 71.0 ± 7.3 | 46.5 ± 5.2 | 58.6 ± 7.2 | 64.2 ± 7.8 |
| linear probe | 66.4 ± 4.1 | 76.0 ± 4.4 | 44.1 ± 4.8 | 58.9 ± 6.3 | 65.8 ± 7.3 |
| fine-tune | **67.1 ± 5.1** | **78.6 ± 4.5** | **46.9 ± 6.5** | **64.0 ± 7.3** | **72.0 ± 8.3** |
| supervised base + prototypes | 66.9 ± 4.0 | 75.5 ± 4.0 | 44.5 ± 4.8 | 57.4 ± 6.5 | 62.7 ± 5.7 |
| ProtoNet (meta) | 65.3 ± 4.0 | 74.0 ± 4.3 | 41.9 ± 4.5 | 55.0 ± 5.8 | 60.0 ± 5.6 |
| MAML | 61.9 ± 5.9 | 66.1 ± 6.0 | 38.1 ± 5.8 | 44.1 ± 8.6 | 47.6 ± 11.6 |
| first-order MAML | 63.2 ± 5.7 | 68.2 ± 6.2 | 39.8 ± 4.7 | 48.5 ± 6.9 | 52.3 ± 9.7 |
| ANIL | 62.7 ± 5.7 | 68.0 ± 5.8 | 39.3 ± 5.6 | 47.6 ± 8.0 | 51.5 ± 9.7 |

| DINO ViT-S/16 | mixed 5w1s | mixed 5w5s | within 4w1s | within 4w5s | within 4w10s (4 folds) |
|---|---|---|---|---|---|
| frozen prototypes | 71.7 ± 5.5 | 81.7 ± 5.2 | 52.4 ± 8.3 | 67.6 ± 9.4 | 74.4 ± 8.5 |
| SimpleShot centring | 71.7 ± 5.6 | 81.7 ± 5.3 | 52.5 ± 8.3 | 67.7 ± 9.5 | 74.4 ± 8.5 |
| global normal centring | 71.8 ± 5.6 | 81.8 ± 5.3 | 52.6 ± 8.3 | 67.7 ± 9.4 | 74.4 ± 8.5 |
| NCP, centring only | 67.6 ± 8.2 | 80.1 ± 7.3 | 56.1 ± 8.9 | 69.7 ± 9.6 | 75.4 ± 8.3 |
| NCP, weighting only | 72.1 ± 5.2 | 82.5 ± 4.7 | 53.2 ± 7.9 | 68.9 ± 8.7 | 75.3 ± 8.1 |
| **NCP** | 68.6 ± 7.6 | 81.5 ± 6.3 | **57.2 ± 8.1** | 71.0 ± 8.7 | 76.5 ± 7.8 |
| linear probe | 72.0 ± 5.5 | 84.0 ± 3.9 | 53.5 ± 8.5 | 71.7 ± 7.0 | 78.8 ± 6.3 |
| fine-tune | 72.3 ± 4.9 | **85.3 ± 2.8** | 55.1 ± 7.8 | **74.6 ± 4.6** | **80.9 ± 4.0** |
| supervised base + prototypes | **72.8 ± 3.8** | 82.7 ± 3.4 | 54.6 ± 6.2 | 70.0 ± 6.4 | 73.8 ± 7.1 |

NCP costs the same per episode as frozen prototypes (about 1.8 ms at 5w5s); fine-tuning
takes 0.7 to 1.4 s, depending on the tuned number of steps.

### 7.3 Secondary comparisons (Holm over 26)

Only two survive correction, both on ResNet-18: variance weighting alone beats frozen
prototypes (+1.7, 5/5 folds, Holm p = 0.031), and NCP beats centring alone (+2.0, 5/5,
Holm p = 0.042). Everything else is "not detected", including these, which matter for use:

* **NCP is worse on mixed-product 1-shot episodes**: −7.5 pts on ResNet-18 and −3.0 on DINO,
  in 5/5 folds each (uncorrected p = 0.013 and 0.036; Holm p = 0.28 and 0.57). Centring removes the
  product identity, which is most of the signal when classes come from different products.
  This cost was visible in the pre-run smoke test too (Amendment A1).
* **NCP does not replace fine-tuning.** On ResNet-18 it is 2.9 pts behind in 5/5 folds (Holm
  p = 0.12); on DINO the difference is −0.8 with an interval of −7.0 to +5.5, so neither is
  shown better.
* Fine-tuning on DINO is ahead of prototypes in 5/5 folds (+4.8) but two folds carry most of it
  (interval −1.4 to +11.1).

**NCP against a linear probe** (post hoc: not registered, uncorrected, added after an audit on
2026-12-26). On the endpoint NCP is +1.0 pts on ResNet-18 (−0.02 to +2.1, 4/5 folds) and +1.5 on
DINO (−0.1 to +3.0). Both intervals include zero, so NCP is **not shown to beat a linear
probe**, a baseline that needs no defect-free images. The linear probe was also tuned on
mixed-product episodes while NCP's λ was chosen on within-product ones, which favours NCP;
[docs/FAIR_TUNING.md](docs/FAIR_TUNING.md) is a plan to remove this difference; it has not been run.

**Calibration** (temperature fitted on base-class episodes only): NCP's expected calibration
error is not detectably different (14.4 vs 14.7 % on ResNet-18, 13.6 vs 16.7 % on DINO; Holm
p = 1.0 for both). All four are poorly calibrated on new products. Negative log-likelihood,
which was not in the registered family, is lower for NCP on DINO (1.19 vs 1.35, uncorrected
p = 0.004).

![NCP arms](docs/figures/prereg/ncp_ablation.png)

Full tables: `results/analysis/prereg/`.

### 7.4 Checkpoint selection on the larger validation sets

Seeds (of 5) for which validation kept the *untrained* weights:

| method (ResNet-18) | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 | total |
|---|---|---|---|---|---|---|
| supervised base | 2 | 0 | 0 | 0 | 3 | 5/25 |
| ProtoNet (meta) | 5 | 5 | 5 | 2 | 5 | 22/25 |
| MAML | 5 | 2 | 3 | 4 | 0 | 14/25 |
| first-order MAML | 5 | 2 | 5 | 5 | 5 | 22/25 |
| ANIL | 5 | 1 | 0 | 4 | 3 | 13/25 |

Going from 6 to 14–16 validation classes did not remove the effect, so the small validation
set was not its main cause. Training loss falls while validation accuracy falls
([curves](docs/figures/prereg/training_curves.png)): meta-training on about 45 base classes
overfits. P5 therefore mostly compares ImageNet weights under ProtoNet's distance with
ImageNet weights under cosine, as in §2.

### 7.5 What the folds say about the earlier conclusions (Q1)

* **H2 stays refuted, now with a significant test:** fine-tuning beats prototypes on ResNet-18
  for new products (P4).
* **H3 stays unsupported:** every ResNet meta-learner is below frozen prototypes in 5/5 folds;
  P5 is significant, the MAML-family differences are not after correction.
* **"Supervised base pre-training is the best DINO method" (§2c) does not generalise.** Over
  folds, fine-tuning and NCP are above it on the endpoint (64.8, 64.1 and 62.3). This was not a
  registered comparison, so it is descriptive.
* Accuracy depends strongly on which products are novel: frozen DINO prototypes range from
  49.6 to 71.3 on the endpoint across folds. Single-split numbers in §1–§6 should be read
  with that in mind.

### 7.6 NCP in relation to earlier work

Product assignment is nearly free: at least 99.1 % of novel images are assigned to the right
product without labels. The selected λ was 0.25 in every ResNet fold; on DINO it was 0 in
three folds, 0.25 and 0.5, so shrinkage matters little there.

Using normal images for defect-type classification is **not new**. PatchProto
([Wang & Zhuo 2023](https://arxiv.org/abs/2310.04688)) uses them to extract defective regions
as prototypes, and Liu et al. ([2024](https://arxiv.org/abs/2406.05645)) combine PatchCore,
which is built on normal images, with a RelationNet for the same task on MVTec AD. The second
paper was found only after the runs, and the registration described the first wrongly
(Amendment A2). MVREC ([AAAI 2025](https://arxiv.org/abs/2412.16897)) uses AlphaCLIP region
features on its own MVTec-FS benchmark. Subtracting a feature mean comes from SimpleShot
([Wang et al. 2019](https://arxiv.org/abs/1911.04623)). What this study adds is a training-free
image-level variant, with an ablation showing that the *product-specific* reference is what
helps on DINO (P3; on ResNet-18 the same contrast is +1.7 and not detected), while
SimpleShot and global centring gain nothing, tested on five product splits.
**None of these methods was run here,** so nothing is claimed about NCP against them, and no
state-of-the-art claim is made. The review was a keyword search, not a systematic one.

## 8. Does DINO MAML converge? (Q3, exploratory) — `configs/dino_maml_convergence.yaml`

§2c left second-order MAML on DINO under-trained: its validation accuracy was still rising at
1500 iterations. Here the budget is 6000 with patience of 2000 iterations (default split, 3
seeds). The convergence criterion was registered: a seed has converged if patience stopped it.

| seed | best iteration | iterations run | best validation accuracy | outcome |
|---|---|---|---|---|
| 0 | 1000 | 3000 | 79.9 | converged |
| 1 | 5000 | 6000 | 75.1 | **budget-limited** |
| 2 | 3750 | 5750 | 77.1 | converged |

Novel-class accuracy at the best checkpoint within each budget (mean ± 95 % CI, 3 seeds):

| budget | 5w1s | 5w5s | 10w5s | within 4w1s | within 4w5s | within 4w10s |
|---|---|---|---|---|---|---|
| 1500 | 74.7 ± 3.7 | 70.7 ± 2.5 | 55.3 ± 4.8 | 42.6 ± 8.4 | 37.5 ± 1.7 | 36.6 ± 1.8 |
| 3000 | 74.3 ± 2.6 | 70.9 ± 2.7 | 55.2 ± 4.4 | 41.9 ± 5.3 | 38.4 ± 5.6 | 37.1 ± 2.7 |
| 4500 | 75.6 ± 5.0 | 73.0 ± 3.3 | 57.5 ± 9.3 | 44.4 ± 7.0 | 40.6 ± 9.1 | 39.5 ± 7.6 |
| 6000 | 74.4 ± 4.8 | 72.6 ± 3.6 | 57.2 ± 8.9 | 43.2 ± 8.9 | 41.2 ± 9.9 | 40.0 ± 8.8 |
| *frozen prototypes (§2c, 5 seeds)* | *79.3* | *85.1* | *73.9* | *53.3* | *65.8* | *69.2* |

![DINO MAML convergence](docs/figures/prereg/dino_maml_convergence.png)

**Finding.** Quadrupling the budget changes accuracy by −0.3 to +3.7 points and leaves MAML 5
to 29 points below frozen prototypes. Two of three seeds converged and one did not, so
convergence is shown only in part; but too few iterations does not explain MAML's deficit.
Accuracy does not rise with more shots within a product (43 → 41 → 40), which points at the
adaptation rule (five steps from a zero-initialised head, meta-trained on 5-shot episodes) rather
than at training length. That was not tested.
