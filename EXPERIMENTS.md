# Experiments and results

Every number below is taken from the generated report [`docs/figures/RESULTS.md`](docs/figures/RESULTS.md),
which `fscl report` builds from the run records in `results/runs/`, or from the analysis
tables that `fscl analyze` writes to `results/analysis/` (raw per-seed CSV + summaries). Protocols, metrics and
hypotheses are defined in [`docs/RESEARCH.md`](docs/RESEARCH.md); commands are in
[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

Accuracies are in percent. "±" is a 95 % t-interval over seeds (3 seeds for the
representation study, 10 for the main few-shot study and continual learning). Paired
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
| H2 | Prototypes beat fine-tuning at ≤ 5 shots | **Refuted** | fine-tuning beats frozen prototypes on 60/60 MVTec and 20/20 NEU (setting × seed) pairs (+5.2 / +6.0 pts), including every 1-shot setting, at ~700× the adaptation cost; not significant after Holm correction (floor 0.109, see above) |
| H3 | Meta-learning beats plain transfer | **Not supported** | every meta-learner loses to frozen prototypes on 60/60 MVTec pairs; supervised base pre-training wins 60/60 (+1.6) |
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
