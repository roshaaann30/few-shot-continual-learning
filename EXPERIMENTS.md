# Experiments and results

Every number below is taken from the generated report [`docs/figures/RESULTS.md`](docs/figures/RESULTS.md),
which `fscl report` builds from the run records in `results/runs/`. Protocols, metrics and
hypotheses are defined in [`docs/RESEARCH.md`](docs/RESEARCH.md); commands are in
[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

Accuracies are in percent. "±" is a 95 % t-interval over seeds (3 seeds for few-shot,
10 for continual). Paired comparisons use the same episodes or sessions for every method.

## Summary of findings

| | Hypothesis | Verdict | Evidence |
|---|---|---|---|
| H1 | Self-supervised representations transfer better | **Supported for DINO vs DeiT; refuted for in-domain SimCLR** | DINO > DeiT in 18/18 cells (+3.0 pts); SimCLR < ImageNet in 17/18 (−3.1 pts) |
| H2 | Prototypes beat fine-tuning at ≤ 5 shots | **Refuted** | fine-tuning wins 27/27 cells (+5.1 pts), including every 1-shot setting, at ~800× the adaptation cost |
| H3 | Meta-learning beats plain transfer | **Not supported** | every meta-learner loses to frozen prototypes in 27/27 cells; supervised base pre-training wins 27/27 (+1.6) |
| H4 | Replay/EWC reduce forgetting vs fine-tuning | **Supported** (EWC only on MVTec) | forgetting 63.6 → 3.3 (replay), 5.4 (EWC) on MVTec 5-shot |
| H5 | Adaptive per-session selector beats every fixed strategy | **Not supported** | selector chose replay at every session; replay+EWC ≥ adaptive |
| H6 | ProtoNet initialisation helps the continual learner | **Not supported** (one checkpoint) | the meta-trained start lowers final accuracy in 23/28 cells (−2 to −6 pts per strategy); untested for significance |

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

## 2. Few-shot methods (H2, H3) — `configs/fewshot_main.yaml`

ImageNet ResNet-18, 300 paired episodes × 3 seeds per setting on the novel categories. All
base-category training (meta-learners, supervised pre-training) selects its checkpoint on the
validation categories; fine-tuning picks its step count and learning rate the same way
(50 steps, lr 1e-4 on every seed). Test episodes are never used for selection.

| method | 5w5s | 10w5s | within 4w1s | within 4w5s | within 4w10s | ms / episode (5w5s) |
|---|---|---|---|---|---|---|
| frozen prototypes | 79.4 ± 2.4 | 65.0 ± 1.1 | 43.5 ± 3.7 | 53.9 ± 4.5 | 57.6 ± 3.6 | 1.6 |
| linear probe | 80.6 ± 2.6 | 66.2 ± 0.6 | 43.9 ± 3.5 | 56.4 ± 3.6 | 61.7 ± 4.5 | 204 |
| fine-tune (layer4 + head) | **82.0 ± 2.8** | **70.3 ± 1.2** | **46.9 ± 2.7** | **61.0 ± 4.0** | **69.4 ± 3.8** | 1239 |
| supervised base pre-training + prototypes | 80.2 ± 2.3 | 66.7 ± 1.8 | 46.1 ± 3.0 | 56.0 ± 2.1 | 59.1 ± 2.8 | 1.6 |
| ProtoNet (meta-trained) | 78.3 ± 1.7 | 63.1 ± 5.4 | 42.1 ± 6.1 | 52.3 ± 8.3 | 55.8 ± 9.2 | 1.3 |
| MAML (second order) | 72.2 ± 4.4 | 46.9 ± 15.9 | 34.9 ± 8.3 | 39.2 ± 14.8 | 41.8 ± 17.0 | 108 |
| first-order MAML | 70.9 ± 11.6 | 48.6 ± 11.2 | 36.4 ± 14.7 | 40.8 ± 18.8 | 43.1 ± 19.4 | 122 |
| ANIL | 72.8 ± 8.2 | 51.3 ± 7.2 | 37.5 ± 12.4 | 42.8 ± 14.6 | 44.4 ± 16.3 | 59 |

All nine settings (including 5w1s, 5w10s, 10w1s, 10w10s) are in the generated report.
Paired over all 27 (setting × seed) cells, against frozen prototypes:

| comparison | cells favouring first | mean diff (pts) | range |
|---|---|---|---|
| fine-tune − prototypes | 27/27 | +5.1 | +0.6 to +12.2 |
| supervised base − prototypes | 27/27 | +1.6 | +0.4 to +3.8 |
| linear probe − prototypes | 27/27 | +1.5 | +0.0 to +4.4 |
| ProtoNet (meta) − prototypes | 0/27 | −1.5 | −5.0 to −0.1 |
| ANIL − prototypes | 0/27 | −9.5 | −18.5 to −1.7 |
| first-order MAML − prototypes | 0/27 | −11.3 | −21.0 to −1.6 |
| MAML − prototypes | 0/27 | −12.0 | −28.5 to −2.6 |

**Findings.**
* **H2 is refuted: fine-tuning wins even at 1 shot.** It beats frozen prototypes in every
  cell, including all three 1-shot settings (+0.8, +2.0 and +3.4 pts at 5-way, 10-way and
  within-product), and the margin grows with shots (+11.8 at within-product 10-shot). The
  price is adaptation cost: about 1.2 s per episode against 1.6 ms, roughly 800×.
* **H3 is not supported: no meta-learner beats plain transfer.** Every meta-learner is below
  frozen ImageNet prototypes in all 27 cells. The only base-category training that helps is
  ordinary supervised classification (+1.6 pts, 27/27), whose validation accuracy also rises
  steadily during training on every seed (about 0.69 → 0.77).
* **Episodic meta-training on 745 base images is unstable.** Validation accuracy fluctuates
  and often falls below its starting value. Checkpoint selection therefore kept the untrained
  weights (iteration 0) for ProtoNet on seeds 1 and 2, and for first-order MAML and ANIL on
  seed 2; those untrained seeds are the best seeds of their methods at 5w5s. The MAML family's
  wide intervals come from seed-to-seed swings of more than 10 pts (e.g. MAML 10w5s: 53.0, 47.6,
  40.2).
* **The ProtoNet row mixes two effects.** ProtoNet is evaluated with the unnormalised squared
  Euclidean distance it is trained with (Snell et al.), frozen prototypes with L2-normalised
  features. On seeds 1 and 2 the weights are identical to ImageNet's, so their gap (−0.5 pts on
  average) is the distance metric alone; on seed 0, the only seed where meta-training changed
  the weights, the gap is −3.4 pts. Meta-training itself therefore cost about 3 pts on the
  one seed where it was selected.
* MAML here uses a zero-initialised per-episode head (D15). Its deficit is not a missing
  second-order term: first-order MAML and ANIL are no better.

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

## 5. ProtoNet-initialised continual learner (H6) — `configs/continual_mvtec_protoinit.yaml`

Identical to the MVTec 5-shot study (§3, same 10 seeds and sessions) except that the
learner's trainable `layer4` starts from the ProtoNet checkpoint of §2 instead of ImageNet.
Continual seed *s* uses the checkpoint of few-shot seed *s* mod 3.

**Only one real checkpoint was tested.** Checkpoint selection kept the ImageNet weights for
ProtoNet seeds 1 and 2 (§2), so continual seeds 1, 2, 4, 5, 7 and 8 started from weights
bit-identical to the baseline and reproduce it (largest difference 0.5 pts, GPU
non-determinism). Only seeds 0, 3, 6 and 9 test the hypothesis, and they all share one
meta-trained checkpoint. The generated report averages all 10 seeds and therefore dilutes
the effect; the table below uses the four informative seeds.

Final accuracy, ProtoNet start minus ImageNet start, paired by seed (pts):

| strategy | seed 0 | seed 3 | seed 6 | seed 9 | mean |
|---|---|---|---|---|---|
| NCM | −5.9 | −2.9 | −4.9 | −8.8 | −5.6 |
| fine-tune | +0.0 | +0.3 | +0.2 | −0.5 | −0.0 |
| replay | −2.9 | −1.3 | −3.3 | −1.3 | −2.2 |
| EWC | −5.4 | −4.5 | −5.6 | +0.3 | −3.8 |
| LwF | −1.9 | −8.5 | −6.4 | −3.3 | −5.0 |
| replay + EWC | −5.1 | −2.2 | −3.5 | −3.7 | −3.6 |
| joint | −3.4 | +0.0 | −5.3 | −4.9 | −3.4 |

**Findings.**
* **H6 is not supported; the evidence points the other way.** With the meta-trained start,
  final accuracy drops in 23 of the 28 strategy × seed cells, by 2–6 pts on average, for every
  strategy except naive fine-tuning (which forgets everything either way). NCM's drop (−5.6)
  shows the meta-trained features themselves are worse for these novel products, consistent
  with ProtoNet's −3.4 on few-shot seed 0.
* This is the effect of **one** checkpoint, so it says nothing about seed-to-seed variance
  of meta-training. With four informative seeds no test reaches significance (the smallest
  attainable two-sided Wilcoxon p is 0.125), and none is claimed.

## 6. Compute

Measured on an RTX 2050 (4 GB). Continual: peak GPU memory 0.74–0.90 GB; adaptation time
per 5-session sequence is listed per strategy in the report (NCM 0.09 s, replay 5.6 s, joint
29 s on MVTec 5-shot). SimCLR pre-training: 100 epochs in about 4 minutes.
