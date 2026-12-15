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
| H2 | Prototypes beat fine-tuning at ≤ 5 shots | _see §2_ | |
| H3 | Meta-learning beats plain transfer | _see §2_ | |
| H4 | Replay/EWC reduce forgetting vs fine-tuning | **Supported** (EWC only on MVTec) | forgetting 63.6 → 3.3 (replay), 5.4 (EWC) on MVTec 5-shot |
| H5 | Adaptive per-session selector beats every fixed strategy | **Not supported** | selector chose replay at every session; replay+EWC ≥ adaptive |
| H6 | ProtoNet initialisation helps the continual learner | _see §5_ | |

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

_Run in progress._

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

_Run pending (needs the ProtoNet checkpoints from §2)._

## 6. Compute

Measured on an RTX 2050 (4 GB). Continual: peak GPU memory 0.74–0.90 GB; adaptation time
per 5-session sequence is listed per strategy in the report (NCM 0.09 s, replay 5.6 s, joint
29 s on MVTec 5-shot). SimCLR pre-training: 100 epochs in about 4 minutes.
