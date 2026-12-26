# Project evaluation — 2026-12-20 (DINO study: 5 vs 10 seeds)

**Conflict of interest.** The evaluator (Claude) wrote almost all of this code. To limit
self-grading bias, every finding below cites a file, a test or a result file inspected
today, and scores were set before writing the roadmap. Treat this as a careful
self-review, not an independent one.

**State evaluated.** `master` at `9231c10`. Augmentation ablation: runs finished, **not
yet analysed or written up**. DINO main study: seed 0 of 10 running, no DINO results
inspected beyond log lines.

**Update 2026-12-21 (no re-scoring).** The 5-seed DINO study and the augmentation
ablation are now finished, analysed (`fscl analyze compare`, new and tested) and written up
in EXPERIMENTS.md §2c and §2d. That was the condition of the "5 seeds" column, which this
update does not re-score. Two facts the projection did not know: DINO changes the best
MVTec method (supervised base pre-training, not fine-tuning) and makes H2 a tie at mixed
1-shot; and augmentation hurts every prototype method on every seed. The one-episode MAML
chunks made a DINO seed take 72 min, so 10 seeds would have cost about 6 more GPU hours,
not 34 (recorded in D29).

## How it was verified

| Check | Result | Status |
|---|---|---|
| Full test suite (`pytest -q`), today | 121 passed (7 min 16 s); 18 MAML/ViT tests re-run after the last change | Verified |
| `ruff check`, `ruff format --check`, `mypy src` | clean | Verified |
| GitHub Actions, last 4 pushes (incl. `9231c10`) | all green (lint, type, tests, migrations, pip-audit, Docker build) | Verified (`gh run list`) |
| Main-study numbers in EXPERIMENTS.md §2 vs `results/analysis/fewshot_main10/summary_accuracy.csv` | 5w1s, 5w5s, wc4w5s, NEU 5w5s rows match | Spot-checked |
| MAML second-order gradient | finite-difference test `tests/test_fewshot.py::test_second_order_maml_gradient_matches_finite_differences` | Verified |
| Gradient accumulation equivalence | `test_maml_gradient_accumulation_matches_full_meta_batch`; fails when reweighting is removed | Verified (mutation-tested) |
| Fresh-clone reproduction of any result table on another machine | not done | **Unverified** |
| PostgreSQL backend under load | CI uses SQLite; Postgres only via docker-compose | **Unverified** |
| Augmentation ablation and DINO conclusions | not analysed | **Not available** |

## A. Executive summary

* **Project:** Few-Shot & Continual Learning Intelligence System.
* **Research problem:** can a defect classifier learn new MVTec AD defect types from 1–10
  images (few-shot), and keep earlier classes across sessions (continual)?
* **Technologies:** PyTorch, timm, scikit-learn, SciPy, FastAPI, SQLAlchemy + Alembic,
  MLflow, Docker, GitHub Actions, uv.
* **Overall:** a rigorous empirical benchmark study with honest negative results and
  solid engineering. It is a reproduction-and-comparison study, not a new method.
* **Biggest strength:** the methodology hygiene: product-level splits, validation-only
  selection, equal-budget tuning, paired episodes, 10 seeds, pre-stated hypotheses, and
  bugs caught by experiments and fixed with regression tests.
* **Biggest weakness:** every few-shot result comes from **one fixed class split** with
  4 novel products (21 classes) and a 6-class validation set. Seeds vary episodes and
  training noise, not which products are novel, so the ± intervals understate the real
  uncertainty and "generalises to unseen defects" rests on one partition.
* **Research contribution:** careful empirical findings (fine-tuning > meta-learning on
  this data; within-product episodes remove a product-recognition shortcut; ProtoNet
  initialisation hurts continual learning). No new algorithm.

## B. Final score

| Scenario | /100 | /10 | Classification |
|---|---|---|---|
| Now (ablation not written up, DINO running) | 79.7 | **8.0** | Very strong implementation |
| + ablation write-up + DINO, **5 seeds** | 81.9 | **8.2** | Very strong implementation |
| + ablation write-up + DINO, **10 seeds** | 82.6 | **8.3** | Very strong implementation |

The two projections credit DINO as a second-backbone robustness check, whatever its
outcome, provided it is reported honestly. They are not a prediction of DINO's results.

* **Confidence:** medium-high on the code and protocol (read and tested), medium on the
  research scores (judgement), low on reproducibility from a fresh clone (not tried).
* **Evidence completeness:** about 85 % of source inspected (all ML, data, statistics,
  continual, API route list, DB schema, CI); not re-read in depth: `viz/report.py`,
  `inference.py`, `worker.py`, `ssl/simclr.py` training loop, migrations.

**Correction to my earlier answers in chat.** I said "about 8.5 now, about 9 with DINO".
Under this rubric (30 % weight on originality and generalisation) the numbers are lower:
8.0 now and 8.2–8.3 with DINO. The rubric weights original contributions and
cross-split generalisation heavily, and those are the project's weakest areas. DINO
does not fix either.

## C. Category scorecard

| # | Category | W | Now | 5 seeds | 10 seeds |
|---|---|---|---|---|---|
| 1 | ML architecture and system design | 10 | 8.5 | 8.5 | 8.5 |
| 2 | ML implementation quality | 15 | 12.5 | 12.8 | 12.8 |
| 3 | Research depth and originality | 15 | 10.5 | 10.9 | 11.0 |
| 4 | Methodology and rigour | 15 | 12.0 | 12.6 | 13.0 |
| 5 | Performance and generalisation | 10 | 7.0 | 7.8 | 8.0 |
| 6 | Continual learning | 10 | 8.0 | 8.0 | 8.0 |
| 7 | Data engineering | 5 | 4.0 | 4.0 | 4.0 |
| 8 | Software engineering | 8 | 7.0 | 7.0 | 7.0 |
| 9 | Testing and reproducibility | 5 | 4.3 | 4.3 | 4.3 |
| 10 | MLOps and infrastructure | 4 | 3.2 | 3.2 | 3.2 |
| 11 | Documentation | 3 | 2.7 | 2.8 | 2.8 |
| | **Total** | 100 | **79.7** | **81.9** | **82.6** |

**1. Architecture (8.5/10).** Frozen, cached trunk plus a tunable top (ResNet `layer4`,
ViT last block, `models/backbones.py`, `split_vit`) makes 10-seed studies feasible on a
4 GB GPU. One `FeatureBank` serves all methods, so they see the same images. Per-seed
resumable partials survive pauses. *Gap:* the design caps adaptation at the last block,
so "fine-tune" means last-block fine-tuning; full fine-tuning is never compared. *Full
marks:* one experiment showing the last-block cap does not change the ranking.

**2. Implementation (12.5/15).** Verified: true second-order MAML (finite-difference test),
zero-initialised per-episode head (`fewshot/meta.py`, `MAMLLearner.adapt`), first-order
MAML and ANIL, ProtoNet with squared Euclidean distance, Baseline++-style fine-tuning
(`fewshot/core.py`), online EWC with head protection, LwF, replay
(`continual/learner.py`), and the standard forgetting, BWT and FWT definitions
(`metrics.py`). *Gaps:* (a) two serious bugs, augmented-support indexing and the ViT
double backward, were found by experiments rather than tests (both now have regression
tests); (b) no Matching or Relation Networks (defensible: they are dominated in the
literature, but the omission should be stated); (c) MAML's test-time inner loop starts
from a zero head with ≤5 steps. MAML at 5w5s (68.9) is below frozen prototypes at 1-shot
(74.2), which suggests its adaptation is under-powered rather than meta-learning being
useless. The equal-budget search covered `inner_steps` only up to 5.

**3. Research (10.5/15).** Six hypotheses were stated in `docs/RESEARCH.md` before the
runs. Negative results are reported (H2, H3, H5, H6 refuted or unsupported). The
within-product episode design is a real insight: a random network gets 69.7 % on mixed
5w1s but 37.0 % within-product. The H6 analysis with checkpoints as the unit is sound.
*Gaps:* no new method; the adaptive selector (H5) collapsed to "always replay", so it
made no non-trivial decision; SimCLR's failure (−3.1 pts) was not ablated. *Full marks:*
one original, tested contribution (see K).

**4. Methodology (12.0/15).** Product-level class splits with disjointness asserts
(`data/splits.py`), validation-only checkpoint selection (`meta_train`), equal-budget
tuning scored on validation episodes seeded apart from selection episodes
(`experiments/tune.py`), paired episodes, t-intervals, Wilcoxon and Holm (`analysis.py`,
`metrics.py`). *Gaps, by severity:*
1. **One fixed class split** (`MVTEC_CLASS_SPLIT`): 21 novel classes from 4 products;
   split variance is unmeasured.
2. **6 validation classes** (toothbrush, wood) for checkpoint and hyper-parameter
   selection. This is noisy, and a likely reason MAML kept iteration 0 on 10/10 seeds and
   ProtoNet on 8/10.
3. **The Holm family was designed too large:** 56 comparisons with 10 seeds gives a
   floor of p = 0.109. This is honestly reported, but it is a design error: a
   confirmatory study should pre-state a small primary family.
4. Representation study (H1) on 3 seeds.
5. MVTec repurposed: anomalous test images only, 8–30 per class (median 17), and
   `combined` classes mix defects (label noise).

DINO adds a second backbone (+1.0 with 10 seeds, +0.6 with 5). Neither fixes items 1–3.

**5. Performance and generalisation (7.0/10).** Cross-domain NEU-CLS with no retraining
gives the same ranking (fine-tune 97.8 % at 5w5s). Absolute within-product accuracy is
modest: 61.5 % at 4-way 5-shot, chance 25 %. Generalisation across class partitions is
untested. DINO adds a second backbone: +0.8 with 5 seeds, +1.0 with 10. With only 5
seeds a ~1-point backbone effect may come out "unclear".

**6. Continual learning (8.0/10).** Class-incremental with a growing cosine head and
imprinting, 6 strategies plus a joint upper bound. R-matrix evaluation over all seen
classes (`continual/protocol.py::run_sequence`) is the correct class-incremental
protocol. Forgetting drops from 63.6 to 3.3 with replay; H6 is significant with
checkpoints as the unit. *Gaps:* short sequences, no memory-versus-accuracy curve over
buffer size, and the strategy hyper-parameters were tuned by a separate script, not the
equal-budget tuner.

**7. Data (4.0/5).** Content fingerprints and split ids, a pinned dataset revision
(`docs/DATASETS.md`), leakage asserts, licence documented (CC BY-NC-SA). *Gap:* no data
validation report (duplicates, near-duplicates across splits).

**8. Software engineering (7.0/8).** Typed (mypy-clean), ruff-clean, clear module
boundaries, config-driven runners, error handling for OOM and divergence in tuning.
*Gaps:* `experiments/fewshot.py` (688 lines) mixes orchestration, fitting and evaluation;
the second-order kernel choice is a global context manager rather than a backbone
property.

**9. Testing and reproducibility (4.3/5).** 121 tests, 89 % coverage in CI (last
documented run), regression tests that fail on old code, mutation-checked equivalence
test, locked `uv.lock`, seeded everything. *Gap:* no recorded fresh-clone reproduction
of a result table; GPU non-determinism is not quantified.

**10. MLOps (3.2/4).** Docker image built in CI, docker-compose with PostgreSQL, Alembic
migrations tested up/down/up, MLflow mirror, model registry table, separate worker with
heartbeats and a single-active-job constraint (`db/models.py::JobRow`). *Gap:* no
monitoring or drift checks for the prediction API; Postgres not exercised in CI. This is
appropriate scope: more infrastructure would not add score.

**11. Documentation (2.7/3).** README with diagram, ARCHITECTURE, RESEARCH (hypotheses),
EXPERIMENTS (every number traced to a file), ENGINEERING_DECISIONS (D1–D28, bugs A–C),
REPRODUCIBILITY, API, and DATASETS docs. *Gap:* `EVALUATION.md` (2026-12-16) is stale and
should be replaced or marked superseded.

## D. Top 10 strengths

1. Leakage control by product, asserted in code (`splits.py::assert_disjoint`).
2. Equal-budget, validation-only hyper-parameter search with failed trials counted
   (`tune.py`).
3. Second-order MAML verified against finite differences.
4. Paired design: every method sees the same 300 episodes per seed and setting.
5. Within-product episodes that remove the product-recognition shortcut.
6. Honest negative results and a published significance floor instead of a redefined family.
7. Bugs found by experiments, then fixed with failing-first regression tests and quarantined runs.
8. Cross-domain NEU evaluation without retraining.
9. Correct class-incremental protocol and metrics, with a joint upper bound.
10. Engineering that runs: CI green, Docker built, migrations, resumable studies.

## E. Top 10 weaknesses (most severe first)

1. One class split; split variance unmeasured. *(Methodology, generalisation: about −3 pts)*
2. No original method or mechanism-level finding. *(Research: about −3 pts)*
3. 6-class validation set drives checkpoint and hyper-parameter selection. *(−1)*
4. Holm family too large for the seed count; no confirmatory primary family. *(−1)*
5. Meta-learners effectively untrained (iteration 0 kept): the H3 verdict is about this
   training budget and selection set, not meta-learning in general. *(−1)*
6. Adaptive selector made no non-trivial decision (H5). *(−0.5)*
7. Fine-tuning capped at the last block; full fine-tuning not compared. *(−0.5)*
8. Modest absolute within-product accuracy; no local or patch-level features tried for
   small, local defects. *(−0.5)*
9. SimCLR failure not ablated. *(−0.3)*
10. No fresh-clone reproduction record. *(−0.3)*

## F. Critical issues

* **Verified implementation bugs (all fixed):** augmented-support indexing (bug B), MLflow
  metric names, ViT second-order MAML crash (bug C). No open correctness bug was found
  today.
* **Methodology problems:** weaknesses 1, 3, 4 and 5 above.
* **Security:** API key compared with `hmac.compare_digest`, upload limits, path
  validation (read in `api/app.py`); not re-probed today.
* **Performance:** second-order MAML on ViT needs the math attention kernel. With
  1-episode chunks it fits in 4 GB, but it is still about 3 h per seed of the DINO study
  (measured on seed 0, before the chunk-1 default).
* **Architecture:** the trunk/top split caps adaptation depth (weakness 7).
* **Needs investigation:** whether MAML with more test-time steps, or a non-zero head,
  closes the gap to fine-tuning.

## G. ML research assessment (short)

* **Few-shot:** balanced N-way K-shot sampler, support and query disjoint, mixed and
  within-product modes (`data/episodes.py`). Prototypes and linear probe are standard.
  Fine-tuning with a cosine head from prototypes is a strong, correct baseline.
* **Meta-learning:** correct inner and outer loops, first and second order, ANIL. The
  weak result is a credible finding for this data size (46 base classes, 745 images), but
  it is confounded by the selection set (weakness 3).
* **Continual:** correct protocol; EWC on head rows is a justified, documented deviation.
* **Self-supervised:** DINO vs DeiT is a clean matched comparison. In-domain SimCLR is
  implemented but under-explored.
* **Transfer:** ImageNet vs random vs SSL backbones, plus NEU cross-domain. Negative
  transfer is not studied explicitly.

## H. Industry and research benchmark

This approaches the empirical style of careful benchmark papers (e.g. "A Closer Look at
Few-Shot Classification", Chen et al. 2019): matched baselines, honest findings. It falls
short of them on split diversity (they use several datasets and splits) and on having a
headline contribution. On the engineering side it exceeds typical research code: typed,
tested, CI and Docker.

## I. Hiring committee view

* **ML Engineer / AI Engineer:** strong. PyTorch depth (functional MAML, custom second-
  order memory fixes), pipelines, experiment management, a service with a worker.
* **Research Engineer:** strong. Algorithm implementation verified by tests, debugging of
  complex ML failures (three experiment-found bugs), reproducible studies.
* **Applied Scientist:** good, not elite. Hypotheses, statistics and communication are
  there; an original contribution is missing.
* **Verdict:** clearly strengthens internship and new-grad applications. It is a strong
  portfolio project, which is different from professional research experience.

## J. Improvement roadmap

**Phase 1: critical (methodology).**

1. **Class-split cross-validation.**
   * *Problem:* one partition. *Why it matters:* the generalisation claim.
   * *Solution:* 5 leave-products-out folds rotating all 15 products through
     base/validation/novel, with at least 3 validation products per fold.
   * *Implementation:* `MVTEC_CLASS_SPLIT` becomes a fold list; `split_id` is already
     content-hashed.
   * *Validation:* report fold-level means and the between-fold spread.
   * *Expected gain:* +2 to +2.5 (methodology +1.5, generalisation +1). It directly
     removes weaknesses 1 and 3.
   * *Priority:* P0. *Dependencies:* none.
   * *Cost:* the cheap methods (prototypes, linear probe, fine-tune, supervised base,
     ProtoNet) only. MAML is too slow to repeat on every fold.
2. **Confirmatory, pre-registered primary family.**
   * Commit 3 primary comparisons (e.g. fine-tune vs prototypes, best meta-learner vs
     prototypes, DINO vs ResNet) and a hierarchical analysis (fold → seed → episode, e.g.
     hierarchical bootstrap) *before* running item 1.
   * *Expected gain:* +1 (removes weakness 4). *Dependencies:* item 1.
3. **MAML adaptation check.**
   * Test-time `inner_steps` ∈ {5, 10, 25}, chosen on validation only.
   * *Expected gain:* +0.5 (weakness 5); it either strengthens H3 or overturns it.

**Phase 2: engineering.**

4. **Fresh-clone reproduction record.** Docker plus one command reproducing one table on
   another machine or in CI on cached features. *+0.3*
5. **Efficiency table.** Peak GPU memory and adaptation time per method, measured.
   *+0.3*
6. **Split `experiments/fewshot.py`** into fit, evaluate and orchestrate modules.
   *+0.2*

**Phase 3: research contribution (one of these, done well).**

7. **Why meta-learning fails here.**
   * *Hypothesis:* the meta-learning gain grows with base-task diversity.
   * *Experiment:* sweep 10 → 46 base classes and measure ProtoNet and MAML gain over
     frozen prototypes. A crossover point, or its absence, is a real finding.
   * *Expected gain:* +2.
8. **Local-feature prototypes for within-product defects.**
   * *Hypothesis:* defects are small and local, so patch-token prototypes (DINO patch
     tokens, top-k patch matching) beat global embeddings within-product.
   * *Validation:* the item 1 folds, paired against global prototypes.
   * *Expected gain:* +2 to +3 (research and performance).

## K. 9.0+ roadmap

* **Current:** 8.0 (8.2–8.3 after DINO). **Target:** 9.0.
* **Path:** items 1, 2, 3, 4, 5 and one of 7/8 total about +6.5 to +7.5 on top of 82.6,
  so **about 89–90**. Reaching 9.0 needs all of them done well, and the contribution must
  produce a clear result (positive or negative). It is realistic, not guaranteed.
* **Acceptance checklist (objectively verifiable):**
  - [ ] ≥ 5 class-split folds; every fold's split id is in the results.
  - [ ] ≥ 3 validation products per fold.
  - [ ] Primary family (≤ 3 comparisons) and analysis committed before the fold runs (git timestamp).
  - [ ] Hierarchical CI and adjusted p reported for each primary comparison.
  - [ ] MAML test-time steps tuned on validation; result reported either way.
  - [ ] One contribution experiment with a stated hypothesis, paired test and folds.
  - [ ] Fresh-clone reproduction of one table recorded (machine, command, diff vs committed CSV).
  - [ ] Measured memory/time table per method.
  - [ ] Stale `EVALUATION.md` replaced; README key results updated.
  - [ ] CI green; every new behaviour has a test that fails before the change.

## L. Final verdict

1. **Impressive?** Yes, as a rigorous empirical study with production-grade engineering.
2. **Enough depth for an MLE role?** Yes.
3. **Research Engineering ability?** Yes, clearly (verified algorithms, debugging, reproducibility).
4. **Original contribution?** No new method; the empirical findings are modest but real.
5. **Methodology reliable?** Within its single split, yes. Across splits, untested.
6. **Competitive for top internships?** Yes, competitive. It would not stand out on originality alone.
7. **Biggest weakness:** one class split with a 6-class validation set.
8. **What blocks 9:** split diversity, a confirmatory design, and an original contribution.
9. **Work for 9+:** section K, roughly 2–4 weeks part-time plus GPU time (an estimate).
10. **Shortlist for a technical interview?** Yes.

**On 5 vs 10 DINO seeds:** the difference is about 0.1 point (8.2 vs 8.3). The time
would buy more score on fold cross-validation (item 1) than on the second half of the
DINO seeds.
