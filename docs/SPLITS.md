# Class splits

All few-shot runs partition MVTec AD's 73 defect classes **by product**, so no novel defect
type comes from a product seen in base training or validation. Every split's content hash
(`split_id`, e.g. `cls-ad20f251b0`) is stored in each run record.

## `default` — the original fixed split (EXPERIMENTS.md §1–§6)

| partition | products | classes |
|---|---|---|
| base | bottle, cable, capsule, carpet, grid, hazelnut, pill, tile, transistor | 46 |
| val | toothbrush, wood | 6 |
| novel | leather, metal_nut, screw, zipper | 21 |

Weakness, found in §2: 6 validation classes from (effectively) one product make
checkpoint selection noisy; 5-way validation episodes nearly always use the same classes.

## `fold0` … `fold4` — product-disjoint folds (docs/PREREGISTRATION.md)

`fscl.data.splits.generate_product_groups` draws 20,000 seeded (seed 2026) partitions of
the 15 products into 5 groups of 3 and keeps the first with the smallest variance of
defect-class counts, subject to: every group has ≥ 10 classes (10-way episodes), ≥ 2
products with ≥ 4 classes (within-product 4-way episodes), and exactly one of the 5 texture
products (carpet, grid, leather, tile, wood). It uses class counts only, no results.
`tests/test_folds.py` checks that it still reproduces the committed table.

| group | products | classes |
|---|---|---|
| G0 | capsule, tile, transistor | 14 |
| G1 | cable, grid, toothbrush | 14 |
| G2 | metal_nut, pill, wood | 16 |
| G3 | carpet, hazelnut, screw | 14 |
| G4 | bottle, leather, zipper | 15 |

Fold k: **novel = G_k, validation = G_(k+1 mod 5), base = the other nine products**.
Every product is novel exactly once and validation exactly once.

| fold | split_id | base | val | novel |
|---|---|---|---|---|
| fold0 | cls-97e1480ec9 | 45 | 14 (G1) | 14 (G0) |
| fold1 | cls-3b3ade32ff | 43 | 16 (G2) | 14 (G1) |
| fold2 | cls-3a8b7efffa | 43 | 14 (G3) | 16 (G2) |
| fold3 | cls-005acae022 | 44 | 15 (G4) | 14 (G3) |
| fold4 | cls-8bd42972e9 | 44 | 14 (G0) | 15 (G4) |

Leakage rules, enforced in code: partitions are checked disjoint (`ClassSplit.assert_disjoint`);
hyper-parameters are re-tuned per fold on that fold's validation products only
(`tune_fold_*`), because the original tuning used toothbrush and wood, which are novel in
folds 1 and 2; checkpoint selection uses validation episodes only; the defect-free
reference images (NCP) are MVTec *training* images, disjoint from all defect images.

Eligibility: a class enters a K-shot setting only if it has ≥ K + n_query images (5 queries
here). Small classes (e.g. `wood/color`, 8 images; `transistor/*`, 10) therefore drop out
of 10-shot settings; `toothbrush` and `bottle` (1 and 3 classes) never form within-product
4-way episodes.
