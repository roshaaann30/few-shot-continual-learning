# Normal-centred prototypes (NCP)

Registered in [PREREGISTRATION.md](PREREGISTRATION.md) §3 before any result; code in
[`src/fscl/fewshot/ncp.py`](../src/fscl/fewshot/ncp.py); results in EXPERIMENTS.md §7.

## Problem

Few-shot **defect-type** recognition: given K labelled images of each of N defect types of
an industrial product, classify new defective images of that product. The hard case is the
within-product benchmark (all N types belong to one product): the images share almost
everything (the object, background, lighting) and differ only in a small defect region, so a
generic embedding φ(x) is dominated by product appearance that carries no class information.

What industrial inspection has, and generic few-shot learning lacks, is a cheap supply of
**defect-free images of the same product** (MVTec AD's premise: anomaly detection is trained
on them). NCP uses them, without labels and without any training.

## Formulation

Frozen embedding φ: images → ℝ^d (ResNet-18 pooled layer4, d = 512; DINO ViT-S/16 class
token, d = 384). Products p = 1..P (P = 15), each with a reference set R_p of defect-free
images (|R_p| = 50, MVTec *training* images, disjoint from all defect images).

**Reference statistics** (computed once per backbone):

  μ_p = (1/|R_p|) Σ_{r∈R_p} φ(r),  σ²_{p,j} = unbiased variance of φ_j over R_p.

**Product assignment** (no labels, no metadata):

  p̂(x) = argmax_p cos(φ(x), μ_p).

**Transform** with shrinkage λ ∈ [0, 1] and v_{p,j} = (1−λ) σ²_{p,j} + λ s̄²_p + ε,
s̄²_p = (1/d) Σ_j σ²_{p,j}, ε = 10⁻⁶:

  z(x) = (φ(x) − μ_{p̂(x)}) ⊘ sqrt(v_{p̂(x)}),  ẑ = z / ‖z‖.

**Classifier:** cosine prototypes, c_k = mean of ẑ over the support images of class k,
ŷ(x) = argmax_k ⟨ẑ(x), c_k / ‖c_k‖⟩ (implemented as squared distance between unit vectors,
which ranks identically).

**Selection:** λ from {0, 0.25, 0.5, 0.75, 1} by mean accuracy on within-product 4-way 1- and
5-shot episodes of the fold's *validation* products; ties go to the larger λ.

**Calibration (secondary):** probabilities softmax(logits / τ), τ fitted by NLL on base-class
episodes only; τ does not change predictions.

### Why it should help, and when it should not

Subtracting μ_p removes the component shared by every image of the product, so the
remaining vector is closer to "what this image has that a normal part does not", which is
what distinguishes defect types. Dividing by the normal spread down-weights dimensions that
vary even between normal parts (texture, pose) and so are unreliable evidence of a defect.
Within one product both operations act identically on support and query, so they reshape
the space without leaking information.

In **mixed-product** episodes the product itself is the easiest cue; centring each image on
its own product's mean removes exactly that cue, so NCP is expected to *hurt* there. This is
why the primary endpoint is within-product, and the mixed settings are reported as
secondary, not hidden.

## Complexity

Reference: one forward pass over P·|R_p| = 750 images per backbone (cached), O(P|R_p|d) for
the statistics. Per image: O(Pd) for the assignment and O(d) for the transform. Per episode:
the same as frozen prototypes, O(NKd + NQ·Nd). No gradient step anywhere. Extra memory:
2Pd floats (≈ 60 KB for ResNet-18).

## Relation to existing methods

| method | uses | difference from NCP |
|---|---|---|
| ProtoNet (Snell et al. 2017), frozen prototypes | support set | no reference, no reshaping |
| SimpleShot CL2N (Wang et al. 2019) | base-class mean of *labelled* features | one global centre, from defect classes; arm `simpleshot` |
| Prototype rectification / BD-CSPN (Liu et al. 2020) | unlabelled *queries* (transductive) | NCP is inductive: it uses no query batch statistics |
| TADAM, task-conditioned scaling (Oreshkin et al. 2018) | learned task embedding | NCP has no learned parameters |
| PatchProto (Wang & Zhuo 2023) | normal images, to extract defective regions as prototypes | **same task**; region-level features, where NCP is image-level and only re-centres and re-weights a frozen embedding |
| Liu et al. 2024 (arXiv 2406.05645) | PatchCore (built on normal images) + a trained RelationNet | **same task**; trained, where NCP is training-free |
| InCTRL (Zhu & Pang, CVPR 2024) | normal images as prompts | normal vs abnormal **detection**, not defect-type classification |
| MVREC (AAAI 2025) | normal images for background suppression, CLIP adapters | trained adapters, region crops; NCP is training-free on a generic backbone |
| MAML / FOMAML / ANIL | episodic gradient adaptation | NCP has no inner or outer loop |

The arms isolate each ingredient: `ncp_global` (centre on the mean of *all* products'
normal images) tests whether any normal centring helps; `ncp_center` vs `ncp_global` tests
the product-specific reference (primary comparison P3); `ncp_weight` tests the variance
weighting alone.

**Claim** (narrowed after the runs, PREREGISTRATION.md Amendment A2: using normal images for
this task is not new)**:** a training-free, tested combination for defect-type classification,
evaluated on five product-disjoint folds and two backbones. Not a new learning paradigm, and
no state-of-the-art claim: MVREC's MVTec-FS benchmark uses a different class set and
protocol, so numbers are not comparable without re-running it.
