# Models

## Backbones (pre-trained weights, downloaded, not trained here)

| name | architecture | weights | source | features |
|---|---|---|---|---|
| `resnet18_random` | ResNet-18 | random, `torch.manual_seed(0)` | — | 512-d |
| `resnet18_imagenet` | ResNet-18 | ImageNet-1k supervised | torchvision `IMAGENET1K_V1` | 512-d |
| `resnet18_simclr` | ResNet-18 | ImageNet + SimCLR on MVTec base categories | trained here (below) | 512-d |
| `vits16_deit` | ViT-S/16 | ImageNet-1k supervised (DeiT) | timm `deit_small_patch16_224.fb_in1k` | 384-d |
| `vits16_dino` | ViT-S/16 | ImageNet-1k self-supervised (DINO) | `dl.fbaipublicfiles.com/dino/dino_deitsmall16_pretrain` | 384-d |

ResNets are split into a frozen trunk (stem to `layer3`, features cached as fp16) and a
tunable `layer4`; batch-norm statistics stay frozen during adaptation. ViTs are split
the same way: the last block, final norm and pooling are tunable, everything before is frozen and
cached (4 GB GPU). Inputs are resized to 224 px and ImageNet-normalised.

## Artefacts trained here

All are written to `artifacts/` (git-ignored) by the experiment runners. Meta-learned
checkpoints are dicts `{format, fscl_version, meta, state_dict}`, saved atomically;
`load_checkpoint` rejects an unknown format version or a state dict that does not match the
model. The SimCLR checkpoint is a plain dict `{backbone, config, losses}`; `build_backbone`
checks that every non-`fc` key loads.

| file | what | trained on | selected by |
|---|---|---|---|
| `ssl/resnet18_simclr.pt` | ResNet-18 after 100 SimCLR epochs (160 px crops, AMP) | 745 images of the 46 base-category defect types | fixed schedule (final epoch) |
| `fewshot/protonet_meta_resnet18_imagenet_s{seed}.pt` | `layer4` after ProtoNet meta-training (5-way 5-shot episodes) | base categories | best validation-episode accuracy |

Selection includes the untrained starting point: for seeds 1 and 2 meta-training never beat it
on validation, so those two ProtoNet checkpoints are identical to the ImageNet `layer4`
(ENGINEERING_DECISIONS D19). None of the meta-learned models beats frozen ImageNet
prototypes on the test categories (EXPERIMENTS.md §2).

MAML/FOMAML/ANIL and fine-tuned models are not saved: they are re-created per run and per
episode. Models can be registered and versioned through the API (`POST /models`).

## Intended use and limitations

* **Research artefacts**, produced to compare learning methods. They are not validated for
  production inspection: no open-set rejection, no robustness testing. `/predict` probabilities use
  a temperature fitted on validation categories (`results/calibration/`, ResNet-18 only), and
  calibration on new products is poor (expected error 14–17 %, EXPERIMENTS.md §7.3).
* Trained and evaluated on defect images only. They classify *which* defect a defective image
  shows; they do not detect whether an image is defective.
* Images are downscaled to 224 px; very small defects in 700–1024 px MVTec images lose detail.
* Accuracy on new defect types is modest (see EXPERIMENTS.md): 52–69 % on 4-way
  within-product tasks with 5 labelled images per type for the pre-trained backbones
  (chance: 25 %).
* Licensing: anything derived from MVTec AD inherits CC BY-NC-SA 4.0 (non-commercial).
