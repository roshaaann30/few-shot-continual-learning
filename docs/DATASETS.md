# Datasets

Raw data lives in `FSCL_DATA_DIR` (default `~/fscl-data`), never in Git.

| name | content | source (pinned) | licence | size |
|---|---|---|---|---|
| `mvtec_ad` | MVTec AD **anomalous test images only**: 73 classes = (category, defect type), 15 categories, 1,258 images, 8–30 per class (median 17) | Hugging Face mirror `foersben/mvtec-ad`, revision `c75b39616f84db43677bcc8228caaafaf5096d7f`; downloader fetches `*/test/<defect>/*.png` except `good` | CC BY-NC-SA 4.0 (non-commercial, share-alike, attribution to MVTec Software GmbH; Bergmann et al., CVPR 2019) | 1.19 GB |
| `neu_cls` | NEU-CLS hot-rolled steel strip surface defects: crazing, inclusion, patches, pitted_surface, rolled-in_scale, scratches; 300 grayscale 200×200 images each | figshare article 28903550, file `NEU-CLS.zip`, SHA-256 `df3f85c2…1e94` (checked) | not stated by the distributor; originally released by Northeastern University (Song & Yan, 2013) for research — treat as research-only | 27 MB |

```bash
uv run fscl data download mvtec_ad
uv run fscl data download neu_cls
uv run fscl data stats mvtec_ad      # counts + content fingerprint (dataset version id)
```

Each download writes `SOURCE.json` (source, revision/hash, file count, bytes). The **content
fingerprint** (`Dataset.fingerprint()`: SHA-256 over path, size and label of every record) is
stored in every run record, so results are tied to an exact dataset version. Current
fingerprints: `mvtec_ad` = `98dc36e7c900abc3`.

Official MVTec AD: <https://www.mvtec.com/company/research/datasets/mvtec-ad> (requires
accepting the licence on that site). If you download it yourself, copy
`<category>/test/<defect>/*.png` (excluding `good`) into `raw/mvtec_ad/<category>/<defect>/`;
the fingerprint will match if the files are identical.

## Splits
* Few-shot class split (by category, `fscl.data.splits.MVTEC_CLASS_SPLIT`):
  base = bottle, cable, capsule, carpet, grid, hazelnut, pill, tile, transistor (46 classes);
  val = toothbrush, wood (6); novel = leather, metal_nut, screw, zipper (21).
* Continual sample split: per class, K images (seeded) form the train pool, the rest the test
  set (`sample_split`, asserted disjoint).
* NEU-CLS: the archive's own train/valid folders target detection and are ignored; the
  per-class seeded split above is used.

## Known data limitations
* MVTec classes are tiny; `combined` defect types mix several defects.
* `toothbrush` has a single defect class (`defective`).
* Images are resized to 224×224 (whole image, no crop).
