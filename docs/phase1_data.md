# Phase 1: data, cleaning and checks

## What we did
We downloaded NYUv2 from Hugging Face (`tanganke/nyuv2`, 14 parquet files, about 3 GB), looked at
every image of both splits (`scripts/inspect_data.py`, raw numbers in `docs/phase1_data_stats.json`),
wrote down the cleaning rules, converted the data once into compact arrays (`src/data.py`,
`scripts/prepare_data.py`), fixed a train/val split, and checked the horizontal-flip rule for normals
on synthetic and real data (`tests/test_data.py`, `scripts/check_flip.py`).

## Verified facts (all 795 train and 654 test images inspected)

| Field | What we found |
|---|---|
| Splits | HF `train` = 795 images, HF `val` = 654 images (the official NYUv2 test set). All 288x384. Both splits have the same format. |
| image | float32, (3, 288, 384), RGB in [0, 1]; every value is a multiple of 1/255, so we store it losslessly as uint8. |
| segmentation | int64, (288, 384); values -1 and 0..12. 13 classes; **-1 = unlabelled** (12.7% of train pixels, 12.0% of test pixels). |
| depth | float32, (1, 288, 384), metres, max about 10 m, no negative or NaN values. **Exactly 0 = missing depth: 14.1% of train pixels, 12.4% of test pixels.** Every image has some (2% to 20%). |
| normals | float32, (3, 288, 384), components in [-1, 1]; valid vectors have unit norm (error below 1e-7). **Zero vectors on exactly the same pixels as missing depth.** |
| noise | float32, (1, 288, 384), uniform random numbers in [0, 1) on every pixel. Not a label; it comes from benchmark code that adds a "noise prediction" task. We ignore it. |

Class frequencies (train, share of labelled pixels):

| id | class | % | id | class | % |
|---|---|---|---|---|---|
| 0 | bed | 4.8 | 7 | picture | 2.2 |
| 1 | books | 0.7 | 8 | sofa | 3.2 |
| 2 | ceiling | 0.8 | 9 | table | 4.2 |
| 3 | chair | 4.7 | 10 | tv | 0.7 |
| 4 | floor | 12.8 | 11 | wall | 25.7 |
| 5 | furniture | 18.6 | 12 | window | 5.2 |
| 6 | objects | 16.5 | | | |

The class names follow the standard NYUv2 13-class order; the frequencies (wall largest, then
furniture, objects, floor) and the example figure agree with that order.

Figure: `docs/figures/phase1_examples.png` (photo, segmentation, depth, normals for 6 train images).
Black areas in depth and normals are the missing pixels: windows, shiny and dark surfaces, object edges.

## Cleaning rules (implemented in `src/data.py`)
1. One boolean **valid mask per task**; every loss and metric uses it.
   - segmentation: valid if the label is in 0..12 (so -1, or anything unexpected, is ignored);
   - depth: valid if finite and > 0;
   - normals: valid if finite and not a zero vector.
2. NaN or inf values become 0 and are marked invalid (none were found, but the rule protects us).
3. Images: kept in [0, 1], then normalised with ImageNet mean and std.
4. Depth stays in metres, not normalised.
5. Normals are re-normalised to unit length where valid.
6. Stored format (`data/nyuv2/`): image uint8, segmentation uint8 with 255 = ignore,
   depth float32, normals float16 (unit vectors lose < 0.001 in precision).

## Splits
- Test: the 654 official test images, used only for final numbers (the training script builds the
  test loader only after training has finished).
- Train/val: the 795 training images split at random with seed 0 into **715 train and 80 val**
  (10%). Saved in `data/splits.json` and committed, so every experiment uses the same split.

## Augmentation and the flip rule
Only a random horizontal flip (probability 0.5). Colour jitter is implemented but off by default.

Flipping an image left-right mirrors the scene, so a surface that faced left now faces right:
the horizontal component of the normal must change sign. We checked which channel is horizontal
and the rule itself in two ways:

1. **Synthetic plane** (unit test): render the depth of a tilted 3D plane with a pinhole camera,
   recompute normals from the flipped depth geometrically, and compare. Mirror + negate x matches
   exactly; mirror only does not.
2. **Real data** (`scripts/check_flip.py`, 100 train images): normals recomputed from the raw depth
   map correlate with the dataset normals; channel 0 correlates only with the horizontal axis
   (r = 0.52, the others about 0), pointing right. After flipping, the dataset normals transformed
   with our rule agree with the geometry exactly as well as unflipped data does
   (mean angle 35.7 degrees in both cases, the noise level of normals from raw depth),
   while the naive rule (mirror only) gives 58.7 degrees.
   Figure: `docs/figures/phase1_flip_check.png`.

**Rule: mirror all maps and multiply normal channel 0 by -1.** Channels 1 and 2 are unchanged.

## Trivial references (for the phase 3 sanity checks)
`scripts/trivial_baselines.py` predicts one constant estimated on our train split and scores it
with the real metric code (`results/trivial_baselines.json`). Test set:
majority class "wall" gives mIoU 2.0% and pixel accuracy 25.6%; the mean depth (2.76 m) gives
abs rel 0.44 and RMSE 1.24 m; the mean normal gives a mean angle error of 49.7 degrees.

## Surprises and open points
- The build plan guessed "probably 0" invalid depth pixels; in fact 14.1% are missing. Masks
  matter for depth and normals, not only for segmentation.
- Normal channels 1 and 2 do not line up cleanly with the camera's vertical and depth axes
  (correlations around 0.6 and 0.35 with both). The normals seem to be in a slightly rotated frame
  (probably aligned with gravity rather than the camera). This does not affect the flip rule,
  which only touches channel 0, but we should not claim channel 1 is exactly "up".
- 80 validation images is small; validation numbers will be noisy, which is why every final
  comparison uses 3 seeds and the test set.
