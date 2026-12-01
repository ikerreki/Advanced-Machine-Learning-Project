# Phase 2: metrics and losses

## What we did
Implemented the evaluation metrics (`src/metrics.py`) and the training losses (`src/losses.py`)
before training anything, and tested them on hand-made tensors where the answer is known
(`tests/test_metrics.py`, `tests/test_losses.py`, 18 tests, all passing).

## Metrics (only valid pixels count)
All metrics are accumulated over the whole split and computed once at the end.

- **mIoU (segmentation).** One 13x13 confusion matrix over the whole split; IoU per class = TP / (TP + FP + FN), averaged over classes that appear. Not an average of per-image mIoUs, which would over-weight small images and rare classes.
- **Pixel accuracy.** Share of valid pixels with the right class.
- **Abs err (depth).** Mean |pred - gt| in metres.
- **Abs rel.** Mean |pred - gt| / gt, so an error of 10 cm counts more on a near object than on a far wall.
- **RMSE.** Square root of the mean squared error in metres; punishes large mistakes.
- **delta < 1.25.** Share of pixels where max(pred/gt, gt/pred) < 1.25 (higher is better).
- **Mean and median angle (normals).** Angle in degrees between predicted and true normal. The median uses a 0.01 degree histogram, so it does not need to store every pixel's error.
- **Within 11.25 / 22.5 / 30 degrees.** Share of pixels with angle error below each threshold.
- **delta_m.** For each task, the relative change of its metric against the single-task baseline, in %, with the sign flipped for lower-is-better metrics so that positive always means better; then averaged over tasks. By default one headline metric per task (mIoU, abs rel, mean angle); the function also accepts a full list of metrics per task.

Depth and normal metrics are pixel-pooled over the split (each valid pixel weighs the same).

## Losses (averaged over valid pixels)
- Segmentation: cross-entropy, invalid pixels set to the ignore index.
- Depth: L1 in metres.
- Normals: 1 - cosine similarity.
- Distillation (for phase 7): KL(teacher || student) on temperature-softened class distributions times T^2; L1 to teacher depth; cosine loss to teacher normals.

If a batch has no valid pixel for a task, the loss is exactly 0 instead of NaN.

## What the tests check
Perfect predictions give mIoU 1, abs rel 0 and angle 0; a known 2-class confusion gives the hand-computed mIoU; random labels give pixel accuracy about 1/13; orthogonal normals give 90 degrees; the histogram median matches `torch.median`; masked-out wrong pixels change nothing; KD loss equals `F.kl_div` and is 0 when student and teacher agree; delta_m has the right sign for both metric directions.

## Unsure about
- Some papers average depth errors per image and then over images; we pool pixels. The difference is usually small, but numbers are not directly comparable to every paper.
