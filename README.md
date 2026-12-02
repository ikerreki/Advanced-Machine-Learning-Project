# Multi-task knowledge distillation on NYUv2

Group project for Advanced Machine Learning (UAB, autumn 2026).

**Authors:** Miquel Mariquena, Jewker Rodriguez, Joanigga Gimbert

## Research question

Can a small multi-task student, distilled from a large pretrained teacher, match
the teacher on indoor scene understanding (semantic segmentation, depth and
surface normals) while being much cheaper to run? How does distillation compare
with loss balancing methods (uncertainty weighting, GradNorm) when tasks
interfere with each other (negative transfer)? And what does the student inherit
from the teacher?

## Plan

| Phase | Dates | Goal |
|---|---|---|
| 1. Setup and baselines | until 19 Nov | Data, metrics, single-task and naive multi-task students |
| 2. Teacher | 20 to 26 Nov | Pretrained backbone with three task heads trained on NYUv2 |
| 3. Distillation | 27 Nov to 3 Dec | Logit and feature distillation into the student |
| 4. Compression and analysis | 4 to 8 Dec | Quantisation or pruning, what the student inherits |
| 5. Report and talk | report 12 Dec, talks 17 and 19 Dec | 10 page report and oral presentation |

## Data

NYUv2 from Hugging Face (`tanganke/nyuv2`): 795 training images and 654
validation images (used as the test set), each 288x384 with segmentation, depth
and surface normals. The first notebook prints the real value ranges. Check them
before trusting the assumptions in `src/data.py`.

## Setup

```bash
pip install -r requirements.txt
python -m pytest tests -q          # quick sanity check, no dataset needed
```

Open `notebooks/01_explore_nyuv2.ipynb` first to look at the data.

## Baselines (phase 1)

```bash
# one model per task
python -m src.train_baseline --tasks seg --name stl_seg
python -m src.train_baseline --tasks depth --name stl_depth
python -m src.train_baseline --tasks normal --name stl_normal

# naive multi-task: shared encoder, summed losses
python -m src.train_baseline --tasks seg depth normal --name mtl_naive
```

Results are written to `results/<name>.json`. Compare them with
`delta_m` in `src/metrics.py` to see whether tasks help or hurt each other.

## Notes on evaluation

The `val` split is the test set, so do not pick epochs or hyperparameters by
looking at it. The baseline script reports only the final epoch. If you need
model selection, hold out part of the training set.

## Repo layout

```
src/data.py            dataset loading, resizing, normalisation, masks
src/metrics.py         mIoU, depth errors, normal angle error, delta_m
src/models.py          ResNet encoder with one light decoder per task, losses
src/train_baseline.py  training and evaluation entry point
notebooks/             exploration
tests/                 synthetic data checks
AI_USAGE_LOG.md        required AI usage disclosure, keep it updated
```

## AI usage

The course requires an AI usage section in the report. Keep `AI_USAGE_LOG.md`
up to date as you go, so writing that section at the end takes five minutes.
