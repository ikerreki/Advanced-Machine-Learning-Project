# Cross-task knowledge distillation and multi-task learning on NYUv2

Group project for Advanced Machine Learning (UAB, autumn 2026). Report due 12 Dec, talks 17 and 19 Dec.

**Authors:** (fill in)

## Research question
How much does knowing one task help another? On NYUv2 (semantic segmentation, depth, surface
normals) we compare single-task models, multi-task models with hard and soft (cross-stitch)
sharing, and **cross-task distillation**: a small student learns task A while a frozen-DINOv2
teacher of a different task B guides it, without ever seeing B's labels.
The full plan is in `PROJECT_BUILD_INSTRUCTIONS.md`.

## Status
| Phase | State |
|---|---|
| 0 Environment | local CPU env done; GPU smoke test pending (`scripts/smoke_test.py`) |
| 1 Data | done, see `docs/phase1_data.md` |
| 2 Metrics and losses | done, see `docs/phase2_metrics.md` |
| 3 Single-task baselines | code ready and tested on CPU; **run with `RUN_BASELINES.md`** |
| 4-8 | code partly written (models, training loop); not run |

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126   # match your driver
pip install -r requirements.txt
python scripts/prepare_data.py      # download + clean + convert NYUv2 (about 3 GB)
python -m pytest -q                 # all tests must pass
```
Then follow `RUN_BASELINES.md` to train the phase 3 baselines.

## Repo layout
```
src/data.py            cleaning, valid masks, splits, flip rule, dataset
src/metrics.py         mIoU, depth errors, normal angle errors, delta_m
src/losses.py          masked task losses and distillation losses
src/models/            ResNet18 encoder, FPN head, single-task, hard MTL, cross-stitch, student
src/train.py           one resumable training loop for every ResNet experiment
src/analysis/          result tables and plots
scripts/               data preparation and checks, run scripts, VM helpers
configs/protocol.yaml  the shared training protocol
jobs/                  job lists for scripts/queue.sh on the GPU VM
docs/                  one write-up per phase, figures, tables
results/               one JSON per run (committed)
```

## AI usage
The course requires an AI usage section in the report; see `AI_USAGE_LOG.md`.
