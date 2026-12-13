# Phase 3: single-task baselines

## What we did
Trained one network per task (segmentation, depth, normals), each with seeds 0, 1 and 2: ResNet18
(ImageNet weights, all layers trainable) + the shared FPN head, 11.45M parameters each (34.3M for the
three). Protocol `configs/protocol.yaml`: AdamW (lr 1e-4 encoder, 1e-3 head, weight decay 1e-4),
3 warmup epochs then cosine decay, batch 16, 100 epochs, random horizontal flip. The epoch with the
best val main metric is kept; numbers below are on the 654 test images.
We first ran it on Google Colab (Tesla T4, fp32, torch 2.14.1) from commit `f396168`, with
`notebooks/phase3_colab.ipynb`, because the course VM wasn't reachable. Once we got into the VM
(VM_IA_03, L40S) we ran the same 9 jobs again and got the same numbers, so from then on everything
runs on the VM and **the VM runs are the reference** (`results/single_*.json`, also what phases 4-7
compare against). The Colab files are kept in `results/colab_t4/`; the comparison is in
`docs/phase3_vm_rerun.md`. The analysis below was written with the Colab numbers; they differ from the
VM ones by less than one std.

## Why this way
These models are the reference for everything else (Δ of multi-task models, V1 of distillation), so they
use exactly the protocol every later model uses. The plan allowed one round of light tuning; we did not use
it: the baselines are healthy, the three seeds agree closely, and changing the protocol now would cost a
day of reruns. The protocol is now frozen.

## Results (test, mean ± std over 3 seeds)

| task | metric | single-task ResNet18 | trivial (constant) |
|---|---|---|---|
| segmentation | mIoU (%) | 46.72 ± 0.52 | 1.97 |
| | pixel accuracy (%) | 70.19 ± 0.25 | 25.64 |
| depth | abs rel | 0.20 ± 0.00 | 0.44 |
| | abs err (m) | 0.48 ± 0.00 | 0.94 |
| | RMSE (m) | 0.69 ± 0.00 | 1.24 |
| | δ < 1.25 (%) | 69.14 ± 0.19 | 38.56 |
| normals | mean angle (°) | 26.35 ± 0.05 | 49.66 |
| | median angle (°) | 20.80 ± 0.18 | 50.37 |
| | within 11.25° / 22.5° / 30° (%) | 26.8 / 53.4 / 66.4 | 1.4 / 8.3 / 17.0 |

Cost: 11.45M parameters per model; latency at batch 1 on the T4 4.1 to 5.0 ms; about 12 to 13 minutes of
training per run.

Sanity checks (plan section 6): all three are far from their trivial predictor (mIoU 24x higher,
abs rel and mean angle roughly halved). Full tables: `docs/results_phase3.md`, LaTeX in
`docs/tables/phase3_single.tex`; curves in `docs/figures/phase3_curves_<task>.png`.

## What we noticed
- Validation scores plateau after about 30 to 40 epochs while the training loss keeps falling;
  segmentation val mIoU drops slightly after epoch 60 (mild overfitting on 715 images). The chosen
  epochs were 33 to 69. Selecting the epoch on val handles this, so we keep 100 epochs for all models.
- Seed variation is small (std 0.5 mIoU points, under 0.01 abs rel, 0.05° mean angle). Differences
  between methods smaller than about twice these values should not be read as real.
- The numbers are in the range reported for similar ResNet-based models on this NYUv2 version
  (this is a rough plausibility check, not a comparison with a specific paper).

## Unsure about
- 80 val images is a small selection set; the chosen epoch is somewhat noisy, but the test numbers of the
  three seeds agree, so the effect looks small.
