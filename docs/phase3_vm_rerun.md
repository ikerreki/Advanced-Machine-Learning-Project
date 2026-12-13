# Phase 3: from Colab to the course VM

When we ran phase 3 the VM wasn't reachable, so the official numbers came from Colab (T4).
On 12 Dec we finally got in (VM_IA_03, NVIDIA L40S 48 GB) and the first thing we did was
re-run the same 9 baselines to check that nothing changes when we move machines.

Same code (commit 9062c42), same `jobs/phase3_single_task.txt`, same protocol (100 epochs,
batch 16, seeds 0-2). Only differences: the GPU, and that on the L40S `train.py` uses bf16
autocast by itself (the T4 has no bf16, so Colab trained in fp32). We left it like that on
purpose, it's what the protocol does on any modern GPU.

Since the results match, we switched to the VM for good: the VM files are now `results/single_*.json`
(the reference for every later phase) and the Colab ones moved to `results/colab_t4/`.

## Test set, mean ± std over 3 seeds

| Task | Metric | Colab T4 (fp32) | VM L40S (bf16) |
|---|---|---|---|
| seg | mIoU (%) ↑ | 46.72 ± 0.52 | 46.72 ± 0.30 |
| depth | abs_rel ↓ | 0.200 ± 0.001 | 0.199 ± 0.001 |
| normal | mean angle (°) ↓ | 26.35 ± 0.05 | 26.36 ± 0.06 |

Per seed (seg mIoU / depth abs_rel / normal mean angle):
- seed 0: 47.03 / 0.200 / 26.41
- seed 1: 46.70 / 0.198 / 26.38
- seed 2: 46.42 / 0.199 / 26.30

## What we take from it
- The differences are inside one std for every task, so the baselines are reproducible and
  bf16 doesn't hurt. We can mix VM and Colab runs later without worrying, as long as we say which is which.
- Best epochs on val were 45-62, same range as on Colab, so 100 epochs is still fine.
- A run takes ~3 min on the L40S vs ~12 min on the T4 (3 runs in parallel on the VM). This is
  what makes phases 4-7 doable before the deadline.
- Latency numbers in these files are from the L40S, so don't compare them with the Colab ones.

## How we ran it
```bash
bash scripts/setup_vm.sh            # we used uv + Python 3.12 + torch 2.6 cu124 (the VM driver is CUDA 12.4)
python scripts/prepare_data.py
bash scripts/queue.sh jobs/phase3_single_task.txt 3
```
The VM only has Python 3.6, so we installed a newer Python with `uv` in our home folder
(no root needed). Phases 4-7 were then run on the VM too (code and results in the `multitask-review` branch for now).
