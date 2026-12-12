# Phase 0: environment

## What we did
- Plain PyTorch, `argparse` + a small YAML protocol file, no frameworks.
- Pinned package versions in `requirements.txt`; torch is installed from the CUDA build that
  matches each machine's driver, and every result file records the torch version and GPU used.
- Training is resumable (checkpoint every 5 epochs, `checkpoints/<run>/last.pt`) and logs to
  `logs/<run>_<id>.log`, because runs can be interrupted (VM disconnects, laptops sleeping).

## Machines
| Machine | Use | Status |
|---|---|---|
| Development laptop (Windows 11, Python 3.12, no NVIDIA GPU) | code, tests, data checks, CPU dry runs | torch 2.15.0+cpu, all tests pass |
| Google Colab (Tesla T4, 15 GB) | phase 3 baselines (`notebooks/phase3_colab.ipynb`) | smoke test below. The T4 trains in fp32 (`train.py` only uses bf16 on Ampere or newer), so `amp_dtype` is None in the result files even though the smoke test says `bf16: true` |
| UAB GPU VM `VM_IA_14` (via jump host `bgjmpvgpu.uab.cat`) | later phases | needs UAB VPN and SSH keys; `scripts/setup_vm.sh`, `scripts/queue.sh` ready. Not reachable so far (the jump host times out), which is why phase 3 ran on Colab; we will try it here once it works |

The course VMs have no Slurm, so instead of Slurm job arrays we use `scripts/queue.sh`, which runs
a list of jobs in the background (several at once on one GPU) and survives SSH disconnects.

## GPU smoke test (paste the output of `python scripts/smoke_test.py` here)
```
Google Colab
{
  "python": "3.13.16",
  "torch": "2.14.1+cu130",
  "cuda_available": true,
  "gpu": "Tesla T4",
  "gpu_memory_gb": 14.6,
  "cuda": "13.0",
  "cudnn": 92801,
  "bf16": true,
  "n_gpus": 1,
  "nvidia_smi": "Tesla T4, 580.82.07, 15360 MiB",
  "peak_mem_gb_bs16_fwd_bwd": 1.71,
  "fwd_bwd_seconds_bs16": 1.887,
  "output_shapes": {
    "seg": [
      16,
      13,
      288,
      384
    ],
    "depth": [
      16,
      1,
      288,
      384
    ],
    "normal": [
      16,
      3,
      288,
      384
    ]
  }
}
```

## Unsure about
- Whether compute on the VM has internet access; `scripts/queue.sh` sets `HF_HUB_OFFLINE=1`
  and `scripts/setup_vm.sh` pre-downloads all weights, so it works either way.
