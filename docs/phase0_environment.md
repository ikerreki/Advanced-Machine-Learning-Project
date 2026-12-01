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
| Partner's GPU machine | phase 3 baselines (`RUN_BASELINES.md`) | _fill in from `scripts/smoke_test.py`_ |
| UAB GPU VM `VM_IA_14` (via jump host `bgjmpvgpu.uab.cat`) | later phases | needs UAB VPN and SSH keys; `scripts/setup_vm.sh`, `scripts/queue.sh` ready |

The course VMs have no Slurm, so instead of Slurm job arrays we use `scripts/queue.sh`, which runs
a list of jobs in the background (several at once on one GPU) and survives SSH disconnects.

## GPU smoke test (paste the output of `python scripts/smoke_test.py` here)
```
(pending)
```

## Unsure about
- Whether compute on the VM has internet access; `scripts/queue.sh` sets `HF_HUB_OFFLINE=1`
  and `scripts/setup_vm.sh` pre-downloads all weights, so it works either way.
