"""Phase 0 smoke test: GPU model, memory, versions, and a tiny forward/backward pass.
Prints a JSON summary that goes into docs/phase0_environment.md.
Usage: python scripts/smoke_test.py
"""
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.models import MultiTaskNet  # noqa: E402

info = {"python": platform.python_version(), "torch": torch.__version__, "cuda_available": torch.cuda.is_available()}
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    info.update(gpu=p.name, gpu_memory_gb=round(p.total_memory / 2**30, 1), cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(), bf16=torch.cuda.is_bf16_supported(),
                n_gpus=torch.cuda.device_count())
    info["nvidia_smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                         "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
device = "cuda" if torch.cuda.is_available() else "cpu"
model = MultiTaskNet(("seg", "depth", "normal")).to(device)
x = torch.randn(16, 3, 288, 384, device=device)
t0 = time.time()
out = model(x)
sum(v.float().mean() for v in out.values()).backward()
if device == "cuda":
    torch.cuda.synchronize()
    info["peak_mem_gb_bs16_fwd_bwd"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
info["fwd_bwd_seconds_bs16"] = round(time.time() - t0, 3)
info["output_shapes"] = {k: list(v.shape) for k, v in out.items()}
print(json.dumps(info, indent=2))
