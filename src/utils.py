"""Small helpers shared by every script: seeding, git hash, result files.

They live in one place so that every experiment is seeded and logged the same way,
which is what makes runs comparable (see the fairness rules in the build instructions).
"""
import json
import os
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent


def set_seed(seed: int) -> None:
    """Seeds python, numpy and torch. cudnn stays non-deterministic for speed;
    seed-to-seed variation is measured with 3 seeds anyway."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def git_commit() -> str:
    """Current commit hash, or 'unknown' outside a git checkout (e.g. a copied folder)."""
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def count_params(model: torch.nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


@torch.no_grad()
def measure_latency(model, input_shape=(1, 3, 288, 384), device="cpu", n_warmup=10, n_runs=50) -> float:
    """Mean forward time in milliseconds for one image (batch size 1)."""
    model.eval()
    x = torch.randn(*input_shape, device=device)
    for _ in range(n_warmup):
        model(x)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_runs):
        model(x)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n_runs * 1000.0


def save_result(name: str, payload: dict, results_dir=None) -> Path:
    """Writes results/<name>.json and adds the git commit hash."""
    results_dir = Path(results_dir) if results_dir else REPO_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    payload = dict(payload)
    payload.setdefault("git_commit", git_commit())
    path = results_dir / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2, default=float))
    return path
