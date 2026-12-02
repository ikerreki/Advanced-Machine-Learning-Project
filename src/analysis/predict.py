"""Load a trained run from its result file and checkpoint, and predict on chosen images.

Used for qualitative figures (notebook, report). Works on CPU; a handful of images takes seconds.
"""
import json
from pathlib import Path

import numpy as np
import torch

from src.data import IMAGENET_MEAN, IMAGENET_STD, NYUv2
from src.models import build_model

ROOT = Path(__file__).resolve().parents[2]


def checkpoint_path(run_name):
    return ROOT / "checkpoints" / run_name / "best.pt"


def load_model(run_name, device="cpu"):
    """Rebuilds the network from results/<run_name>.json and loads checkpoints/<run_name>/best.pt.
    Returns None if either file is missing (e.g. the run was trained on another machine)."""
    res, ckpt = ROOT / "results" / f"{run_name}.json", checkpoint_path(run_name)
    if not (res.exists() and ckpt.exists()):
        return None
    args = json.loads(res.read_text(encoding="utf8"))["args"]
    model = build_model(args["model"], args["tasks"], pretrained=False)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    return model.to(device).eval()


@torch.no_grad()
def predict(models: dict, indices, split="test", device="cpu"):
    """models: {label: model}. Returns one dict per image with the photo, ground truth
    ('<task>_gt') and every model output ('<label>_<task>'), as numpy arrays."""
    ds = NYUv2(split)
    out = []
    for i in indices:
        s = ds[i]
        img = s["image"]
        sample = {"image": (img.numpy() * IMAGENET_STD + IMAGENET_MEAN).transpose(1, 2, 0).clip(0, 1),
                  "seg_gt": np.where(s["seg_valid"].numpy(), s["seg"].numpy(), -1),
                  "depth_gt": s["depth"][0].numpy(), "normal_gt": s["normal"].numpy(), "index": int(s["index"])}
        for label, model in models.items():
            pred = model(img[None].to(device))
            for t, v in pred.items():
                v = v[0].cpu()
                sample[f"{label}_{t}"] = v.argmax(0).numpy() if t == "seg" else (v[0].numpy() if t == "depth" else v.numpy())
        out.append(sample)
    return out
