"""Phase 3 sanity references: what you get without learning anything.

- Segmentation: predict the most frequent training class everywhere.
- Depth: predict the mean training depth everywhere.
- Normals: predict the mean training normal (re-normalised) everywhere.
Constants are estimated on our train split only, then scored on val and test with the
same metric code as the real models. Writes results/trivial_baselines.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data import NUM_CLASSES, NYUv2  # noqa: E402
from src.metrics import DepthMeter, NormalMeter, SegMeter  # noqa: E402
from src.utils import save_result  # noqa: E402


def main():
    train = NYUv2("train")
    counts = np.zeros(NUM_CLASSES)
    depth_sum = depth_n = 0.0
    normal_sum = np.zeros(3)
    for i in range(len(train)):
        s = train[i]
        counts += np.bincount(s["seg"][s["seg_valid"]].numpy(), minlength=NUM_CLASSES)
        d = s["depth"][0][s["depth_valid"]]
        depth_sum += float(d.sum()); depth_n += d.numel()
        normal_sum += s["normal"][:, s["normal_valid"]].sum(1).numpy()
    major = int(counts.argmax())
    mean_depth = depth_sum / depth_n
    mean_normal = normal_sum / np.linalg.norm(normal_sum)

    out = {"constants": {"majority_class": major, "mean_depth_m": mean_depth, "mean_normal": mean_normal.tolist()},
           "metrics": {}}
    for split in ("val", "test"):
        ds = NYUv2(split)
        seg, dep, nor = SegMeter(NUM_CLASSES), DepthMeter(), NormalMeter()
        for i in range(len(ds)):
            s = {k: (v[None] if torch.is_tensor(v) else v) for k, v in ds[i].items()}
            seg.update(torch.full_like(s["seg"], major), s["seg"], s["seg_valid"])
            dep.update(torch.full_like(s["depth"], mean_depth), s["depth"], s["depth_valid"])
            nor.update(torch.tensor(mean_normal, dtype=torch.float32).view(1, 3, 1, 1).expand_as(s["normal"]),
                       s["normal"], s["normal_valid"])
        m = seg.compute(); m.pop("iou_per_class")
        out["metrics"][split] = {"seg": m, "depth": dep.compute(), "normal": nor.compute()}
    print(json.dumps(out, indent=2))
    save_result("trivial_baselines", out)


if __name__ == "__main__":
    main()
