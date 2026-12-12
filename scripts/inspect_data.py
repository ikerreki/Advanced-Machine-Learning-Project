"""Phase 1: look at the raw NYUv2 data from Hugging Face and write down what it really is.

Goes over every image of both splits (only 1449, so no need to sample) and records
dtypes, shapes, value ranges, ignore labels, invalid pixels and class frequencies.
Writes docs/phase1_data_stats.json and the 6-example figure docs/figures/phase1_examples.png.

Usage: python scripts/inspect_data.py [--limit N]
"""
import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "hf"))
sys.path.insert(0, str(ROOT))


def describe_split(ds, limit=None):
    n = len(ds) if limit is None else min(limit, len(ds))
    first = ds[0]
    info = {"n_images": len(ds), "n_inspected": n,
            "fields": {k: {"dtype": str(np.asarray(v).dtype), "shape": list(np.asarray(v).shape)}
                       for k, v in first.items()}}
    img_min, img_max, img_is_k255 = np.inf, -np.inf, True
    seg_counts = Counter()
    d_min, d_max, d_zero, d_nonfinite, d_neg, n_pix = np.inf, -np.inf, 0, 0, 0, 0
    nrm_zero, nrm_nonfinite, nrm_norm_dev, nrm_min, nrm_max = 0, 0, 0.0, np.inf, -np.inf
    nrm_mean_valid = np.zeros(3)
    nrm_n_valid = 0
    noise_min, noise_max, noise_nonzero = np.inf, -np.inf, 0
    for i in range(n):
        s = ds[i]
        img = np.asarray(s["image"], dtype=np.float32)
        img_min, img_max = min(img_min, img.min()), max(img_max, img.max())
        if img_is_k255:  # are values exactly k/255 (i.e. originally uint8)?
            img_is_k255 = bool(np.allclose(img * 255, np.round(img * 255), atol=1e-3))
        seg = np.asarray(s["segmentation"])
        u, c = np.unique(seg, return_counts=True)
        seg_counts.update(dict(zip(u.tolist(), c.tolist())))
        d = np.asarray(s["depth"], dtype=np.float32)
        fin = np.isfinite(d)
        d_nonfinite += int((~fin).sum())
        df = d[fin]
        d_min, d_max = min(d_min, df.min()), max(d_max, df.max())
        d_zero += int((df == 0).sum())
        d_neg += int((df < 0).sum())
        n_pix += d.size
        nrm = np.asarray(s["normal"], dtype=np.float32)  # (3, H, W)
        nrm_nonfinite += int((~np.isfinite(nrm)).any(0).sum())
        norm = np.linalg.norm(np.nan_to_num(nrm), axis=0)
        zero = norm < 1e-6
        nrm_zero += int(zero.sum())
        valid = ~zero
        nrm_norm_dev = max(nrm_norm_dev, float(np.abs(norm[valid] - 1).max()) if valid.any() else 0.0)
        nrm_min, nrm_max = min(nrm_min, nrm.min()), max(nrm_max, nrm.max())
        nrm_mean_valid += nrm[:, valid].sum(1)
        nrm_n_valid += int(valid.sum())
        if "noise" in s:
            z = np.asarray(s["noise"], dtype=np.float32)
            noise_min, noise_max = min(noise_min, z.min()), max(noise_max, z.max())
            noise_nonzero += int((z != 0).sum())
    total_seg = sum(seg_counts.values())
    info["image"] = {"min": float(img_min), "max": float(img_max), "values_are_k_over_255": img_is_k255}
    info["segmentation"] = {
        "unique_values": sorted(seg_counts),
        "pixel_fraction_per_value": {int(k): seg_counts[k] / total_seg for k in sorted(seg_counts)},
    }
    info["depth"] = {"min": float(d_min), "max": float(d_max), "zero_fraction": d_zero / n_pix,
                     "negative_fraction": d_neg / n_pix, "nonfinite_fraction": d_nonfinite / n_pix}
    info["normal"] = {"min": float(nrm_min), "max": float(nrm_max), "zero_vector_fraction": nrm_zero / n_pix,
                      "nonfinite_fraction": nrm_nonfinite / n_pix,
                      "max_abs_norm_minus_1_on_valid": nrm_norm_dev,
                      "mean_vector_on_valid": (nrm_mean_valid / max(nrm_n_valid, 1)).tolist()}
    if noise_min is not np.inf:
        info["noise"] = {"min": float(noise_min), "max": float(noise_max), "nonzero_fraction": noise_nonzero / n_pix}
    return info


def make_figure(ds, out_path, n=6):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.data import seg_colormap

    idx = np.linspace(0, len(ds) - 1, n).astype(int)
    fig, axes = plt.subplots(n, 4, figsize=(12, 2.4 * n))
    for r, i in enumerate(idx):
        s = ds[int(i)]
        img = np.asarray(s["image"], dtype=np.float32).transpose(1, 2, 0)
        seg = np.asarray(s["segmentation"])
        d = np.asarray(s["depth"], dtype=np.float32)[0]
        nrm = np.asarray(s["normal"], dtype=np.float32).transpose(1, 2, 0)
        nrm_rgb = np.where(np.linalg.norm(nrm, axis=2, keepdims=True) > 1e-6, (nrm + 1) / 2, 0)
        panels = [(np.clip(img, 0, 1), "photo"), (seg_colormap(seg), "segmentation"),
                  (d, "depth (m)"), (np.clip(nrm_rgb, 0, 1), "normals (xyz -> rgb)")]
        for c, (im, title) in enumerate(panels):
            ax = axes[r, c]
            h = ax.imshow(im, cmap="plasma" if c == 2 else None)
            if c == 2:
                fig.colorbar(h, ax=ax, fraction=0.035)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="inspect only the first N images per split")
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    args = ap.parse_args()
    from src.data import load_raw_split

    out = ROOT / "docs" / "phase1_data_stats.json"
    stats = json.loads(out.read_text()) if out.exists() else {}
    for split in args.splits:
        ds = load_raw_split(split)
        stats[split] = describe_split(ds, args.limit)
        print(split, json.dumps({k: v for k, v in stats[split].items() if k != "fields"}, indent=1)[:2000])
        if split == "train":
            make_figure(ds, ROOT / "docs" / "figures" / "phase1_examples.png")
    out.write_text(json.dumps(stats, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
