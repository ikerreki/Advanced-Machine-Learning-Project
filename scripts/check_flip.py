"""Phase 1: verify the normals convention and the horizontal-flip rule on real images.

Idea: normals can be recomputed from the depth map alone (back-project pixels to 3D
with a pinhole camera, take the cross product of neighbouring point differences).
1. Compare these depth-derived normals with the dataset normals to find which
   channel is horizontal / vertical / depth and with which sign (the convention).
2. Flip the depth map, recompute normals geometrically, and compare them with
   (a) our rule hflip_normal(gt): mirror + negate channel NORMAL_X_CHANNEL,
   (b) the naive rule: mirror only.
   The right rule must agree with geometry about as well as the unflipped data does.
Writes docs/phase1_flip_check.json and docs/figures/phase1_flip_check.png.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data import NORMAL_X_CHANNEL, hflip_normal  # noqa: E402

F_PX = 518.8579 * 384 / 640  # NYUv2 Kinect focal length, scaled from 640x480 to 384x288


def normals_from_depth(z, f=F_PX):
    """(H, W) depth -> (3, H, W) camera-frame normals (x right, y down, z forward), facing the camera."""
    h, w = z.shape
    u, v = np.meshgrid(np.arange(w) - (w - 1) / 2, np.arange(h) - (h - 1) / 2)
    P = np.stack([u * z / f, v * z / f, z], 0)
    n = np.cross(np.gradient(P, axis=2), np.gradient(P, axis=1), axis=0)
    n /= np.linalg.norm(n, axis=0, keepdims=True) + 1e-12
    return np.where(n[2:3] > 0, -n, n)


def mean_angle(a, b, valid):
    cos = np.clip((a * b).sum(0), -1, 1)[valid]
    return float(np.degrees(np.arccos(cos)).mean())


def main(n_images=100):
    arr = {k: np.load(ROOT / "data" / "nyuv2" / f"train_{k}.npy", mmap_mode="r") for k in ("depth", "normal", "image")}
    idx = np.linspace(0, len(arr["depth"]) - 1, n_images).astype(int)

    # 1. convention: correlation between gt channels and geometric x/y/z
    C = np.zeros((3, 3))
    for i in idx:
        z = arr["depth"][i, 0].astype(np.float64)
        gt = arr["normal"][i].astype(np.float64)
        valid = (z > 0) & (np.abs(gt).sum(0) > 0)
        valid[1:-1, 1:-1] &= (z[:-2, 1:-1] > 0) & (z[2:, 1:-1] > 0) & (z[1:-1, :-2] > 0) & (z[1:-1, 2:] > 0)
        geo = normals_from_depth(z)
        for c in range(3):
            for k in range(3):
                C[c, k] += np.corrcoef(gt[c][valid], geo[k][valid])[0, 1] / len(idx)
    perm = np.abs(C).argmax(1)            # gt channel c corresponds to geometric axis perm[c]
    sign = np.sign(C[np.arange(3), perm])
    to_gt = lambda g: np.stack([sign[c] * g[perm[c]] for c in range(3)], 0)

    # 2. flip rule
    res = {"original": [], "our_rule": [], "naive_rule": []}
    for i in idx:
        z = arr["depth"][i, 0].astype(np.float64)
        gt = arr["normal"][i].astype(np.float64)
        valid = (z > 0) & (np.abs(gt).sum(0) > 0)
        res["original"].append(mean_angle(to_gt(normals_from_depth(z)), gt, valid))
        geo_f = to_gt(normals_from_depth(z[:, ::-1].copy()))
        vf = valid[:, ::-1]
        res["our_rule"].append(mean_angle(geo_f, hflip_normal(gt), vf))
        res["naive_rule"].append(mean_angle(geo_f, gt[:, :, ::-1], vf))
    summary = {
        "n_images": len(idx),
        "corr_gt_channel_vs_geometric_xyz": C.round(3).tolist(),
        "gt_channel_to_geometric_axis": ["xyz"[p] for p in perm],
        "gt_channel_sign_vs_camera_frame(x right, y down, z forward)": sign.tolist(),
        "horizontal_channel": int(np.where(perm == 0)[0][0]),
        "NORMAL_X_CHANNEL_in_code": NORMAL_X_CHANNEL,
        "mean_angle_depth_normals_vs_gt_deg": {k: float(np.mean(v)) for k, v in res.items()},
    }
    print(json.dumps(summary, indent=2))
    (ROOT / "docs" / "phase1_flip_check.json").write_text(json.dumps(summary, indent=2))
    make_figure(arr, int(idx[len(idx) // 3]))


def make_figure(arr, i):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    img = arr["image"][i].transpose(1, 2, 0) / 255.0
    gt = arr["normal"][i].astype(np.float32)
    rgb = lambda n: np.where(np.abs(n).sum(0)[..., None] > 0, (n.transpose(1, 2, 0) + 1) / 2, 0)
    panels = [(img, "photo"), (rgb(gt), "normals"), (img[:, ::-1], "flipped photo"),
              (rgb(hflip_normal(gt)), "flipped normals, x negated (ours)"), (rgb(gt[:, :, ::-1]), "flipped normals, naive")]
    fig, axes = plt.subplots(1, 5, figsize=(17, 2.8))
    for ax, (im, title) in zip(axes, panels):
        ax.imshow(np.clip(im, 0, 1)); ax.set_title(title, fontsize=9); ax.axis("off")
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "figures" / "phase1_flip_check.png", dpi=110)


if __name__ == "__main__":
    main()
