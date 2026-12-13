"""Dataset shapes, cleaning masks, the flip rule and the splits. No real data needed."""
import json

import numpy as np
import torch

from src import data as D


def test_item_shapes_and_dtypes(tmp_path):
    arrays = D.make_synthetic_arrays(n=10, h=32, w=48)
    splits = D.make_splits(n_train_total=10, n_test=10, path=tmp_path / "s.json")
    ds = D.NYUv2("train", augment=True, splits=splits, arrays=arrays)
    s = ds[0]
    assert s["image"].shape == (3, 32, 48) and s["image"].dtype == torch.float32
    assert s["seg"].shape == (32, 48) and s["seg"].dtype == torch.int64
    assert s["depth"].shape == (1, 32, 48) and s["depth"].dtype == torch.float32
    assert s["normal"].shape == (3, 32, 48)
    for t in ("seg", "depth", "normal"):
        assert s[f"{t}_valid"].shape == (32, 48) and s[f"{t}_valid"].dtype == torch.bool
    assert int(s["seg"].max()) < D.NUM_CLASSES


def test_tasks_argument_hides_labels(tmp_path):
    arrays = D.make_synthetic_arrays(n=4)
    splits = D.make_splits(n_train_total=4, n_test=4, path=tmp_path / "s.json")
    s = D.NYUv2("test", tasks=("seg",), splits=splits, arrays=arrays)[0]
    assert "seg" in s and "depth" not in s and "normal" not in s and "depth_valid" not in s


def test_clean_seg_mask():
    seg, valid = D.clean_seg(np.array([[0, 12, -1, 255, 13]]))
    assert valid.tolist() == [[True, True, False, False, False]]
    assert seg.tolist() == [[0, 12, 0, 0, 0]]


def test_clean_depth_mask():
    d, valid = D.clean_depth(np.array([[[1.5, 0.0, np.nan, np.inf, -1.0]]], dtype=np.float32))
    assert valid.tolist() == [[True, False, False, False, False]]
    assert np.isfinite(d).all() and d[0, 0, 0] == 1.5 and (d[0, 0, 1:] == 0).all()


def test_clean_normal_mask_and_renormalise():
    n = np.zeros((3, 1, 3), dtype=np.float32)
    n[:, 0, 0] = [0, 0, 2.0]          # valid but not unit -> re-normalised
    n[:, 0, 1] = [0, 0, 0]            # zero vector -> invalid
    n[:, 0, 2] = [np.nan, 0, 1]       # non-finite -> invalid
    out, valid = D.clean_normal(n)
    assert valid.tolist() == [[True, False, False]]
    assert np.allclose(out[:, 0, 0], [0, 0, 1]) and (out[:, 0, 1:] == 0).all()


def test_clean_image_range():
    img = D.clean_image(np.full((3, 2, 2), 255.0))
    assert img.max() == 1.0


def _plane_depth_and_normals(h=24, w=32, f=20.0, n_true=(0.4, -0.3, -0.866), d0=3.0):
    """Depth of a 3D plane n.X = -d0 seen by a pinhole camera, and its normal map"""
    n_true = np.asarray(n_true) / np.linalg.norm(n_true)
    u, v = np.meshgrid(np.arange(w) - (w - 1) / 2, np.arange(h) - (h - 1) / 2)
    rays = np.stack([u / f, v / f, np.ones_like(u)], 0)        # (3, H, W)
    z = -d0 / np.tensordot(n_true, rays, axes=1)                # depth along z
    normals = np.broadcast_to(n_true.reshape(3, 1, 1), (3, h, w)).astype(np.float32)
    return z[None].astype(np.float32), normals.copy(), f


def _normals_from_depth(depth, f):
    """Normals from a depth map: cross product of the 3D point gradients."""
    z = depth[0]
    h, w = z.shape
    u, v = np.meshgrid(np.arange(w) - (w - 1) / 2, np.arange(h) - (h - 1) / 2)
    P = np.stack([u * z / f, v * z / f, z], 0)
    du = np.gradient(P, axis=2)
    dv = np.gradient(P, axis=1)
    n = np.cross(du, dv, axis=0)
    n /= np.linalg.norm(n, axis=0, keepdims=True)
    # orient towards the camera (negative z), same as the ground truth plane normal
    return np.where(n[2:3] > 0, -n, n)


def test_flip_rule_on_synthetic_plane():
    depth, normals, f = _plane_depth_and_normals()
    assert np.allclose(_normals_from_depth(depth, f), normals, atol=1e-4)  # geometry sanity check
    # Mirror the scene: flip the depth image, recompute normals geometrically.
    mirrored_truth = _normals_from_depth(depth[..., ::-1].copy(), f)
    assert np.allclose(D.hflip_normal(normals), mirrored_truth, atol=1e-4)
    # The naive rule (flip the image but keep the sign) must be wrong here.
    assert not np.allclose(normals[..., ::-1], mirrored_truth, atol=1e-2)


def test_flip_sample_keeps_alignment():
    arrays = D.make_synthetic_arrays(n=1, h=4, w=6)
    s = {"image": arrays["image"][0].astype(np.float32), "seg": arrays["seg"][0],
         "normal": arrays["normal"][0].astype(np.float32), "teacher_seg": np.random.rand(13, 4, 6),
         "teacher_depth": np.random.rand(1, 4, 6),
         "teacher_normal": arrays["normal"][0].astype(np.float32)}
    f = D.hflip_sample(s)
    assert np.array_equal(f["seg"], s["seg"][:, ::-1])
    assert np.array_equal(f["teacher_seg"], s["teacher_seg"][..., ::-1])
    assert np.array_equal(f["teacher_depth"], s["teacher_depth"][..., ::-1])
    # cached teacher normals follow the same sign rule as the ground-truth normals
    assert np.array_equal(f["teacher_normal"][0], -s["teacher_normal"][0, :, ::-1])
    assert np.array_equal(f["teacher_normal"][1:], s["teacher_normal"][1:, :, ::-1])
    assert np.array_equal(f["normal"][1:], s["normal"][1:, :, ::-1])
    assert np.array_equal(f["normal"][0], -s["normal"][0, :, ::-1])
    assert np.array_equal(D.hflip_sample(f)["normal"], s["normal"])  # flipping twice is identity


def test_splits_disjoint_and_saved(tmp_path):
    p = tmp_path / "splits.json"
    s = D.make_splits(path=p)
    assert p.exists() and json.loads(p.read_text()) == s
    assert not set(s["train"]) & set(s["val"])
    assert len(s["train"]) + len(s["val"]) == 795 and len(s["val"]) == 80
    assert D.make_splits(path=tmp_path / "again.json") == s  # same seed -> same split


def test_label_frac_and_teacher_shuffle(tmp_path):
    arrays = D.make_synthetic_arrays(n=20, h=16, w=24)
    arrays["teacher_depth"] = np.arange(20, dtype=np.float32)[:, None, None, None] * np.ones((20, 1, 4, 6), np.float32)
    splits = D.make_splits(n_train_total=20, n_test=4, path=tmp_path / "s.json")
    ds = D.NYUv2("train", tasks=("seg",), splits=splits, arrays=arrays, extra={"teacher_depth": arrays["teacher_depth"]},
                 label_frac=0.25, shuffle_extra=True)
    has_label = [bool(ds[i]["seg_valid"].any()) for i in range(len(ds))]
    assert sum(has_label) == round(0.25 * len(ds))
    moved = [int(ds[i]["teacher_depth"][0, 0, 0]) != ds[i]["index"] for i in range(len(ds))]
    assert sum(moved) > len(ds) // 2
