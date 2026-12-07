"""Phase 6: DINOv2 feature grid, frozen backbone, teacher caches and the feature dataset.
Uses a tiny randomly initialised DINOv2 (same code path as the real one, no download)."""
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src import data as D
from src.cache_dino import cache_features, cache_predictions
from src.models.dino_teacher import GRID, DinoBackbone, DinoTeacher
from src.models.heads import DinoHead
from src.train_teacher import FeatureDataset


def tiny_dinov2():
    from transformers import Dinov2Config, Dinov2Model
    cfg = Dinov2Config(hidden_size=16, num_hidden_layers=4, num_attention_heads=2, intermediate_size=32,
                       patch_size=14, image_size=28)
    return Dinov2Model(cfg)


class FakeViT(nn.Module):
    """Returns hidden states whose value is the token index, to check the grid layout."""

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=2)
        self.layernorm = nn.Identity()
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, pixel_values, output_hidden_states=True):
        b = pixel_values.shape[0]
        n = 1 + GRID[0] * GRID[1]
        idx = torch.arange(n, dtype=torch.float32).view(1, n, 1).expand(b, n, 2)
        return SimpleNamespace(hidden_states=tuple(idx + 1000 * k for k in range(5)))


def test_tokens_become_a_row_major_grid():
    feats = DinoBackbone(FakeViT())(torch.zeros(1, 3, 288, 384))
    assert feats.shape == (1, 4 * 2, *GRID)
    r, c = 7, 19
    # token 0 is CLS (dropped), so patch (r, c) is token 1 + r * 27 + c
    assert feats[0, 0, r, c].item() == 1 + r * GRID[1] + c + 1000 * 1   # first of the last 4 layers
    assert feats[0, -1, r, c].item() == 1 + r * GRID[1] + c + 1000 * 4  # last layer


def test_backbone_is_frozen_and_stays_in_eval():
    bb = DinoBackbone(tiny_dinov2())
    assert not any(p.requires_grad for p in bb.parameters())
    teacher = DinoTeacher(("seg", "depth"), bb)
    teacher.train()
    assert not bb.vit.training                    # no dropout / stochastic depth in the backbone
    out = teacher(torch.randn(2, 3, 288, 384))
    assert out["seg"].shape == (2, 13, 288, 384) and (out["depth"] > 0).all()
    trainable = [n for n, p in teacher.named_parameters() if p.requires_grad]
    assert trainable and all(n.startswith("heads.") for n in trainable)


def test_low_res_seg_logits_upsample_exactly():
    head = DinoHead("seg", in_channels=64).eval()
    f = torch.randn(2, 64, *GRID)
    full = head(f, out_size=(288, 384))
    low = head(f, low_res=True)
    assert low.shape == (2, 13, 80, 108)
    assert torch.allclose(F.interpolate(low, size=(288, 384), mode="bilinear", align_corners=False), full, atol=1e-5)


def _synthetic(h=32, w=48, n_train=12, n_test=6, c=8):
    arrays = {"train": D.make_synthetic_arrays(n=n_train, h=h, w=w, seed=1),
              "test": D.make_synthetic_arrays(n=n_test, h=h, w=w, seed=2)}
    rng = np.random.default_rng(0)
    plain = rng.normal(size=(n_train, c, *GRID)).astype(np.float16)
    feats = {"train": {"plain": plain, "flip": plain[..., ::-1].copy()},
             "test": {"plain": rng.normal(size=(n_test, c, *GRID)).astype(np.float16)}}
    splits = {"train": list(range(2, n_train)), "val": [0, 1], "test": list(range(n_test))}
    return arrays, feats, splits


def test_feature_dataset_flips_labels_with_features():
    arrays, feats, splits = _synthetic()
    ds = FeatureDataset("train", "normal", augment=True, splits=splits, feats=feats["train"], arrays=arrays["train"])
    seen = set()
    torch.manual_seed(0)
    for _ in range(4):
        for i in range(len(ds)):
            s = ds[i]
            j = splits["train"][i]
            n = arrays["train"]["normal"][j].astype(np.float32)
            if np.allclose(s["feat"].numpy(), feats["train"]["plain"][j].astype(np.float32)):
                assert np.allclose(s["normal"].numpy(), n)
                seen.add("plain")
            else:
                assert np.allclose(s["feat"].numpy(), feats["train"]["flip"][j].astype(np.float32))
                assert np.allclose(s["normal"].numpy(), D.hflip_normal(n))
                seen.add("flip")
    assert seen == {"plain", "flip"}
    assert "image" not in s and "seg" not in s   # only the labels of its own task


def test_cache_features_and_predictions(tmp_path):
    arrays, _, _ = _synthetic(n_train=5, n_test=3)
    bb = DinoBackbone(tiny_dinov2())
    import src.cache_dino as C
    C.N_SOURCE = {"train": 5, "test": 3}
    cache_features(bb, "cpu", batch_size=2, num_workers=0, out_dir=tmp_path / "dino", arrays=arrays)
    plain = np.load(tmp_path / "dino" / "train.npy")
    flip = np.load(tmp_path / "dino" / "train_flip.npy")
    assert plain.shape == (5, 64, *GRID) and np.load(tmp_path / "dino" / "test.npy").shape == (3, 64, *GRID)
    # the flipped cache really is the backbone on the flipped image
    x = D.NYUv2("train", tasks=(), splits={"train": [3], "val": [], "test": []}, arrays=arrays["train"])[0]["image"]
    ref = bb(torch.flip(x[None], dims=[-1]))[0].half().numpy()
    assert np.allclose(flip[3], ref, atol=1e-2)

    for task in ("seg", "depth", "normal"):
        (tmp_path / "ck" / f"teacher_{task}_seed0").mkdir(parents=True)
        torch.save(DinoHead(task, 64).state_dict(), tmp_path / "ck" / f"teacher_{task}_seed0" / "best.pt")
    cache_predictions(("seg", "depth", "normal"), 0, "cpu", batch_size=2, feat_dir=tmp_path / "dino",
                      out_dir=tmp_path / "teacher", ckpt_root=tmp_path / "ck")
    seg = np.load(tmp_path / "teacher" / "seg" / "train.npy")
    dep = np.load(tmp_path / "teacher" / "depth" / "test.npy")
    nrm = np.load(tmp_path / "teacher" / "normal" / "train.npy").astype(np.float32)
    assert seg.shape == (5, 13, 80, 108) and dep.shape == (3, 1, 288, 384) and (dep > 0).all()
    assert nrm.shape == (5, 3, 288, 384) and np.allclose(np.linalg.norm(nrm, axis=1), 1, atol=1e-2)
