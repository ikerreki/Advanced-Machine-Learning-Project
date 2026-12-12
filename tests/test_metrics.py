"""Hand-made cases where the right metric value is known."""
import math

import pytest
import torch
import torch.nn.functional as F

from src.metrics import DepthMeter, NormalMeter, SegMeter, delta_m, relative_change


def test_seg_perfect_prediction():
    g = torch.Generator().manual_seed(0)
    target = torch.randint(0, 13, (2, 8, 8), generator=g)
    valid = torch.ones_like(target, dtype=torch.bool)
    m = SegMeter(13)
    m.update(target.clone(), target, valid)
    out = m.compute()
    assert out["miou"] == pytest.approx(1.0)
    assert out["pixel_acc"] == pytest.approx(1.0)


def test_seg_known_confusion():
    # gt: [0,0,1,1], pred: [0,1,1,1] -> IoU0 = 1/2, IoU1 = 2/3, acc = 3/4
    target = torch.tensor([[[0, 0, 1, 1]]])
    pred = torch.tensor([[[0, 1, 1, 1]]])
    valid = torch.ones_like(target, dtype=torch.bool)
    m = SegMeter(13)
    m.update(pred, target, valid)
    out = m.compute()
    assert out["miou"] == pytest.approx((0.5 + 2 / 3) / 2)
    assert out["pixel_acc"] == pytest.approx(0.75)


def test_seg_mask_excludes_pixels():
    target = torch.tensor([[[0, 0, 1, 1]]])
    pred = torch.tensor([[[0, 0, 1, 0]]])  # the last pixel is wrong ...
    valid = torch.tensor([[[True, True, True, False]]])  # ... but masked out
    m = SegMeter(13)
    m.update(pred, target, valid)
    assert m.compute()["miou"] == pytest.approx(1.0)


def test_seg_random_is_low():
    g = torch.Generator().manual_seed(0)
    target = torch.randint(0, 13, (4, 32, 32), generator=g)
    pred = torch.randint(0, 13, (4, 32, 32), generator=g)
    m = SegMeter(13)
    m.update(pred, target, torch.ones_like(target, dtype=torch.bool))
    out = m.compute()
    assert out["pixel_acc"] == pytest.approx(1 / 13, abs=0.03)
    assert out["miou"] < 0.1


def test_seg_accumulates_over_split_not_per_image():
    # image 1: class 0 perfect; image 2: class 1 all wrong (predicted 0).
    m = SegMeter(2)
    t1 = torch.zeros(1, 1, 4, dtype=torch.long)
    m.update(t1, t1, torch.ones_like(t1, dtype=torch.bool))
    t2 = torch.ones(1, 1, 4, dtype=torch.long)
    m.update(torch.zeros_like(t2), t2, torch.ones_like(t2, dtype=torch.bool))
    # pooled: class0 tp=4, union=8 -> 0.5 ; class1 tp=0 -> 0 ; mIoU 0.25
    assert m.compute()["miou"] == pytest.approx(0.25)


def test_depth_perfect_and_known_error():
    t = torch.full((1, 1, 2, 2), 2.0)
    valid = torch.ones(1, 2, 2, dtype=torch.bool)
    m = DepthMeter()
    m.update(t.clone(), t, valid)
    out = m.compute()
    assert out["abs_rel"] == 0 and out["abs_err"] == 0 and out["rmse"] == 0 and out["delta1"] == 1

    m = DepthMeter()
    m.update(t * 1.5, t, valid)  # every pixel off by 1 m, ratio 1.5
    out = m.compute()
    assert out["abs_err"] == pytest.approx(1.0)
    assert out["abs_rel"] == pytest.approx(0.5)
    assert out["rmse"] == pytest.approx(1.0)
    assert out["delta1"] == 0.0


def test_depth_mask_excludes_pixels():
    t = torch.tensor([[[[1.0, 0.0]]]])  # second pixel invalid (depth 0)
    p = torch.tensor([[[[1.0, 5.0]]]])
    valid = t[:, 0] > 0
    m = DepthMeter()
    m.update(p, t, valid)
    assert m.compute()["abs_err"] == 0.0


def test_normal_perfect_and_90_degrees():
    n = torch.zeros(1, 3, 2, 2)
    n[:, 2] = 1.0
    valid = torch.ones(1, 2, 2, dtype=torch.bool)
    m = NormalMeter()
    m.update(n.clone(), n, valid)
    out = m.compute()
    assert out["mean_angle"] == pytest.approx(0.0, abs=1e-4)
    assert out["median_angle"] < 0.01 + 1e-9
    assert out["within_11.25"] == 1.0

    p = torch.zeros(1, 3, 2, 2)
    p[:, 0] = 1.0  # orthogonal
    m = NormalMeter()
    m.update(p, n, valid)
    out = m.compute()
    assert out["mean_angle"] == pytest.approx(90.0, abs=1e-4)
    assert out["median_angle"] == pytest.approx(90.0, abs=0.01)
    assert out["within_30"] == 0.0


def test_normal_median_matches_torch():
    g = torch.Generator().manual_seed(1)
    p = F.normalize(torch.randn(2, 3, 16, 16, generator=g), dim=1)
    t = F.normalize(torch.randn(2, 3, 16, 16, generator=g), dim=1)
    valid = torch.ones(2, 16, 16, dtype=torch.bool)
    m = NormalMeter()
    m.update(p, t, valid)
    ang = torch.rad2deg(torch.acos((p * t).sum(1).clamp(-1, 1))).flatten()
    assert m.compute()["median_angle"] == pytest.approx(float(ang.median()), abs=0.02)
    assert m.compute()["mean_angle"] == pytest.approx(float(ang.mean()), abs=1e-6)


def test_normal_mask_excludes_pixels():
    n = torch.zeros(1, 3, 1, 2)
    n[:, 2] = 1.0
    p = n.clone()
    p[:, :, :, 1] = torch.tensor([1.0, 0.0, 0.0]).view(1, 3, 1)  # wrong pixel
    valid = torch.tensor([[[True, False]]])
    m = NormalMeter()
    m.update(p, n, valid)
    assert m.compute()["mean_angle"] == pytest.approx(0.0, abs=1e-4)


def test_delta_m_signs():
    base = {"seg": {"miou": 0.40}, "depth": {"abs_rel": 0.20}}
    better = {"seg": {"miou": 0.44}, "depth": {"abs_rel": 0.18}}  # both 10% better
    out = delta_m(better, base)
    assert out["delta_seg"] == pytest.approx(10.0)
    assert out["delta_depth"] == pytest.approx(10.0)
    assert out["delta_m"] == pytest.approx(10.0)
    assert relative_change(0.22, 0.20, "abs_rel") == pytest.approx(-10.0)
    assert math.isclose(delta_m(base, base)["delta_m"], 0.0)
