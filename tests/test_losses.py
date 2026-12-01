"""Checks that losses are zero for perfect predictions and that masks really exclude pixels."""
import pytest
import torch
import torch.nn.functional as F

from src.losses import depth_loss, kd_depth_loss, kd_seg_loss, normal_loss, seg_loss


def test_seg_loss_mask():
    target = torch.tensor([[[0, 1]]])
    logits = torch.zeros(1, 13, 1, 2)
    logits[0, 0, 0, 0] = 100.0  # pixel 0 confidently right
    logits[0, 5, 0, 1] = 100.0  # pixel 1 confidently wrong
    all_valid = torch.ones(1, 1, 2, dtype=torch.bool)
    first_only = torch.tensor([[[True, False]]])
    assert seg_loss(logits, target, all_valid) > 10
    assert seg_loss(logits, target, first_only) == pytest.approx(0.0, abs=1e-6)


def test_seg_loss_no_valid_pixels_is_zero_not_nan():
    logits = torch.randn(1, 13, 2, 2, requires_grad=True)
    loss = seg_loss(logits, torch.zeros(1, 2, 2, dtype=torch.long), torch.zeros(1, 2, 2, dtype=torch.bool))
    assert loss.item() == 0.0
    loss.backward()  # still differentiable


def test_depth_loss_mask_and_value():
    t = torch.tensor([[[[2.0, 0.0]]]])
    p = torch.tensor([[[[3.0, 9.0]]]])
    assert depth_loss(p, t, t[:, 0] > 0).item() == pytest.approx(1.0)


def test_normal_loss_values():
    n = torch.zeros(1, 3, 1, 2)
    n[:, 2] = 1.0
    valid = torch.ones(1, 1, 2, dtype=torch.bool)
    assert normal_loss(n, n, valid).item() == pytest.approx(0.0, abs=1e-6)
    assert normal_loss(-n, n, valid).item() == pytest.approx(2.0, abs=1e-6)
    zero_t = n.clone()
    zero_t[:, :, :, 1] = 0.0  # invalid normal, masked out
    assert normal_loss(n, zero_t, torch.tensor([[[True, False]]])).item() == pytest.approx(0.0, abs=1e-6)


def test_kd_seg_zero_when_equal_and_positive_otherwise():
    g = torch.Generator().manual_seed(0)
    t = torch.randn(2, 13, 4, 4, generator=g)
    valid = torch.ones(2, 4, 4, dtype=torch.bool)
    for T in (2.0, 4.0):
        assert kd_seg_loss(t.clone(), t, valid, T).item() == pytest.approx(0.0, abs=1e-5)
        assert kd_seg_loss(torch.randn(2, 13, 4, 4, generator=g), t, valid, T).item() > 0


def test_kd_seg_matches_kl_div():
    g = torch.Generator().manual_seed(0)
    s = torch.randn(1, 13, 3, 3, generator=g)
    t = torch.randn(1, 13, 3, 3, generator=g)
    valid = torch.ones(1, 3, 3, dtype=torch.bool)
    T = 2.0
    ref = F.kl_div(F.log_softmax(s / T, 1), F.log_softmax(t / T, 1), log_target=True, reduction="sum") / 9 * T * T
    assert kd_seg_loss(s, t, valid, T).item() == pytest.approx(ref.item(), rel=1e-5)


def test_kd_depth():
    t = torch.full((1, 1, 2, 2), 3.0)
    valid = torch.ones(1, 2, 2, dtype=torch.bool)
    assert kd_depth_loss(t + 0.5, t.half(), valid).item() == pytest.approx(0.5)
