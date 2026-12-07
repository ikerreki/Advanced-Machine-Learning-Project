"""Output shapes, output constraints and parameter counts of the ResNet18-based models."""
import torch

from src.models import CrossStitchNet, MultiTaskNet, SingleTaskNet, SoftSharingNet, Student, build_model
from src.models.heads import DinoHead
from src.utils import count_params


def test_single_task_shapes_and_constraints():
    x = torch.randn(2, 3, 96, 128)
    for task, ch in (("seg", 13), ("depth", 1), ("normal", 3)):
        out = SingleTaskNet(task, pretrained=False)(x)[task]
        assert out.shape == (2, ch, 96, 128)
    assert (SingleTaskNet("depth", pretrained=False)(x)["depth"] > 0).all()
    n = SingleTaskNet("normal", pretrained=False)(x)["normal"]
    assert torch.allclose(n.norm(dim=1), torch.ones(2, 96, 128), atol=1e-4)


def test_param_counts():
    single = count_params(SingleTaskNet("seg", pretrained=False))
    hard = count_params(MultiTaskNet(("seg", "depth", "normal"), pretrained=False))
    soft = count_params(CrossStitchNet(pretrained=False))
    assert 11.0e6 < single < 12.5e6            # ResNet18 (11.2M without fc) + light head
    assert hard < 1.1 * single                  # heads are small
    assert 2.9 * single < soft < 3.1 * single   # three encoders


def test_cross_stitch_init_and_forward():
    net = CrossStitchNet(pretrained=False)
    a = torch.tensor(net.alpha_matrices()[0])
    assert torch.allclose(a.diag(), torch.full((3,), 0.9)) and torch.isclose(a[0, 1], torch.tensor(0.05))
    out = net(torch.randn(1, 3, 64, 96))
    assert set(out) == {"seg", "depth", "normal"} and out["seg"].shape == (1, 13, 64, 96)


def test_soft_sharing_penalty():
    net = SoftSharingNet(("seg", "depth"), pretrained=False)
    # same starting weights for both encoders (as with ImageNet init) -> penalty exactly 0
    net.encoders["depth"].load_state_dict(net.encoders["seg"].state_dict())
    assert net.sharing_penalty().item() == 0.0
    # move one weight of one encoder by 0.5 -> penalty 0.25
    with torch.no_grad():
        next(net.encoders["depth"].parameters()).view(-1)[0] += 0.5
    assert abs(net.sharing_penalty().item() - 0.25) < 1e-5
    # the penalty is differentiable and pulls both encoders together
    net.sharing_penalty().backward()
    g_seg = next(net.encoders["seg"].parameters()).grad.view(-1)[0]
    g_depth = next(net.encoders["depth"].parameters()).grad.view(-1)[0]
    assert g_seg.item() < 0 < g_depth.item()


def test_soft_sharing_forward_and_params():
    net = build_model("mtl_soft_l2", ("seg", "depth", "normal"), pretrained=False)
    out = net(torch.randn(1, 3, 64, 96))
    assert set(out) == {"seg", "depth", "normal"} and out["depth"].shape == (1, 1, 64, 96)
    single = count_params(SingleTaskNet("seg", pretrained=False))
    assert 2.9 * single < count_params(net) < 3.1 * single


def test_student_heads():
    assert set(Student("seg", "depth", pretrained=False).heads) == {"seg", "depth"}
    assert set(Student("seg", None, pretrained=False).heads) == {"seg"}


def test_dino_head_shape():
    feats = torch.randn(2, 3072, 20, 27)
    assert DinoHead("seg")(feats).shape == (2, 13, 288, 384)
    assert (DinoHead("depth")(feats) > 0).all()
