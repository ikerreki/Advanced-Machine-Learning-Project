"""Argument defaults and helpers of src/train.py that decide fairness between runs."""
import torch

from src.train import match_size, parse_args


def test_student_is_selected_on_its_main_task_in_every_variant():
    v1 = ["--name", "x", "--model", "student", "--tasks", "seg"]
    v3 = ["--name", "x", "--model", "student", "--tasks", "seg", "depth", "--label_tasks", "seg",
          "--teacher_tasks", "depth"]
    v4 = ["--name", "x", "--model", "student", "--tasks", "seg", "depth", "--label_tasks", "seg", "depth"]
    for argv in (v1, v3, v4):
        args, _ = parse_args(argv)
        assert args.eval_tasks == ["seg"], argv
    # the reverse direction: depth student with a segmentation teacher
    args, _ = parse_args(["--name", "x", "--model", "student", "--tasks", "depth", "seg",
                          "--label_tasks", "depth", "--teacher_tasks", "seg"])
    assert args.eval_tasks == ["depth"]


def test_multitask_models_are_still_evaluated_on_all_label_tasks():
    args, _ = parse_args(["--name", "x", "--model", "mtl_hard", "--tasks", "seg", "depth", "normal"])
    assert args.eval_tasks == ["seg", "depth", "normal"]
    args, _ = parse_args(["--name", "x", "--model", "mtl_soft_l2", "--tasks", "seg", "depth"])
    assert args.eval_tasks == ["seg", "depth"] and args.soft_lambda > 0


def test_match_size_upsamples_low_res_teacher_outputs():
    t = torch.randn(2, 13, 8, 12)
    assert match_size(t, (32, 48), "seg").shape == (2, 13, 32, 48)
    assert match_size(t, (8, 12), "seg") is t  # full-resolution cache is left untouched
    n = match_size(torch.randn(1, 3, 8, 12), (32, 48), "normal")
    assert torch.allclose(n.norm(dim=1), torch.ones(1, 32, 48), atol=1e-5)
