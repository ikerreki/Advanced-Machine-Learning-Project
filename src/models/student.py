"""Distillation student (phase 7): ResNet18 + main head for task A + auxiliary head for task B.

The auxiliary head only exists to receive a training signal (teacher outputs of B in
variant V3, real labels of B in V4). At test time only task A is evaluated.
For V1 and V2 the student has no auxiliary head (same network as the baseline).
"""
from .mtl_hard import MultiTaskNet


def Student(main_task, aux_task=None, pretrained=True):
    tasks = (main_task,) if aux_task is None or aux_task == main_task else (main_task, aux_task)
    net = MultiTaskNet(tasks, pretrained)
    net.main_task = main_task
    return net
