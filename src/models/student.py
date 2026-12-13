"""Distillation student (phase 7): ResNet18 + main head for task A + auxiliary head for task B."""
from .mtl_hard import MultiTaskNet


def Student(main_task, aux_task=None, pretrained=True):
    tasks = (main_task,) if aux_task is None or aux_task == main_task else (main_task, aux_task)
    net = MultiTaskNet(tasks, pretrained)
    net.main_task = main_task
    return net
