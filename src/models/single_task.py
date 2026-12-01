"""Single-task baseline: ResNet18 encoder + one FPN head (phase 3).

It is the hard-sharing network with only one task, so the only difference
between the baselines and the multi-task models is the number of tasks.
"""
from .mtl_hard import MultiTaskNet


def SingleTaskNet(task, pretrained=True):
    return MultiTaskNet((task,), pretrained)
