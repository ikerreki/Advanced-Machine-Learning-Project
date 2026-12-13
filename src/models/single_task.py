"""Single-task baseline: ResNet18 encoder + one FPN head (phase 3)."""
from .mtl_hard import MultiTaskNet


def SingleTaskNet(task, pretrained=True):
    return MultiTaskNet((task,), pretrained)
