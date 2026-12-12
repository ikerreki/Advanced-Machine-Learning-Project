"""Model zoo: single-task, hard sharing, cross-stitch, DINOv2 teacher, student."""
from .mtl_hard import MultiTaskNet
from .mtl_soft import CrossStitchNet
from .single_task import SingleTaskNet
from .student import Student


def build_model(kind, tasks, pretrained=True):
    if kind in ("single", "mtl_hard", "student"):
        return MultiTaskNet(tasks, pretrained)
    if kind == "mtl_soft":
        return CrossStitchNet(tasks, pretrained)
    raise ValueError(f"unknown model kind {kind}")
