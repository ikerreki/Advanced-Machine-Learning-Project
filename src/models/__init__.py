"""Model zoo: single-task, hard sharing, soft sharing (L2 and cross-stitch), DINOv2 teacher, student."""
from .mtl_hard import MultiTaskNet
from .mtl_soft import CrossStitchNet, SoftSharingNet
from .single_task import SingleTaskNet
from .student import Student


def build_model(kind, tasks, pretrained=True):
    if kind in ("single", "mtl_hard", "student"):
        return MultiTaskNet(tasks, pretrained)
    if kind == "mtl_soft_l2":   # soft sharing as in the lecture (L2 penalty between networks)
        return SoftSharingNet(tasks, pretrained)
    if kind == "mtl_soft":      # cross-stitch (extra)
        return CrossStitchNet(tasks, pretrained)
    raise ValueError(f"unknown model kind {kind}")
