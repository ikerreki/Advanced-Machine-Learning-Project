"""Masked training losses: one per task, plus the distillation losses for phase 7.

All losses average over valid pixels only. If a batch has no valid pixel for a
task, the loss is 0 (with a gradient path) instead of NaN, so training never crashes.

Shapes: logits (B, C, H, W), depth (B, 1, H, W), normals (B, 3, H, W), masks bool (B, H, W).
"""
import torch
import torch.nn.functional as F

IGNORE = -100  # internal ignore value for cross-entropy (PyTorch default)


def _masked_mean(per_pixel, valid):
    # per_pixel (B, H, W), valid (B, H, W)
    valid = valid.to(per_pixel.dtype)
    return (per_pixel * valid).sum() / valid.sum().clamp(min=1.0)


def seg_loss(logits, target, valid):
    """Cross-entropy, ignoring invalid pixels."""
    target = target.long().masked_fill(~valid, IGNORE)
    if not valid.any():
        return logits.sum() * 0.0
    return F.cross_entropy(logits, target, ignore_index=IGNORE)


def depth_loss(pred, target, valid):
    """L1 in metres on valid pixels."""
    return _masked_mean((pred - target).abs()[:, 0], valid)


def normal_loss(pred, target, valid):
    """1 - cosine similarity on valid pixels. pred is expected to be unit length."""
    cos = F.cosine_similarity(pred, target, dim=1, eps=1e-6)  # (B, H, W)
    return _masked_mean(1.0 - cos, valid)


TASK_LOSS = {"seg": seg_loss, "depth": depth_loss, "normal": normal_loss}


# ---- distillation (phase 7): the target is a teacher output, not a label ----

def kd_seg_loss(student_logits, teacher_logits, valid, T: float = 2.0):
    """KL(teacher || student) between temperature-softened class distributions,
    times T^2 (keeps gradient size comparable across T), averaged over valid pixels."""
    log_p_s = F.log_softmax(student_logits / T, dim=1)
    log_p_t = F.log_softmax(teacher_logits.float() / T, dim=1)
    kl = (log_p_t.exp() * (log_p_t - log_p_s)).sum(1)  # (B, H, W)
    return _masked_mean(kl, valid) * T * T


def kd_depth_loss(student_depth, teacher_depth, valid):
    """L1 between student and teacher depth."""
    return depth_loss(student_depth, teacher_depth.float(), valid)


def kd_normal_loss(student_normal, teacher_normal, valid):
    """Cosine loss between student and teacher normals."""
    return normal_loss(student_normal, teacher_normal.float(), valid)


KD_LOSS = {"seg": kd_seg_loss, "depth": kd_depth_loss, "normal": kd_normal_loss}
