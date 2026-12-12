"""Evaluation metrics for the three NYUv2 tasks, plus delta_m.

Every metric only looks at valid pixels (the per-task masks built in data.py).
Metrics are accumulated over a whole split and computed once at the end, so a
big image and a small image weigh by their number of pixels, and mIoU comes
from one confusion matrix (not an average of per-image mIoUs).

Shapes used below: B batch, C classes, H x W pixels. Masks are bool (B, H, W).
"""
import math

import torch

# Which direction is "better" for each metric. Used by delta_m.
HIGHER_IS_BETTER = {
    "miou": True, "pixel_acc": True,
    "abs_err": False, "abs_rel": False, "rmse": False, "delta1": True,
    "mean_angle": False, "median_angle": False,
    "within_11.25": True, "within_22.5": True, "within_30": True,
}

# One headline metric per task, used for checkpoint selection and the default delta_m.
MAIN_METRIC = {"seg": "miou", "depth": "abs_rel", "normal": "mean_angle"}


class SegMeter:
    """Confusion matrix over a split -> mIoU and pixel accuracy."""

    def __init__(self, num_classes: int):
        self.num_classes = num_classes
        self.conf = torch.zeros(num_classes, num_classes, dtype=torch.long)  # rows: gt, cols: pred

    @torch.no_grad()
    def update(self, logits_or_pred, target, valid):
        # logits (B, C, H, W) or already predicted labels (B, H, W)
        pred = logits_or_pred.argmax(1) if logits_or_pred.dim() == 4 else logits_or_pred
        gt = target[valid].long().cpu()
        pr = pred[valid].long().cpu()
        idx = gt * self.num_classes + pr
        self.conf += torch.bincount(idx, minlength=self.num_classes ** 2).view(self.num_classes, self.num_classes)

    def compute(self) -> dict:
        conf = self.conf.double()
        tp = conf.diag()
        union = conf.sum(0) + conf.sum(1) - tp
        present = union > 0  # classes that never appear (in gt or pred) do not count
        iou = torch.where(present, tp / union.clamp(min=1), torch.zeros_like(tp))
        total = conf.sum()
        return {
            "miou": float(iou[present].mean()) if present.any() else 0.0,
            "pixel_acc": float(tp.sum() / total) if total > 0 else 0.0,
            "iou_per_class": [float(v) for v in iou],
        }


class DepthMeter:
    """Pixel-pooled depth errors over a split (depth in metres)."""

    def __init__(self):
        self.n = 0
        self.abs_sum = 0.0
        self.rel_sum = 0.0
        self.sq_sum = 0.0
        self.delta1_count = 0

    @torch.no_grad()
    def update(self, pred, target, valid):
        # pred, target (B, 1, H, W) or (B, H, W); valid (B, H, W)
        if pred.dim() == 4:
            pred = pred[:, 0]
        if target.dim() == 4:
            target = target[:, 0]
        p = pred[valid].double()
        t = target[valid].double()
        if t.numel() == 0:
            return
        err = (p - t).abs()
        self.n += t.numel()
        self.abs_sum += float(err.sum())
        self.rel_sum += float((err / t).sum())
        self.sq_sum += float((err ** 2).sum())
        ratio = torch.maximum(p / t, t / p.clamp(min=1e-6))
        self.delta1_count += int((ratio < 1.25).sum())

    def compute(self) -> dict:
        n = max(self.n, 1)
        return {
            "abs_err": self.abs_sum / n,
            "abs_rel": self.rel_sum / n,
            "rmse": math.sqrt(self.sq_sum / n),
            "delta1": self.delta1_count / n,
        }


class NormalMeter:
    """Angular error between predicted and true normals, in degrees.

    The median needs all errors; storing ~70M floats for the test set is wasteful, so
    we keep a histogram with 0.01 degree bins. The median is exact to 0.01 degrees.
    """

    BIN = 0.01

    def __init__(self):
        self.n_bins = int(round(180 / self.BIN))
        self.hist = torch.zeros(self.n_bins, dtype=torch.long)
        self.sum = 0.0
        self.n = 0

    @torch.no_grad()
    def update(self, pred, target, valid):
        # pred, target (B, 3, H, W); valid (B, H, W). pred need not be unit length.
        p = torch.nn.functional.normalize(pred.double(), dim=1)
        t = torch.nn.functional.normalize(target.double(), dim=1)
        cos = (p * t).sum(1).clamp(-1, 1)  # (B, H, W)
        ang = torch.rad2deg(torch.acos(cos))[valid].cpu()
        if ang.numel() == 0:
            return
        self.sum += float(ang.sum())
        self.n += ang.numel()
        bins = (ang / self.BIN).long().clamp(0, self.n_bins - 1)
        self.hist += torch.bincount(bins, minlength=self.n_bins)

    def compute(self) -> dict:
        n = max(self.n, 1)
        cdf = self.hist.cumsum(0)
        median_bin = int(torch.searchsorted(cdf, torch.tensor(math.ceil(n / 2))))
        within = lambda deg: float(self.hist[: int(round(deg / self.BIN))].sum()) / n
        return {
            "mean_angle": self.sum / n,
            "median_angle": (median_bin + 0.5) * self.BIN,
            "within_11.25": within(11.25),
            "within_22.5": within(22.5),
            "within_30": within(30.0),
        }


def relative_change(value: float, baseline: float, metric: str) -> float:
    """Signed relative change in %, positive = better than the baseline."""
    sign = 1.0 if HIGHER_IS_BETTER[metric] else -1.0
    return sign * (value - baseline) / abs(baseline) * 100.0


def delta_m(results: dict, baseline: dict, metrics: dict = None) -> dict:
    """Multi-task performance change versus the single-task baselines.

    results / baseline: {task: {metric: value}}.
    metrics: {task: [metric names]} to include; default is MAIN_METRIC per task.
    Returns the per-task average change and the overall average ("delta_m"),
    all in %, positive meaning better than the baseline.
    """
    if metrics is None:
        metrics = {task: [MAIN_METRIC[task]] for task in results if task in baseline}
    per_task = {}
    for task, names in metrics.items():
        changes = [relative_change(results[task][m], baseline[task][m], m) for m in names]
        per_task[task] = sum(changes) / len(changes)
    out = {f"delta_{task}": v for task, v in per_task.items()}
    out["delta_m"] = sum(per_task.values()) / len(per_task) if per_task else 0.0
    return out
