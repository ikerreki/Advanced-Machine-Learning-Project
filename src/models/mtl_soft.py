"""Soft parameter sharing (phase 5): two variants, both with one ResNet18 + FPN head per task."""
import torch
import torch.nn as nn

from .encoder import ResNet18Encoder
from .heads import FPNHead


class SoftSharingNet(nn.Module):
    """One encoder and one head per task, tied together only by sharing_penalty()."""

    def __init__(self, tasks=("seg", "depth", "normal"), pretrained=True):
        super().__init__()
        self.tasks = tuple(tasks)
        self.encoders = nn.ModuleDict({t: ResNet18Encoder(pretrained) for t in self.tasks})
        ch = next(iter(self.encoders.values())).channels
        self.heads = nn.ModuleDict({t: FPNHead(t, ch) for t in self.tasks})

    def forward(self, x):
        # x (B, 3, H, W) -> {task: output at (H, W)}; each task only uses its own encoder
        return {t: self.heads[t](self.encoders[t](x), x.shape[-2:]) for t in self.tasks}

    def sharing_penalty(self):
        """sum over task pairs of ||theta_i - theta_j||^2 over the encoder weights."""
        encs = list(self.encoders.values())
        penalty = torch.zeros((), device=next(self.parameters()).device)
        for i in range(len(encs)):
            for j in range(i + 1, len(encs)):
                for a, b in zip(encs[i].parameters(), encs[j].parameters()):
                    penalty = penalty + (a - b).pow(2).sum()
        return penalty


class CrossStitch(nn.Module):
    def __init__(self, n_tasks, self_weight=0.9):
        super().__init__()
        other = (1.0 - self_weight) / max(n_tasks - 1, 1)
        init = torch.full((n_tasks, n_tasks), other)
        init.fill_diagonal_(self_weight)
        self.alpha = nn.Parameter(init)  # (T, T), row i = weights used to build task i

    def forward(self, xs):
        stacked = torch.stack(xs, 0)                               # (T, B, C, H, W)
        mixed = torch.einsum("ij,jbchw->ibchw", self.alpha, stacked)
        return list(mixed.unbind(0))


class CrossStitchNet(nn.Module):
    def __init__(self, tasks=("seg", "depth", "normal"), pretrained=True):
        super().__init__()
        self.tasks = tuple(tasks)
        self.encoders = nn.ModuleDict({t: ResNet18Encoder(pretrained) for t in self.tasks})
        self.stitches = nn.ModuleList([CrossStitch(len(self.tasks)) for _ in range(4)])
        ch = next(iter(self.encoders.values())).channels
        self.heads = nn.ModuleDict({t: FPNHead(t, ch) for t in self.tasks})

    def alpha_matrices(self):
        return [s.alpha.detach().cpu().tolist() for s in self.stitches]

    def forward(self, x):
        xs = [self.encoders[t].stem(x) for t in self.tasks]
        feats = {t: [] for t in self.tasks}
        for k, stitch in enumerate(self.stitches):
            xs = [self.encoders[t].stages[k](xi) for t, xi in zip(self.tasks, xs)]
            xs = stitch(xs)
            for t, xi in zip(self.tasks, xs):
                feats[t].append(xi)
        return {t: self.heads[t](feats[t], x.shape[-2:]) for t in self.tasks}
