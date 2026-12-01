"""Soft parameter sharing with cross-stitch units (Misra et al., 2016), phase 5.

Each task has its own ResNet18 and FPN head. After each of the 4 ResNet stages, a
cross-stitch unit replaces every task's feature map by a learned mix of all tasks'
maps: x_i' = sum_j alpha_ij * x_j (one 3x3 scalar matrix per stage).
alpha starts near the identity (0.9 diagonal, 0.05 elsewhere) so the networks
start almost independent and learn how much to borrow from each other.
Parameters: about 3x one ResNet18.
"""
import torch
import torch.nn as nn

from .encoder import ResNet18Encoder
from .heads import FPNHead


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
