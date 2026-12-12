"""Hard parameter sharing: one ResNet18 encoder, one FPN head per task.

With a single task this is exactly the single-task baseline (see single_task.py),
and with a main task plus an auxiliary task it is the distillation student
(see student.py). Using one class for all three keeps them strictly comparable.
"""
import torch.nn as nn

from .encoder import ResNet18Encoder
from .heads import FPNHead


class MultiTaskNet(nn.Module):
    def __init__(self, tasks, pretrained=True):
        super().__init__()
        self.tasks = tuple(tasks)
        self.encoder = ResNet18Encoder(pretrained)
        self.heads = nn.ModuleDict({t: FPNHead(t, self.encoder.channels) for t in self.tasks})

    def shared_parameters(self):
        """Parameters every task uses; the gradient-conflict analysis looks at these."""
        return list(self.encoder.parameters())

    def forward(self, x):
        # x (B, 3, H, W) -> {task: output at (H, W)}
        feats = self.encoder(x)
        return {t: head(feats, x.shape[-2:]) for t, head in self.heads.items()}
