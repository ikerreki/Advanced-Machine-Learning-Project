"""Frozen DINOv2 ViT-B/14 backbone and the full teacher (backbone + DinoHead), phase 6.

Why DINOv2: it is a self-supervised ViT trained by self-distillation without labels (DINO,
Lecture 3) whose patch features are known to be strong for dense prediction. We use it
as a frozen feature extractor (Transfer Learning lecture, "feature extraction"): no
backbone weight is ever updated, only the small task heads are trained.

Feature recipe (fixed for every task):
  * input: the normalised 288x384 image is resized to 280x378, because the patch size is
    14 and 288 is not divisible by 14 -> a 20 x 27 grid of patches;
  * the patch tokens of the last 4 transformer blocks, each passed through DINOv2's final
    LayerNorm (as DINOv2's own dense-prediction probes do), are concatenated along channels
    and reshaped to a grid: (B, 4 * 768, 20, 27). The CLS token is dropped.
DINOv2 uses the ImageNet mean/std normalisation, which is what src/data.py already applies.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .heads import DinoHead

DINO_NAME = "facebook/dinov2-base"   # ViT-B/14, about 86M parameters
DINO_INPUT = (280, 378)              # largest multiple of 14 not above 288 x 384
PATCH = 14
GRID = (DINO_INPUT[0] // PATCH, DINO_INPUT[1] // PATCH)   # (20, 27)
N_LAYERS = 4                         # how many of the last blocks are concatenated


class DinoBackbone(nn.Module):
    """Frozen DINOv2. forward: normalised images (B, 3, H, W) -> features (B, 4*C, 20, 27)."""

    def __init__(self, model=None, name=DINO_NAME):
        super().__init__()
        if model is None:  # tests pass a small random model instead of downloading the real one
            from transformers import AutoModel
            model = AutoModel.from_pretrained(name)
        self.vit = model
        self.vit.eval()
        for p in self.vit.parameters():
            p.requires_grad_(False)
        self.out_channels = N_LAYERS * self.vit.config.hidden_size

    def train(self, mode=True):
        # The backbone stays in eval mode even when the surrounding model is trained.
        super().train(mode)
        self.vit.eval()
        return self

    @torch.no_grad()
    def forward(self, x):
        x = F.interpolate(x, size=DINO_INPUT, mode="bilinear", align_corners=False, antialias=True)
        out = self.vit(pixel_values=x, output_hidden_states=True)
        # hidden_states: (embeddings, block 1, ..., block 12), each (B, 1 + 20*27, C)
        layers = [self.vit.layernorm(h)[:, 1:] for h in out.hidden_states[-N_LAYERS:]]  # drop CLS
        tokens = torch.cat(layers, dim=-1)                                # (B, 540, 4C)
        b, n, c = tokens.shape
        assert n == GRID[0] * GRID[1], f"expected {GRID[0] * GRID[1]} patches, got {n}"
        # tokens are in row-major patch order (row by row, left to right)
        return tokens.transpose(1, 2).reshape(b, c, GRID[0], GRID[1])    # (B, 4C, 20, 27)


class DinoTeacher(nn.Module):
    """Backbone + one DinoHead per task, used on raw images (latency, figures, GradCAM).
    Training never uses it: heads are trained on cached features (src/train_teacher.py)."""

    def __init__(self, tasks, backbone=None):
        super().__init__()
        self.tasks = tuple(tasks)
        self.backbone = backbone or DinoBackbone()
        self.heads = nn.ModuleDict({t: DinoHead(t, self.backbone.out_channels) for t in self.tasks})

    def forward(self, x):
        feats = self.backbone(x)
        return {t: head(feats, out_size=x.shape[-2:]) for t, head in self.heads.items()}
