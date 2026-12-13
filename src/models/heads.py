"""Decoder heads. One design (FPNHead) is used by every ResNet-based model in the project,"""
import torch.nn as nn
import torch.nn.functional as F

OUT_CHANNELS = {"seg": 13, "depth": 1, "normal": 3}


def finalize(task, x):
    """Task-specific output activation."""
    if task == "depth":
        return F.softplus(x)              # depth in metres must be positive
    if task == "normal":
        return F.normalize(x, dim=1)      # unit vectors
    return x                              # segmentation: raw logits


def conv_bn_relu(cin, cout, k=3):
    return nn.Sequential(nn.Conv2d(cin, cout, k, padding=k // 2, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class FPNHead(nn.Module):
    """Light FPN decoder: lateral 1x1 convs, top-down upsample-and-add, one 3x3 conv,"""

    def __init__(self, task, in_channels=(64, 128, 256, 512), width=128):
        super().__init__()
        self.task = task
        self.lateral = nn.ModuleList([nn.Conv2d(c, width, 1) for c in in_channels])
        self.smooth = conv_bn_relu(width, width, 3)
        self.out = nn.Conv2d(width, OUT_CHANNELS[task], 1)

    def forward(self, feats, out_size, return_features=False):
        # feats: list of 4 maps from fine (stride 4) to coarse (stride 32)
        x = self.lateral[-1](feats[-1])
        for lat, f in zip(reversed(self.lateral[:-1]), reversed(feats[:-1])):
            x = F.interpolate(x, size=f.shape[-2:], mode="bilinear", align_corners=False) + lat(f)
        h = self.smooth(x)                                     # (B, width, H/4, W/4)
        y = F.interpolate(self.out(h), size=out_size, mode="bilinear", align_corners=False)
        y = finalize(self.task, y)
        return (y, h) if return_features else y


class DinoHead(nn.Module):
    """Teacher head on frozen DINOv2 patch features (B, 4*768, 20, 27):"""

    def __init__(self, task, in_channels=4 * 768, width=256):
        super().__init__()
        self.task = task
        self.reduce = conv_bn_relu(in_channels, width, 1)
        self.refine = conv_bn_relu(width, width, 3)
        self.out = nn.Conv2d(width, OUT_CHANNELS[task], 1)

    def forward(self, feats, out_size=(288, 384), return_logits_only=False, low_res=False):
        x = self.reduce(feats)
        x = F.interpolate(x, scale_factor=4, mode="bilinear", align_corners=False)
        x = self.refine(x)
        y = self.out(x)                       # (B, C, 4*20, 4*27) = (B, C, 80, 108)
        if low_res:
            # 80x108 logits, upsampled later (same result, 14x smaller teacher cache)
            return y
        y = F.interpolate(y, size=out_size, mode="bilinear", align_corners=False)
        return y if return_logits_only else finalize(self.task, y)
