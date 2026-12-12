"""ResNet18 encoder (ImageNet weights, fully trainable) returning 4 feature maps.

We keep strides 4, 8, 16, 32 so the FPN-style head can recover fine detail.
The stem and the four stages are exposed separately because the cross-stitch
model (mtl_soft.py) needs to mix features between stages.
"""
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

STAGE_CHANNELS = (64, 128, 256, 512)  # channels at strides 4, 8, 16, 32


class ResNet18Encoder(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)  # stride 4
        self.stages = nn.ModuleList([net.layer1, net.layer2, net.layer3, net.layer4])
        self.channels = STAGE_CHANNELS

    def forward(self, x):
        # x (B, 3, H, W) -> [(B, 64, H/4, W/4), (B, 128, H/8, ...), (B, 256, H/16, ...), (B, 512, H/32, ...)]
        feats = []
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)
            feats.append(x)
        return feats
