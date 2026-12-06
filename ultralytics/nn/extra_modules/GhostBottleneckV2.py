"""GhostNetV2 bottleneck adapted for RT-DETR YAML (SE disabled).
Source: Huawei Noah Efficient-AI-Backbones/ghostnetv2_pytorch/model/ghostnetv2_torch.py
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ['GhostBottleneckV2']


def _conv_bn(c1, c2, k, s=1, p=0, groups=1):
    return nn.Sequential(nn.Conv2d(c1, c2, k, s, p, groups=groups, bias=False),
                         nn.BatchNorm2d(c2))


class _GhostModuleV2(nn.Module):
    def __init__(self, c1, c2, relu=True, attention=False):
        super().__init__()
        self.oup = c2
        hidden = math.ceil(c2 / 2)
        self.primary_conv = nn.Sequential(_conv_bn(c1, hidden, 1),
                                          nn.ReLU(inplace=True) if relu else nn.Identity())
        self.cheap_operation = nn.Sequential(_conv_bn(hidden, hidden, 3, p=1, groups=hidden),
                                             nn.ReLU(inplace=True) if relu else nn.Identity())
        self.attention = attention
        if attention:
            self.short_conv = nn.Sequential(
                _conv_bn(c1, c2, 1),
                _conv_bn(c2, c2, (1, 5), p=(0, 2), groups=c2),
                _conv_bn(c2, c2, (5, 1), p=(2, 0), groups=c2))

    def forward(self, x):
        x1 = self.primary_conv(x)
        out = torch.cat((x1, self.cheap_operation(x1)), dim=1)[:, :self.oup]
        if self.attention:
            gate = self.short_conv(F.avg_pool2d(x, 2, 2)).sigmoid()
            out = out * F.interpolate(gate, size=out.shape[-2:], mode='nearest')
        return out


class GhostBottleneckV2(nn.Module):
    """Args: c1, c2, depthwise kernel, stride, expansion.

    Uses the official attention-enabled variant (layer_id > 1), without SE.
    """
    def __init__(self, c1, c2, k=3, s=2, expansion=2.0):
        super().__init__()
        if s not in (1, 2) or k < 1 or k % 2 == 0 or expansion <= 0:
            raise ValueError('Invalid GhostBottleneckV2 stride, kernel or expansion')
        hidden = max(4, int(c1 * expansion + 2) // 4 * 4)
        if hidden < 0.9 * c1 * expansion:
            hidden += 4
        self.ghost1 = _GhostModuleV2(c1, hidden, attention=True)
        self.down = _conv_bn(hidden, hidden, k, s, k // 2, hidden) if s > 1 else nn.Identity()
        self.ghost2 = _GhostModuleV2(hidden, c2, relu=False)
        self.shortcut = nn.Identity() if c1 == c2 and s == 1 else nn.Sequential(
            _conv_bn(c1, c1, k, s, k // 2, c1), _conv_bn(c1, c2, 1))

    def forward(self, x):
        return self.ghost2(self.down(self.ghost1(x))) + self.shortcut(x)
