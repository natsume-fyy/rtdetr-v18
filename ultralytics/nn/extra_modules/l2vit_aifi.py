"""AIFI adapter inspired by L2ViT's enhanced LGABlock (not the full L2ViT).

Source: https://github.com/ChuanyangZheng/L2ViT/blob/master/object_detection/mmdet/models/backbones/l2vit.py
Uses CPE, ReLU linear attention with learned temperature and denominator
floor, and LCM. Adaptations: BCHW interface, FP32 attention accumulation,
channel LayerNorm instead of LCM BatchNorm for small detection batches.
"""
import torch
from torch import nn
from torch.nn import functional as F

__all__ = ('AIFI_L2ViT',)


class _ChannelNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()


class AIFI_L2ViT(nn.Module):
    """Enhanced linear global encoder; args: channels, FFN width, heads, LCM kernel, dropout."""

    def __init__(self, c1, cm=1024, num_heads=8, kernel_size=7, dropout=0.0):
        super().__init__()
        if c1 <= 0 or num_heads <= 0 or c1 % num_heads:
            raise ValueError('c1 must be positive and divisible by num_heads')
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError('LCM kernel must be a positive odd integer')
        self.heads = num_heads
        self.head_dim = c1 // num_heads
        self.cpe = nn.Conv2d(c1, c1, 3, padding=1, groups=c1)
        self.norm1 = _ChannelNorm(c1)
        self.norm2 = _ChannelNorm(c1)
        self.norm3 = _ChannelNorm(c1)
        self.qkv = nn.Conv2d(c1, c1 * 3, 1)
        self.temperature = nn.Parameter(torch.full((num_heads, 1, 1), self.head_dim ** -0.5))
        self.proj = nn.Conv2d(c1, c1, 1)
        self.lcm = nn.Sequential(
            nn.Conv2d(c1, c1, kernel_size, padding=kernel_size // 2, groups=c1),
            nn.GELU(), _ChannelNorm(c1),
            nn.Conv2d(c1, c1, kernel_size, padding=kernel_size // 2, groups=c1))
        self.ffn = nn.Sequential(nn.Conv2d(c1, cm, 1), nn.GELU(),
                                 nn.Dropout(dropout), nn.Conv2d(cm, c1, 1))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        b, c, h, w = x.shape
        x = x + self.cpe(x)
        qkv = self.qkv(self.norm1(x))
        dtype = qkv.dtype
        # KV-first multiplication avoids allocating an HW x HW attention map.
        with torch.autocast(device_type=x.device.type, enabled=False):
            q, k, v = qkv.float().reshape(b, 3, self.heads, self.head_dim, h * w).permute(1, 0, 2, 4, 3).unbind(0)
            q, k = F.relu(q), F.relu(k)
            denom = (q @ k.sum(-2, keepdim=True).transpose(-1, -2)).clamp_min(100.0)
            kv = (k.transpose(-1, -2) @ v) * self.temperature.float()
            out = ((q @ kv) / denom).transpose(-1, -2).reshape(b, c, h, w)
        x = x + self.drop(self.proj(out.to(dtype)))
        x = x + self.drop(self.lcm(self.norm3(x)))
        return x + self.drop(self.ffn(self.norm2(x)))
