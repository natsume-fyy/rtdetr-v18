"""Orthogonal guided fusion for the three aligned SOEP features."""
import torch
from torch import nn


class OGF(nn.Module):
    """Enhance P2 detail using P4 semantics and a P3-guided spatial gate."""

    def __init__(self, channels):
        super().__init__()
        detail, semantic, middle = channels
        self.detail_proj = nn.Conv2d(detail, detail, 1, bias=False)
        self.semantic_proj = nn.Conv2d(semantic, detail, 1, bias=False)
        self.gate = nn.Conv2d(middle + 2 * detail, 1, 1)
        self.alpha = nn.Parameter(torch.zeros(()))  # Start at the original Concat.

    @staticmethod
    def orthogonal_component(detail, semantic):
        # Accumulate per-pixel channel dot products in FP32 under mixed precision.
        d, s = detail.float(), semantic.float()
        scale = (d * s).sum(1, keepdim=True) / s.square().sum(1, keepdim=True).clamp_min(1e-6)
        return (d - scale * s).to(detail.dtype)

    def forward(self, x):
        detail, semantic, middle = x
        d = self.detail_proj(detail)
        s = self.semantic_proj(semantic)
        complement = self.orthogonal_component(d, s)
        weight = self.gate(torch.cat((middle, complement, s), dim=1)).sigmoid()
        enhanced = detail + self.alpha * weight * complement
        return torch.cat((enhanced, semantic, middle), dim=1)
