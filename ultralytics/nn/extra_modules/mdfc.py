# MDFC adapted from FMC-DETR:
# https://github.com/bloomingvision/FMC-DETR/blob/main/ultralytics/nn/extra_modules/block.py
# Changes: three-input adapter; float32 FFT; correct singleton-depth Sobel
# padding and freeze Sobel parameters (setting module.requires_grad is ineffective).
import torch
import torch.nn as nn
import numpy as np
from ultralytics.nn.modules.conv import Conv, DWConv

__all__ = ['MDFC']

class SobelConv(nn.Module):
    def __init__(self, channel) -> None:
        super().__init__()
        
        sobel = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]])
        sobel_kernel_y = torch.tensor(sobel, dtype=torch.float32).unsqueeze(0).expand(channel, 1, 1, 3, 3)
        sobel_kernel_x = torch.tensor(sobel.T, dtype=torch.float32).unsqueeze(0).expand(channel, 1, 1, 3, 3)
        
        self.sobel_kernel_x_conv3d = nn.Conv3d(channel, channel, kernel_size=(1, 3, 3), padding=(0, 1, 1), groups=channel, bias=False)
        self.sobel_kernel_y_conv3d = nn.Conv3d(channel, channel, kernel_size=(1, 3, 3), padding=(0, 1, 1), groups=channel, bias=False)
        
        self.sobel_kernel_x_conv3d.weight.data = sobel_kernel_x.clone()
        self.sobel_kernel_y_conv3d.weight.data = sobel_kernel_y.clone()
        
        self.sobel_kernel_x_conv3d.requires_grad_(False)
        self.sobel_kernel_y_conv3d.requires_grad_(False)

    def forward(self, x):
        return (self.sobel_kernel_x_conv3d(x[:, :, None, :, :]) + self.sobel_kernel_y_conv3d(x[:, :, None, :, :]))[:, :, 0]

class Multi_Domain_Refinement(nn.Module):
    def __init__(self, dim) -> None:
        super().__init__()
        self.freq_conv = nn.Conv2d(dim * 2, dim * 2, kernel_size=1, stride=1, padding=0, groups=1)
        self.freq_act = nn.LeakyReLU(0.1, inplace=True)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.conv = nn.Conv2d(dim, dim, kernel_size=1, padding=0, stride=1, bias=True)
        self.sober = SobelConv(dim) 

        self.spa = DWConv(dim, dim, 3, 1)

        self.out_conv = Conv(dim, dim, 1)

    def forward(self, x):
        x_spa = self.spa(x)
        B, C, H, W = x.shape
        x_fft = torch.fft.rfft2(x.float(), norm='backward')
        
        x_cat = torch.cat([x_fft.real, x_fft.imag], dim=1)
        
        freq_out = self.freq_conv(x_cat.to(x.dtype))
        freq_out = self.freq_act(freq_out)
        
        out_real, out_imag = torch.chunk(freq_out, 2, dim=1)
        
        out_complex = torch.complex(out_real.float(), out_imag.float())
        
        x_fca = torch.fft.irfft2(out_complex, s=(H, W), dim=(-2, -1), norm='backward')
        x_fca = torch.abs(x_fca).to(x.dtype) 
        att_sca = torch.sigmoid(self.conv(self.pool(x_fca)))
        out_sober = self.sober(x)
        x_sca = att_sca * out_sober
        out_fused = x_spa + x_fca + x_sca 
        out_fused = self.out_conv(out_fused)
        return x + out_fused

class _MDFCCore(nn.Module):
    def __init__(self, dim, e=0.25):
        super().__init__()
        self.e = e
        self.cv1 = Conv(dim, dim, 1)
        self.cv2 = Conv(dim, dim, 1)
        self.m = Multi_Domain_Refinement(int(dim * self.e))

    def forward(self, x):
        ok_branch, identity = torch.split(self.cv1(x), [int(x.size(1) * self.e), int(x.size(1) * (1 - self.e))], dim=1)
        return self.cv2(torch.cat((self.m(ok_branch), identity), 1))

class MDFC(nn.Module):
    """Concatenate three aligned neck branches, then apply MDFC at the same width."""

    def __init__(self, channels, e=0.25):
        super().__init__()
        dim = sum(channels)
        if len(channels) != 3 or not 0 < e < 1:
            raise ValueError('MDFC needs three inputs and 0 < e < 1')
        if int(dim * e) < 1 or int(dim * e) + int(dim * (1 - e)) != dim:
            raise ValueError('MDFC split sizes must be positive and sum to input channels')
        self.core = _MDFCCore(dim, e)

    def forward(self, inputs):
        if len(inputs) != 3 or any(x.shape[-2:] != inputs[0].shape[-2:] for x in inputs[1:]):
            raise ValueError('MDFC requires three spatially aligned inputs')
        return self.core(torch.cat(inputs, dim=1))
