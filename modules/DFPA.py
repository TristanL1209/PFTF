import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn


class FWM(nn.Sequential):
    def __init__(self, dim):
        super().__init__(
            nn.Conv2d(dim, dim // 4, 1, bias=True),
            nn.BatchNorm2d(dim // 4),
            nn.ReLU(True),
            nn.Conv2d(dim // 4, dim, 1, bias=True),
            nn.Sigmoid(),
        )


class FCA(nn.Module):
    def __init__(self, dim, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.dim = dim
        self.weight = FWM(dim)
        self.project_out = nn.Conv2d(
            dim * 2, dim, kernel_size=1, bias=False
        )
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

    def forward(self, x_fft):
        _, _, h, w = x_fft.shape
        v = rearrange(
            x_fft,
            "b (head c) h w -> b head c (h w)",
            head=self.num_heads,
        )
        q = k = F.normalize(v, dim=-1)
        attention = (
            q @ k.conj().transpose(-2, -1)
        ) * self.temperature
        attention = torch.complex(
            F.softmax(attention.real, dim=-1),
            F.softmax(attention.imag, dim=-1),
        )
        attention_spectrum = rearrange(
            attention @ v,
            "b head c (h w) -> b (head c) h w",
            head=self.num_heads,
            h=h,
            w=w,
        )
        fwm_weight = self.weight(x_fft.real)
        fwm_spectrum = fwm_weight * x_fft
        spectra = torch.stack((attention_spectrum, fwm_spectrum), dim=1)
        spatial = torch.abs(torch.fft.ifft2(spectra, dim=(-2, -1)))
        out = self.project_out(torch.cat((spatial[:, 0], spatial[:, 1]), 1))
        return out + x_fft


class DFPA(nn.Module):
    def __init__(self, in_channels, patch_size, num_heads, init_cutoff):
        super().__init__()
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.cutoff = nn.Parameter(torch.ones(1) * init_cutoff)
        self.band_weights = nn.Parameter(torch.ones(3, in_channels))
        self.low_fa = FCA(in_channels, num_heads=num_heads)
        self.mid_fa = FCA(in_channels, num_heads=num_heads)
        self.high_fa = FCA(in_channels, num_heads=num_heads)
        self.register_buffer("_distance_cache", torch.empty(0), persistent=False)
        self._distance_hw = None

    def forward(self, x):
        _, _, H, W = x.shape
        fft_tensor = torch.fft.fftshift(
            torch.fft.fft2(x), dim=(-2, -1)
        )
        max_radius = np.sqrt((H // 2) ** 2 + (W // 2) ** 2)
        low_cutoff = max_radius * self.cutoff
        high_cutoff = max_radius * (1 - self.cutoff)
        distance = self._get_distance_matrix(H, W, x.device)
        low_mask = (distance <= low_cutoff).float()
        mid_mask = (
            (distance > low_cutoff) & (distance < high_cutoff)
        ).float()
        high_mask = (distance >= high_cutoff).float()
        masks = torch.stack((low_mask, mid_mask, high_mask), dim=0)
        band_fft = fft_tensor.unsqueeze(1) * masks[None, :, None, :, :]
        low_fft, mid_fft, high_fft = band_fft.unbind(dim=1)
        low_fft = self.low_fa(low_fft)
        mid_fft = self.mid_fa(mid_fft)
        high_fft = self.high_fa(high_fft)
        low_shifted = torch.fft.ifftshift(low_fft, dim=(-2, -1))
        mid_shifted = torch.fft.ifftshift(mid_fft, dim=(-2, -1))
        high_shifted = torch.fft.ifftshift(high_fft, dim=(-2, -1))
        bands = torch.stack(
            (low_shifted, mid_shifted, high_shifted), dim=1
        )
        bands_spatial = torch.fft.ifft2(bands, dim=(-2, -1)).real
        weights = torch.softmax(self.band_weights, dim=0).unsqueeze(2).unsqueeze(3)
        output = [
            weights[0] * bands_spatial[:, 0],
            weights[1] * bands_spatial[:, 1],
            weights[2] * bands_spatial[:, 2],
        ]
        return torch.cat(output, dim=1)

    def _distance_matrix(self, H, W, device):
        y = torch.arange(-H // 2, H // 2, device=device).float()
        x = torch.arange(-W // 2, W // 2, device=device).float()
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        return torch.sqrt(xx ** 2 + yy ** 2)

    def _get_distance_matrix(self, H, W, device):
        cache_is_valid = (
            self._distance_hw == (H, W)
            and self._distance_cache.numel() != 0
            and self._distance_cache.device == device
        )
        if not cache_is_valid:
            with torch.no_grad():
                self._distance_cache = self._distance_matrix(H, W, device)
            self._distance_hw = (H, W)
        return self._distance_cache
