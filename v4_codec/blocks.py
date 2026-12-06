"""Local sequence mixers, waveform refiners and inverse STFT heads."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import SAMPLE_RATE


class LocalBlock(nn.Module):
    """Pre-norm local token mixer plus a gated feed-forward residual branch."""

    def __init__(self, dim: int, hidden_dim: int, kernel_size: int = 5):
        super().__init__()
        if kernel_size % 2 != 1:
            raise ValueError("kernel_size must be odd")
        self.token_norm = nn.RMSNorm(dim)
        self.in_proj = nn.Linear(dim, 2 * dim, bias=False)
        self.depthwise = nn.Conv1d(
            dim,
            dim,
            kernel_size,
            padding=kernel_size // 2,
            groups=dim,
            bias=False,
        )
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.ffn_norm = nn.RMSNorm(dim)
        self.ffn_up = nn.Linear(dim, 2 * hidden_dim, bias=False)
        self.ffn_down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        gate, value = self.in_proj(self.token_norm(x)).chunk(2, dim=-1)
        mixed = self.depthwise(value.transpose(1, 2)).transpose(1, 2)
        x = x + self.out_proj(F.silu(gate) * mixed)
        gate, value = self.ffn_up(self.ffn_norm(x)).chunk(2, dim=-1)
        x = x + self.ffn_down(F.silu(gate) * value)
        if mask is not None:
            x = x * mask.unsqueeze(-1).to(dtype=x.dtype)
        return x


class ScaledISTFTHead(nn.Module):
    """Per-bin log-scaled Cartesian STFT head with COLA-exact 500 Hz iSTFT."""

    def __init__(self, in_dim: int, n_fft: int = 128, hop_length: int = 32):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.bins = n_fft // 2 + 1
        self.head = nn.Linear(in_dim, n_fft + 2)
        nn.init.normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)
        self.log_bin_scale = nn.Parameter(torch.linspace(0.0, -2.5, self.bins).view(1, self.bins, 1))
        self.register_buffer("window", torch.hann_window(n_fft))

    def forward(self, x: torch.Tensor, target_samples: int) -> torch.Tensor:
        ri = self.head(x).transpose(1, 2)
        re, im = ri.chunk(2, dim=1)
        scale = torch.exp(self.log_bin_scale.clamp(-8.0, 4.0))
        spec = torch.complex((re * scale).float(), (im * scale).float())
        # Pad one right frame so center=True covers the full target sample grid.
        return torch.istft(
            F.pad(spec, (0, 1)),
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.window,
            center=True,
            length=target_samples,
        )


class Snake1d(nn.Module):
    """Learnable periodic activation x + (1/a) * sin^2(a * x) for harmonic synthesis."""

    def __init__(self, channels: int, init_alpha: float = 2.0):
        super().__init__()
        self.alpha = nn.Parameter(torch.full((1, channels, 1), init_alpha))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.alpha.clamp_min(0.1)
        return x + (torch.sin(a * x).square() / a)


class DilatedContextBlock(nn.Module):
    """Zero-init dilated depthwise-separable 500 Hz block spanning multiple 100 ms tokens."""

    def __init__(self, dim: int, hidden_dim: int, kernel_size: int = 7, dilation: int = 2):
        super().__init__()
        self.norm = nn.RMSNorm(dim)
        self.in_proj = nn.Linear(dim, 2 * hidden_dim, bias=False)
        pad = (kernel_size // 2) * dilation
        self.dw = nn.Conv1d(
            hidden_dim,
            hidden_dim,
            kernel_size,
            padding=pad,
            dilation=dilation,
            groups=hidden_dim,
            bias=False,
        )
        self.out_proj = nn.Linear(hidden_dim, dim, bias=False)
        nn.init.zeros_(self.out_proj.weight)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        gate, val = self.in_proj(self.norm(x)).chunk(2, dim=-1)
        mixed = self.dw(val.transpose(1, 2)).transpose(1, 2)
        out = x + self.out_proj(F.silu(gate) * mixed)
        if mask is not None:
            out = out * mask.unsqueeze(-1).to(dtype=out.dtype)
        return out


class HarmonicISTFT512Head(nn.Module):
    """Zero-phase 250 Hz (hop=64), n_fft=512 (31.25 Hz bin spacing) Polar+Cartesian harmonic iSTFT head."""

    def __init__(self, in_dim: int, n_fft: int = 512, hop_length: int = 64):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.bins = n_fft // 2 + 1
        self.norm = nn.RMSNorm(in_dim)
        self.head_ri = nn.Linear(in_dim, 2 * self.bins)
        self.head_mag = nn.Linear(in_dim, self.bins)
        nn.init.zeros_(self.head_ri.weight)
        nn.init.zeros_(self.head_ri.bias)
        nn.init.normal_(self.head_mag.weight, std=0.01)
        nn.init.constant_(self.head_mag.bias, -1.5)
        self.register_buffer("window", torch.hann_window(n_fft))

    def forward(self, x_500hz: torch.Tensor, target_samples: int) -> torch.Tensor:
        # Zero-phase symmetric [0.25, 0.5, 0.25] downsample centered at exact sample 64*k
        x_pad = F.pad(x_500hz.transpose(1, 2), (1, 1), mode="replicate").transpose(1, 2)
        x_250 = 0.25 * x_pad[:, 0:-2:2] + 0.50 * x_pad[:, 1:-1:2] + 0.25 * x_pad[:, 2::2]
        h = self.norm(x_250)
        re, im = self.head_ri(h).transpose(1, 2).chunk(2, dim=1)
        mag_gain = torch.exp(self.head_mag(h).transpose(1, 2).clamp(-6.0, 3.0))
        spec = torch.complex((re * mag_gain).float(), (im * mag_gain).float())
        return torch.istft(
            F.pad(spec, (0, 1)),
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.window,
            center=True,
            length=target_samples,
        )


class HarmonicWaveformRefiner(nn.Module):
    """High-pass 16 kHz Snake-activated harmonic exciter conditioned on 500 Hz features via FiLM."""

    def __init__(self, feat_dim: int = 128, channels: int = 16):
        super().__init__()
        self.in_conv = nn.Conv1d(1, channels, kernel_size=7, padding=3)
        self.film_proj = nn.Linear(feat_dim, 2 * channels)
        nn.init.normal_(self.film_proj.weight, std=0.02)
        nn.init.zeros_(self.film_proj.bias)
        self.blocks = nn.ModuleList()
        self.snakes = nn.ModuleList()
        for dilation in (1, 3, 9, 27):
            self.snakes.append(Snake1d(channels))
            self.blocks.append(
                nn.Sequential(
                    nn.Conv1d(
                        channels,
                        channels,
                        kernel_size=7,
                        padding=3 * dilation,
                        dilation=dilation,
                        groups=channels,
                    ),
                    nn.Conv1d(channels, channels, kernel_size=1),
                )
            )
        self.out_snake = Snake1d(channels)
        self.out_conv = nn.Conv1d(channels, 1, kernel_size=7, padding=3)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, waveform: torch.Tensor, x_500hz: torch.Tensor) -> torch.Tensor:
        h = self.in_conv(waveform.unsqueeze(1))
        film = self.film_proj(x_500hz).transpose(1, 2)
        film_16k = F.interpolate(film, size=waveform.shape[-1], mode="linear", align_corners=False)
        gamma, beta = film_16k.chunk(2, dim=1)
        h = h * (1.0 + 0.5 * torch.tanh(gamma)) + 0.5 * beta
        for snake, block in zip(self.snakes, self.blocks):
            h = h + block(snake(h))
        raw_delta = self.out_conv(self.out_snake(h))
        low_drift = F.avg_pool1d(raw_delta, kernel_size=15, stride=1, padding=7, count_include_pad=False)
        return waveform + (raw_delta - low_drift)[:, 0]


class MultiScaleUpsampleMix(nn.Module):
    """Cross-token 500 Hz multi-scale conv mixer + aperiodic carrier/training jitter.

    Smooths 10 Hz token boundary seams across 14 ms / 30 ms / 114 ms spans and supplies
    non-50-periodic phase reference so upper-band harmonics do not collapse to a 10 Hz loop.
    """

    def __init__(self, channels: int, hidden: int = 64):
        super().__init__()
        self.channels = channels
        self.norm = nn.RMSNorm(channels)
        self.proj_in = nn.Conv1d(channels + 4, hidden, kernel_size=1, bias=False)
        self.dw_short = nn.Conv1d(hidden, hidden, kernel_size=7, padding=3, groups=hidden)
        self.dw_mid = nn.Conv1d(hidden, hidden, kernel_size=15, padding=7, groups=hidden)
        self.dw_wide = nn.Conv1d(hidden, hidden, kernel_size=15, dilation=4, padding=28, groups=hidden)
        self.proj_out = nn.Conv1d(3 * hidden, channels, kernel_size=1, bias=True)
        nn.init.normal_(self.proj_out.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.proj_out.bias)

    def forward(
        self,
        x: torch.Tensor,
        mask_500hz: torch.Tensor | None = None,
        feature_jitter_std: float = 0.0,
    ) -> torch.Tensor:
        batch, steps, _ = x.shape
        device, dtype = x.device, x.dtype
        normed = self.norm(x)
        if self.training and feature_jitter_std > 0.0:
            normed = normed + feature_jitter_std * torch.randn_like(normed)
        # Incommensurate periods modulo 50 frames (10 Hz) prevent repeating 100 ms phase locks.
        t = torch.arange(steps, device=device, dtype=dtype).unsqueeze(0).expand(batch, -1)
        if self.training:
            phi1 = 2.0 * math.pi * torch.rand(batch, 1, device=device, dtype=dtype)
            phi2 = 2.0 * math.pi * torch.rand(batch, 1, device=device, dtype=dtype)
        else:
            phi1 = 0.0
            phi2 = 0.0
        w1 = (2.0 * math.pi / 37.3) * t + phi1
        w2 = (2.0 * math.pi / 61.7) * t + phi2
        carriers = torch.stack([torch.sin(w1), torch.cos(w1), torch.sin(w2), torch.cos(w2)], dim=-1)
        feat = torch.cat([normed, carriers], dim=-1).transpose(1, 2)
        h = F.silu(self.proj_in(feat))
        ms = F.silu(torch.cat([self.dw_short(h), self.dw_mid(h), self.dw_wide(h)], dim=1))
        delta = self.proj_out(ms).transpose(1, 2)
        if mask_500hz is not None:
            m = mask_500hz.unsqueeze(-1).to(dtype=dtype)
            delta = delta * m
            return (x + delta) * m
        return x + delta


def _make_band_mask(
    n_fft: int,
    lo_hz: float,
    hi_hz: float,
    *,
    sample_rate: int = SAMPLE_RATE,
    trans_hz: float = 350.0,
) -> torch.Tensor:
    bins = n_fft // 2 + 1
    freqs = torch.linspace(0.0, sample_rate / 2.0, bins)
    mask = torch.ones(bins, dtype=torch.float32)
    if lo_hz > 0.0:
        t_lo = ((freqs - (lo_hz - 0.5 * trans_hz)) / max(1e-3, trans_hz)).clamp(0.0, 1.0)
        mask = mask * 0.5 * (1.0 - torch.cos(torch.pi * t_lo))
    if hi_hz < sample_rate / 2.0:
        t_hi = ((freqs - (hi_hz - 0.5 * trans_hz)) / max(1e-3, trans_hz)).clamp(0.0, 1.0)
        mask = mask * 0.5 * (1.0 + torch.cos(torch.pi * t_hi))
    return mask.view(1, bins, 1)


class BandLimitedISTFTHead(ScaledISTFTHead):
    """ScaledISTFTHead constrained smoothly to [lo_hz, hi_hz]."""

    def __init__(self, in_dim: int, n_fft: int, hop_length: int, lo_hz: float, hi_hz: float):
        super().__init__(in_dim, n_fft=n_fft, hop_length=hop_length)
        self.register_buffer("band_mask", _make_band_mask(n_fft, lo_hz, hi_hz))

    def forward(self, x: torch.Tensor, target_samples: int) -> torch.Tensor:
        ri = self.head(x).transpose(1, 2)
        re, im = ri.chunk(2, dim=1)
        scale = torch.exp(self.log_bin_scale.clamp(-8.0, 4.0)) * self.band_mask
        spec = torch.complex((re * scale).float(), (im * scale).float())
        return torch.istft(
            F.pad(spec, (0, 1)),
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.window,
            center=True,
            length=target_samples,
        )


class WaveHarmonicExciter(nn.Module):
    """Spectrally whitened F0-locked 2-8 kHz harmonic basis extracted from 0-2.2 kHz wave."""

    def __init__(self, in_dim: int, n_fft: int = 512, hop_length: int = 64, lo_hz: float = 2000.0):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.bins = n_fft // 2 + 1
        self.norm = nn.RMSNorm(in_dim)
        self.exc_conv = nn.Sequential(
            nn.Conv1d(6, 4, kernel_size=5, padding=2),
            nn.SiLU(),
            nn.Conv1d(4, 2, kernel_size=3, padding=1),
        )
        self.mod_ri = nn.Linear(in_dim, 4 * self.bins)
        nn.init.normal_(self.mod_ri.weight, std=0.02)
        nn.init.zeros_(self.mod_ri.bias)
        self.mod_gain = nn.Linear(in_dim, self.bins)
        nn.init.normal_(self.mod_gain.weight, std=0.01)
        nn.init.constant_(self.mod_gain.bias, -2.0)
        self.register_buffer("window", torch.hann_window(n_fft))
        self.register_buffer("band_mask", _make_band_mask(n_fft, lo_hz=lo_hz, hi_hz=float(SAMPLE_RATE // 2)))

    def forward(self, coarse_wave: torch.Tensor, x_500hz: torch.Tensor, target_samples: int) -> torch.Tensor:
        batch, s = coarse_wave.shape
        x_pad = F.pad(x_500hz.transpose(1, 2), (1, 1), mode="replicate").transpose(1, 2)
        x_250 = 0.25 * x_pad[:, 0:-2:2] + 0.50 * x_pad[:, 1:-1:2] + 0.25 * x_pad[:, 2::2]
        t_250 = x_250.shape[1]

        w = coarse_wave.detach().float()
        w_pad = F.pad(w.unsqueeze(1), (64, 64))
        local_rms = F.avg_pool1d(w_pad.square(), 129, stride=1).clamp_min(1e-8).sqrt()
        peak_rms = local_rms.amax(dim=-1, keepdim=True).clamp_min(1e-5)
        u = (w.unsqueeze(1) / (local_rms + 0.03 * peak_rms)).clamp(-4.0, 4.0)
        u_diff = F.pad(u[:, :, 1:] - u[:, :, :-1], (1, 0))
        harm_feats = torch.cat(
            [
                F.leaky_relu(u, 0.05),
                torch.tanh(2.5 * u),
                torch.sin(6.0 * u),
                torch.cos(11.0 * u) - 1.0,
                torch.sin(15.0 * u),
                torch.tanh(4.0 * F.relu(-u_diff)),
            ],
            dim=1,
        )
        exc_waves = self.exc_conv(harm_feats)
        win = self.window.to(device=w.device, dtype=torch.float32)
        exc_spec = torch.stft(
            exc_waves.float().reshape(batch * 2, s),
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=win,
            center=True,
            return_complex=True,
        )
        exc_spec = exc_spec[:, :, :t_250].reshape(batch, 2, self.bins, t_250)
        exc_pow = exc_spec.abs().square()
        b_e, c_e, f_e, t_e = exc_pow.shape
        smooth_pow = F.avg_pool2d(
            exc_pow.reshape(b_e * c_e, 1, f_e, t_e),
            kernel_size=(25, 1),
            stride=(1, 1),
            padding=(12, 0),
        ).reshape(b_e, c_e, f_e, t_e)
        exc_spec = exc_spec / (smooth_pow.clamp_min(1e-6).sqrt() + 1e-3)

        h = self.norm(x_250)
        re0, im0, re1, im1 = self.mod_ri(h).transpose(1, 2).chunk(4, dim=1)
        gain = torch.exp(self.mod_gain(h).transpose(1, 2).clamp(-8.0, 3.0)) * self.band_mask
        m0 = torch.complex((re0 * gain).float(), (im0 * gain).float())
        m1 = torch.complex((re1 * gain).float(), (im1 * gain).float())
        out_spec = m0 * exc_spec[:, 0] + m1 * exc_spec[:, 1]
        return torch.istft(
            F.pad(out_spec, (0, 1)),
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=win,
            center=True,
            length=target_samples,
        )
