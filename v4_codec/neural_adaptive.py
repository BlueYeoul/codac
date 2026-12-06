"""Variable-rate speech encoder, latent span router, implicit duration model and decoders."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from . import active_boundary
from .adaptive import AdaptivePacket, ContinuousAdaptivePacket, ImplicitContinuousPacket
from .blocks import (
    BandLimitedISTFTHead,
    DilatedContextBlock,
    HarmonicISTFT512Head,
    HarmonicWaveformRefiner,
    LocalBlock,
    MultiScaleUpsampleMix,
    ScaledISTFTHead,
    WaveHarmonicExciter,
)
from .model import SAMPLE_RATE

NEURAL_ADAPTIVE_KIND = "neural_adaptive_v4"
HOP_SAMPLES = 320  # 20 ms at 16 kHz (50 Hz base grid)


def _mel_filterbank_50hz(n_fft: int = 512, n_mels: int = 40, unit_sum: bool = False) -> torch.Tensor:
    from torchaudio.functional import melscale_fbanks

    fb = melscale_fbanks(
        n_freqs=n_fft // 2 + 1,
        f_min=40.0,
        f_max=SAMPLE_RATE / 2.0,
        n_mels=n_mels,
        sample_rate=SAMPLE_RATE,
        norm=None if unit_sum else "slaney",
        mel_scale="slaney",
    ).T.contiguous()  # [n_mels, n_freqs]
    if unit_sum:
        fb = fb / fb.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return fb


@torch.no_grad()
def extract_pitch_batched(
    waveform: torch.Tensor,
    hop_length: int = 160,
    win_length: int = 640,
    target_frames: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fast vectorized FFT autocorrelation F0 (Hz), periodicity confidence [0,1], and voiced mask.

    Matches the lag range of `eval_periodicity.periodic_frames` (lags 24..201 -> ~80..640 Hz).
    """
    if waveform.ndim == 3 and waveform.shape[1] == 1:
        waveform = waveform[:, 0]
    x = waveform.float()
    batch, samples = x.shape
    pad = win_length // 2
    x_pad = F.pad(x, (pad, pad + hop_length))
    frames = x_pad.unfold(-1, win_length, hop_length)  # [B, T_raw, W]
    if target_frames is not None:
        if frames.shape[1] < target_frames:
            frames = F.pad(frames, (0, 0, 0, target_frames - frames.shape[1]))
        frames = frames[:, :target_frames]
    rms = frames.square().mean(-1).sqrt()  # [B, T]
    centered = frames - frames.mean(-1, keepdim=True)
    fft_n = 2048
    lags = torch.arange(24, 202, device=x.device)
    ac_full = torch.fft.irfft(torch.fft.rfft(centered, n=fft_n, dim=-1).abs().square(), n=fft_n, dim=-1)
    ac = ac_full[..., lags]
    energy = F.pad(centered.square().cumsum(-1), (1, 0))
    norm = (energy[..., win_length - lags] * (energy[..., -1:] - energy[..., lags])).clamp_min(1e-12).sqrt()
    ac = (ac / norm).clamp(-1.0, 1.0)
    mid = ac[..., 1:-1]
    peaks = (mid > ac[..., :-2]) & (mid >= ac[..., 2:])
    strength = mid.masked_fill(~peaks, -1.0)
    best_peak = strength.amax(dim=-1, keepdim=True).clamp_min(0.0)
    candidates = peaks & (mid >= 0.9 * best_peak)
    idx = candidates.int().argmax(dim=-1)
    conf = torch.where(
        candidates.any(-1), mid.gather(-1, idx.unsqueeze(-1)).squeeze(-1), torch.zeros_like(rms)
    )
    lag_vals = lags[1:-1][idx].float()
    f0_hz = float(SAMPLE_RATE) / lag_vals.clamp_min(24.0)
    peak_rms = rms.amax(dim=-1, keepdim=True).clamp_min(1e-5)
    voiced = (rms > 0.04 * peak_rms) & (rms > 1e-4) & (conf >= 0.65)
    return f0_hz, conf.clamp(0.0, 1.0), voiced


class Snake1d(nn.Module):
    """Zero-mean periodic activation x + (sin^2(alpha * x) - 0.5) / alpha for audio waveforms."""

    def __init__(self, channels: int):
        super().__init__()
        self.log_alpha = nn.Parameter(torch.zeros(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = self.log_alpha.clamp(-3.0, 3.0).exp()
        return x + (torch.sin(alpha * x).square() - 0.5) / alpha


class TimeDomainResBlock(nn.Module):
    """HiFi-GAN / BigVGAN multi-dilation residual block with zero-mean Snake activation."""

    def __init__(self, channels: int, kernel_size: int = 7, dilations: tuple[int, ...] = (1, 3, 5)):
        super().__init__()
        self.convs1 = nn.ModuleList()
        self.convs2 = nn.ModuleList()
        self.acts1 = nn.ModuleList()
        self.acts2 = nn.ModuleList()
        for d in dilations:
            pad = (kernel_size - 1) * d // 2
            self.acts1.append(Snake1d(channels))
            self.convs1.append(nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=d))
            self.acts2.append(Snake1d(channels))
            self.convs2.append(nn.Conv1d(channels, channels, kernel_size, padding=(kernel_size - 1) // 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for a1, c1, a2, c2 in zip(self.acts1, self.convs1, self.acts2, self.convs2, strict=True):
            h = c2(a2(c1(a1(x))))
            x = x + 0.35 * h
        return x


class TimeDomainNeuralDecoder(nn.Module):
    """50 Hz ConvNeXt + RoPE-Attention -> DAC/BigVGAN time-domain upsampling decoder (8x5x4x2 = 320)."""

    def __init__(self, dim: int = 256, window_radius: int = 32, implicit_duration: bool = False):
        super().__init__()
        self.dim = int(dim)
        self.implicit_duration_module = (
            ImplicitDurationModule(dim=dim, window_radius=window_radius) if implicit_duration else None
        )
        self.in_norm = nn.RMSNorm(dim, eps=1e-6)
        self.blocks_50hz = nn.ModuleList(
            [
                ConvNeXtBlock1d(dim, dim * 3, kernel_size=7),
                ConvNeXtBlock1d(dim, dim * 3, kernel_size=7),
                SlidingWindowAttentionBlock(dim, heads=4, window_radius=window_radius),
                ConvNeXtBlock1d(dim, dim * 3, kernel_size=7),
                ConvNeXtBlock1d(dim, dim * 3, kernel_size=7),
                SlidingWindowAttentionBlock(dim, heads=4, window_radius=window_radius),
            ]
        )
        self.pre_up_norm = nn.RMSNorm(dim, eps=1e-6)
        # Upsampling stages: 50 Hz -> 400 Hz -> 2 kHz -> 8 kHz -> 16 kHz (8*5*4*2 = 320).
        up_specs = (
            (dim, dim // 2, 8, 16, 4),
            (dim // 2, dim // 4, 5, 11, 3),
            (dim // 4, dim // 8, 4, 8, 2),
            (dim // 8, max(16, dim // 16), 2, 4, 1),
        )
        self.up_acts = nn.ModuleList()
        self.up_convs = nn.ModuleList()
        self.mrf_blocks = nn.ModuleList()
        for cin, cout, stride, kernel, pad in up_specs:
            self.up_acts.append(Snake1d(cin))
            self.up_convs.append(
                nn.ConvTranspose1d(cin, cout, kernel_size=kernel, stride=stride, padding=pad)
            )
            self.mrf_blocks.append(
                nn.ModuleList(
                    [
                        TimeDomainResBlock(cout, kernel_size=3, dilations=(1, 3, 5)),
                        TimeDomainResBlock(cout, kernel_size=7, dilations=(1, 3, 5)),
                        TimeDomainResBlock(cout, kernel_size=11, dilations=(1, 3, 5)),
                    ]
                )
            )
        final_c = up_specs[-1][1]
        self.final_act = Snake1d(final_c)
        self.final_conv = nn.Conv1d(final_c, 1, kernel_size=7, padding=3)
        nn.init.normal_(self.final_conv.weight, std=0.02)
        nn.init.zeros_(self.final_conv.bias)

    def forward(
        self,
        grid: torch.Tensor,
        mask: torch.Tensor | None = None,
        original_samples: int | None = None,
    ) -> torch.Tensor:
        x = self.in_norm(grid)
        if mask is not None:
            x = x * mask.unsqueeze(-1).to(x.dtype)
        for block in self.blocks_50hz:
            x = block(x, mask)
        h = self.pre_up_norm(x).transpose(1, 2)  # [B, D, T]
        for act, up, mrfs in zip(self.up_acts, self.up_convs, self.mrf_blocks, strict=True):
            h = up(act(h))
            mrf_sum = mrfs[0](h)
            for blk in mrfs[1:]:
                mrf_sum = mrf_sum + blk(h)
            h = mrf_sum / len(mrfs)
        wave = torch.tanh(self.final_conv(self.final_act(h)).squeeze(1))
        if mask is not None:
            wave = wave * mask.repeat_interleave(HOP_SAMPLES, dim=1).to(wave.dtype)
        if original_samples is not None:
            if wave.shape[-1] < original_samples:
                wave = F.pad(wave, (0, original_samples - wave.shape[-1]))
            wave = wave[:, :original_samples]
        return wave

    def decode_tokens(
        self,
        latents: torch.Tensor,
        token_mask: torch.Tensor | None = None,
        *,
        durations: torch.Tensor | None = None,
        original_samples: int | None = None,
        target_frames: int | None = None,
        grid_correction: torch.Tensor | None = None,
        return_aux: bool = False,
    ):
        if self.implicit_duration_module is None:
            raise RuntimeError("decode_tokens requires implicit_duration=True on the decoder")
        grid, grid_mask, dur_logits, pred_durations = self.implicit_duration_module(
            latents,
            token_mask=token_mask,
            durations=durations,
            target_frames=target_frames,
        )
        if grid_correction is not None:
            grid = grid + grid_correction
        wave = self.forward(grid, grid_mask, original_samples=original_samples)
        if return_aux:
            return wave, {
                "grid": grid,
                "grid_mask": grid_mask,
                "dur_logits": dur_logits,
                "pred_durations": pred_durations,
            }
        return wave


class ResDilated1d(nn.Module):
    """Bias-free dilated residual unit for shift-invariant waveform feature extraction."""

    def __init__(self, channels: int, dilation: int = 1, kernel_size: int = 7):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation, bias=False)
        self.conv2 = nn.Conv1d(channels, channels, 1, bias=False)
        self.scale = nn.Parameter(torch.full((1, channels, 1), 0.25))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.scale * self.conv2(F.silu(self.conv1(F.silu(x))))


class ConvNeXtBlock1d(nn.Module):
    """1D ConvNeXt block with depthwise conv, RMSNorm, GELU MLP, and layer scale."""

    def __init__(self, dim: int, hidden_dim: int, kernel_size: int = 7, layer_scale_init: float = 0.1):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size, padding=kernel_size // 2, groups=dim)
        self.norm = nn.RMSNorm(dim, eps=1e-6)
        self.pw1 = nn.Linear(dim, hidden_dim)
        self.pw2 = nn.Linear(hidden_dim, dim)
        self.gamma = nn.Parameter(torch.full((dim,), layer_scale_init))

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        residual = x
        h = self.dwconv(x.transpose(1, 2)).transpose(1, 2)
        h = self.pw2(F.gelu(self.pw1(self.norm(h))))
        out = residual + self.gamma * h
        if mask is not None:
            out = out * mask.unsqueeze(-1).to(out.dtype)
        return out


def _apply_rope(x: torch.Tensor) -> torch.Tensor:
    """Apply rotary positional embeddings to [B, H, T, D_h]."""
    _, _, length, head_dim = x.shape
    half = head_dim // 2
    freq = torch.exp(
        -math.log(10_000.0) * torch.arange(half, device=x.device, dtype=torch.float32) / max(1, half)
    )
    pos = torch.arange(length, device=x.device, dtype=torch.float32)
    angles = pos[:, None] * freq[None, :]
    cos = angles.cos().to(x.dtype)[None, None]
    sin = angles.sin().to(x.dtype)[None, None]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)


class SlidingWindowAttentionBlock(nn.Module):
    """Translation-equivariant local RoPE self-attention + SwiGLU FFN."""

    def __init__(self, dim: int, heads: int = 4, window_radius: int = 32, ffn_mult: float = 2.5):
        super().__init__()
        if dim % heads or (dim // heads) % 2:
            raise ValueError("dim must be divisible by heads with even head_dim")
        self.heads = heads
        self.head_dim = dim // heads
        self.window_radius = int(window_radius)
        self.norm1 = nn.RMSNorm(dim, eps=1e-6)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.gamma1 = nn.Parameter(torch.full((dim,), 0.1))

        hidden = int(round(dim * ffn_mult))
        self.norm2 = nn.RMSNorm(dim, eps=1e-6)
        self.ffn_up = nn.Linear(dim, 2 * hidden, bias=False)
        self.ffn_down = nn.Linear(hidden, dim, bias=False)
        self.gamma2 = nn.Parameter(torch.full((dim,), 0.1))

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        batch, length, dim = x.shape
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q = _apply_rope(q.view(batch, length, self.heads, self.head_dim).transpose(1, 2))
        k = _apply_rope(k.view(batch, length, self.heads, self.head_dim).transpose(1, 2))
        v = v.view(batch, length, self.heads, self.head_dim).transpose(1, 2)

        idx = torch.arange(length, device=x.device)
        local_mask = (idx[:, None] - idx[None, :]).abs() <= self.window_radius
        if mask is not None:
            # Allow padded queries to attend to themselves to avoid NaN softmax.
            valid_key = mask[:, None, None, :]  # [B, 1, 1, T]
            attn_mask = local_mask[None, None] & valid_key
            diag = torch.eye(length, device=x.device, dtype=torch.bool)[None, None]
            attn_mask = attn_mask | diag
        else:
            attn_mask = local_mask[None, None]

        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        attended = attended.transpose(1, 2).contiguous().view(batch, length, dim)
        x = x + self.gamma1 * self.out(attended)
        gate, val = self.ffn_up(self.norm2(x)).chunk(2, dim=-1)
        x = x + self.gamma2 * self.ffn_down(F.silu(gate) * val)
        if mask is not None:
            x = x * mask.unsqueeze(-1).to(x.dtype)
        return x


class AcousticEncoder50Hz(nn.Module):
    """Dual-path (Strided Waveform ResNet + 50 Hz Spectral/Complex STFT) + ConvNeXt & RoPE encoder."""

    def __init__(
        self,
        dim: int = 320,
        base_channels: int = 32,
        window_radius: int = 32,
        enc_n_fft: int = 512,
        enc_complex_stft: bool = False,
    ):
        super().__init__()
        self.dim = int(dim)
        self.enc_n_fft = int(enc_n_fft)
        self.enc_complex_stft = bool(enc_complex_stft)
        c = int(base_channels)
        # Strides 2 * 4 * 5 * 8 = 320 samples (exact 50 Hz) with zero-phase odd kernels.
        # Bias-free convs prevent static DC offset accumulation across stages.
        self.stem = nn.Conv1d(1, c, kernel_size=7, padding=3, bias=False)
        stages = []
        channels = (c, 2 * c, 4 * c, 8 * c, dim)
        strides = (2, 4, 5, 8)
        for cin, cout, stride in zip(channels[:-1], channels[1:], strides, strict=True):
            stages.append(
                nn.Sequential(
                    ResDilated1d(cin, dilation=1, kernel_size=7),
                    ResDilated1d(cin, dilation=3, kernel_size=7),
                    nn.SiLU(),
                    nn.Conv1d(
                        cin, cout, kernel_size=2 * stride + 1, stride=stride, padding=stride, bias=False
                    ),
                )
            )
        self.down_stages = nn.ModuleList(stages)

        if self.enc_complex_stft:
            # Pure 100 Hz phase+magnitude STFT ([log_mag, |S|^0.3 cos, |S|^0.3 sin], no Mel/F0 hacks),
            # paired losslessly (2 x 10 ms -> 20 ms) to match the decoder's 100 Hz Vocos grid.
            self.enc_stft_fft = 640
            self.enc_stft_hop = HOP_SAMPLES // 2  # 160 samples (100 Hz)
            self.register_buffer("enc_window", torch.hann_window(self.enc_stft_fft), persistent=False)
            n_bins = self.enc_stft_fft // 2 + 1
            sub_dim = dim // 2
            self.mel_in = nn.Sequential(
                nn.Linear(3 * n_bins, sub_dim),
                nn.SiLU(),
            )
            self.stft_pair_proj = nn.Linear(2 * sub_dim, dim)
        else:
            # Legacy 50 Hz 80-band log-mel + log-RMS + pitch frontend for v1/v2/v3 checkpoints.
            self.n_enc_mels = 80
            unit_sum = self.enc_n_fft > 512
            self.register_buffer(
                "enc_mel_fb",
                _mel_filterbank_50hz(self.enc_n_fft, self.n_enc_mels, unit_sum=unit_sum),
                persistent=False,
            )
            self.register_buffer("enc_window", torch.hann_window(self.enc_n_fft), persistent=False)
            self.mel_in = nn.Sequential(
                nn.Linear(self.n_enc_mels + 3, dim),
                nn.SiLU(),
                nn.Linear(dim, dim),
            )
        self.wave_norm = nn.RMSNorm(dim, eps=1e-6)
        self.mel_norm = nn.RMSNorm(dim, eps=1e-6)
        self.blocks = nn.ModuleList(
            [
                ConvNeXtBlock1d(dim, dim * 3, kernel_size=7),
                ConvNeXtBlock1d(dim, dim * 3, kernel_size=7),
                SlidingWindowAttentionBlock(dim, heads=4, window_radius=window_radius),
                ConvNeXtBlock1d(dim, dim * 3, kernel_size=7),
                ConvNeXtBlock1d(dim, dim * 3, kernel_size=7),
                SlidingWindowAttentionBlock(dim, heads=4, window_radius=window_radius),
            ]
        )
        self.out_norm = nn.RMSNorm(dim, eps=1e-6)

    def forward(
        self,
        waveform: torch.Tensor,
        sample_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        if waveform.ndim == 3 and waveform.shape[1] == 1:
            waveform = waveform[:, 0]
        if waveform.ndim != 2:
            raise ValueError("waveform must have shape [B, S] or [B, 1, S]")
        if sample_mask is None:
            sample_mask = torch.ones_like(waveform, dtype=torch.bool)
        else:
            sample_mask = sample_mask.bool()
        original_samples = waveform.shape[-1]
        waveform = waveform.masked_fill(~sample_mask, 0.0)
        frames = math.ceil(original_samples / HOP_SAMPLES)
        pad = frames * HOP_SAMPLES - original_samples
        if pad:
            waveform = F.pad(waveform, (0, pad))
            sample_mask = F.pad(sample_mask, (0, pad))
        frame_mask = sample_mask.view(waveform.shape[0], frames, HOP_SAMPLES).any(-1)

        # Path 1: Strided waveform conv branch (phase / transients).
        x = self.stem(waveform.unsqueeze(1))
        for stage in self.down_stages:
            x = stage(x)
        h_wave = self.wave_norm(x.transpose(1, 2))

        if self.enc_complex_stft:
            spec = torch.stft(
                waveform.float(),
                n_fft=self.enc_stft_fft,
                hop_length=self.enc_stft_hop,
                win_length=self.enc_stft_fft,
                window=self.enc_window.to(device=waveform.device, dtype=torch.float32),
                center=True,
                pad_mode="constant",
                return_complex=True,
            )[..., : frames * 2]
            mag = (spec.real.square() + spec.imag.square() + 1e-8).sqrt()
            log_mag = (torch.log(mag + 1e-5) + 4.0) / 4.0
            scale = mag.pow(-0.7)  # power-compressed complex STFT: |S|^0.3 * exp(i*phase)
            re_c = spec.real * scale
            im_c = spec.imag * scale
            spec_100 = torch.cat((log_mag, re_c, im_c), dim=1).transpose(1, 2).to(h_wave.dtype)
            h_100 = self.mel_in(spec_100).reshape(waveform.shape[0], frames, -1)
            h_mel = self.mel_norm(self.stft_pair_proj(h_100))
        else:
            spec = torch.stft(
                waveform.float(),
                n_fft=self.enc_n_fft,
                hop_length=HOP_SAMPLES,
                win_length=self.enc_n_fft,
                window=self.enc_window.to(device=waveform.device, dtype=torch.float32),
                center=True,
                pad_mode="constant",
                return_complex=True,
            )
            power = spec[..., :frames].real.square() + spec[..., :frames].imag.square()
            mel = torch.matmul(self.enc_mel_fb.to(device=waveform.device, dtype=torch.float32), power)
            log_mel = (torch.log(mel.clamp_min(1e-6)) + (3.0 if self.enc_n_fft > 512 else 5.0)) / 4.0
            frame_rms = (
                waveform.view(waveform.shape[0], frames, HOP_SAMPLES).float().square().mean(-1, keepdim=True)
                + 1e-8
            ).sqrt()
            log_rms = (torch.log(frame_rms) + 4.0) / 3.0
            pitch_win = 1024 if self.enc_n_fft > 512 else 640
            f0_50, conf_50, voiced_50 = extract_pitch_batched(
                waveform, hop_length=HOP_SAMPLES, win_length=pitch_win, target_frames=frames
            )
            log_f0 = torch.where(voiced_50, (torch.log(f0_50 / 180.0)), torch.zeros_like(f0_50)).unsqueeze(-1)
            conf_feat = (conf_50 * voiced_50.float()).unsqueeze(-1)
            mel_feat = torch.cat((log_mel.transpose(1, 2), log_rms, log_f0, conf_feat), dim=-1).to(
                h_wave.dtype
            )
            h_mel = self.mel_norm(self.mel_in(mel_feat))

        h = (h_wave + h_mel) * frame_mask.unsqueeze(-1).to(h_wave.dtype)
        for block in self.blocks:
            h = block(h, frame_mask)
        return self.out_norm(h), frame_mask, original_samples


def _rotation_ste(e: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Rotation Trick STE (ICLR 2025) with safe fallback for near-zero/antipodal vectors."""
    e_norm = e.norm(dim=-1, keepdim=True)
    q_norm = q.norm(dim=-1, keepdim=True)
    e_hat = e / e_norm.clamp_min(1e-6)
    q_hat = q / q_norm.clamp_min(1e-6)
    r = e_hat + q_hat
    r_norm = r.norm(dim=-1, keepdim=True)
    valid = (e_norm > 1e-5) & (q_norm > 1e-5) & (r_norm > 1e-4)
    r_hat = r / r_norm.clamp_min(1e-6)
    scale = (q_norm / e_norm.clamp_min(1e-6)).detach()
    r_d, qh_d, eh_d = r_hat.detach(), q_hat.detach(), e_hat.detach()
    rot = scale * (
        e
        - 2.0 * (r_d * e).sum(dim=-1, keepdim=True) * r_d
        + 2.0 * (eh_d * e).sum(dim=-1, keepdim=True) * qh_d
    )
    ste = e + (q - e).detach()
    return torch.where(valid, rot, ste)


class EMARVQ14Bit(nn.Module):
    """Two-stage 7+7=14-bit EMA Residual Vector Quantizer (128 x 128 = 16,384) with Beam-4 search.

    Uses K-means++ initialization, exponential moving average codebook updates with
    Laplace smoothing, dead-code expiration, Rotation Trick STE, and beam-4 joint
    stage-0/stage-1 selection to pack cleanly into 14 bits.
    """

    def __init__(
        self,
        dim: int = 256,
        code_dim: int = 32,
        stage_sizes: tuple[int, ...] = (128, 128),
        decay: float = 0.99,
        beam_size: int = 4,
        use_rotation_ste: bool = True,
    ):
        super().__init__()
        if math.prod(stage_sizes) != 16_384:
            raise ValueError("product of stage_sizes must equal 16,384 (14 bits)")
        self.dim = int(dim)
        self.code_dim = int(code_dim)
        self.stage_sizes = tuple(int(k) for k in stage_sizes)
        self.decay = float(decay)
        self.beam_size = int(beam_size)
        self.use_rotation_ste = bool(use_rotation_ste)
        self.codebook_size = 16_384

        self.in_norm = nn.RMSNorm(dim, eps=1e-6)
        self.proj_in = nn.Linear(dim, code_dim)
        self.proj_out = nn.Sequential(
            nn.Linear(code_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        g = torch.Generator().manual_seed(49)
        for s, k in enumerate(self.stage_sizes):
            init = torch.randn(k, code_dim, generator=g) * (0.2 if s == 0 else 0.1)
            self.register_buffer(f"cb_{s}", init)
            self.register_buffer(f"ema_w_{s}", init.clone())
            self.register_buffer(f"ema_n_{s}", torch.ones(k))
            self.register_buffer(f"init_{s}", torch.tensor(False))

    @staticmethod
    def _sq_dist(flat: torch.Tensor, cb: torch.Tensor) -> torch.Tensor:
        return flat.square().sum(-1, keepdim=True) + cb.square().sum(-1)[None, :] - 2.0 * (flat @ cb.T)

    @torch.no_grad()
    def _ema_update(self, flat: torch.Tensor, idx: torch.Tensor, s: int, valid: torch.Tensor) -> None:
        v_flat = flat[valid]
        v_idx = idx[valid]
        if v_flat.shape[0] == 0:
            return
        k = self.stage_sizes[s]
        cb = getattr(self, f"cb_{s}")
        ema_n = getattr(self, f"ema_n_{s}")
        ema_w = getattr(self, f"ema_w_{s}")
        oh = F.one_hot(v_idx, k).to(v_flat.dtype)
        counts = oh.sum(0)
        sums = oh.T @ v_flat
        ema_n.mul_(self.decay).add_(counts, alpha=1.0 - self.decay)
        ema_w.mul_(self.decay).add_(sums, alpha=1.0 - self.decay)
        n_total = ema_n.sum()
        smoothed = (ema_n + 1e-5) / (n_total + k * 1e-5) * n_total
        cb.copy_(ema_w / smoothed.unsqueeze(-1).clamp_min(1e-5))
        # Expire unused/dead centroids and re-seed from active encoder residuals.
        dead = ema_n < 0.05
        n_dead = int(dead.sum())
        if n_dead > 0 and v_flat.shape[0] >= n_dead:
            perm = torch.randperm(v_flat.shape[0], device=v_flat.device)[:n_dead]
            repl = v_flat[perm]
            cb[dead] = repl
            ema_w[dead] = repl
            ema_n[dead] = 1.0

    @torch.no_grad()
    def _maybe_init(self, flat: torch.Tensor, s: int, valid: torch.Tensor) -> None:
        flag = getattr(self, f"init_{s}")
        if flag.item():
            return
        pts = flat[valid]
        k = self.stage_sizes[s]
        if pts.shape[0] < k:
            return
        perm = torch.randperm(pts.shape[0], device=pts.device)[:k]
        chosen = pts[perm].clone()
        getattr(self, f"cb_{s}").copy_(chosen)
        getattr(self, f"ema_w_{s}").copy_(chosen)
        getattr(self, f"ema_n_{s}").fill_(1.0)
        flag.fill_(True)

    def _beam2_assign(self, flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Jointly select (i0, i1) over top-B stage-0 candidates x all stage-1 entries."""
        cb0 = getattr(self, "cb_0")
        cb1 = getattr(self, "cb_1")
        d0 = self._sq_dist(flat, cb0)
        b = min(self.beam_size, cb0.shape[0])
        top_i0 = d0.topk(b, dim=-1, largest=False).indices  # [N, B]
        res = flat[:, None, :] - F.embedding(top_i0, cb0)  # [N, B, D]
        # Distance from each candidate residual to all stage-1 centroids: [N, B, K1]
        d1 = (
            res.square().sum(-1, keepdim=True)
            + cb1.square().sum(-1)[None, None, :]
            - 2.0 * torch.einsum("nbd,kd->nbk", res, cb1)
        )
        best_d1, best_i1 = d1.min(dim=-1)  # [N, B]
        best_b = best_d1.argmin(dim=-1)  # [N]
        row = torch.arange(flat.shape[0], device=flat.device)
        return top_i0[row, best_b], best_i1[row, best_b]

    def _quantize_core(
        self,
        z: torch.Tensor,
        mask: torch.Tensor | None,
        update_ema: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flat = z.reshape(-1, self.code_dim)
        valid = (
            mask.reshape(-1).bool()
            if mask is not None
            else torch.ones(flat.shape[0], dtype=torch.bool, device=z.device)
        )
        if update_ema and len(self.stage_sizes) == 2 and not (self.init_0.item() and self.init_1.item()):
            # Sequential initialization on the first active batch.
            self._maybe_init(flat.detach(), 0, valid)
            i0_init = self._sq_dist(flat.detach(), self.cb_0).argmin(-1)
            res0_init = flat.detach() - F.embedding(i0_init, self.cb_0)
            self._maybe_init(res0_init, 1, valid)

        if len(self.stage_sizes) == 2 and self.beam_size > 1:
            with torch.no_grad():
                i0, i1 = self._beam2_assign(flat.detach())
                q0 = F.embedding(i0, self.cb_0)
                q1 = F.embedding(i1, self.cb_1)
                if update_ema:
                    self._ema_update(flat.detach(), i0, 0, valid)
                    self._ema_update((flat.detach() - q0), i1, 1, valid)
            q_sum = (q0 + q1).view_as(z)
            indices = (i0 + self.stage_sizes[0] * i1).view(z.shape[:-1])
            q0_v = q0.view_as(z)
            commit = (z - q0_v.detach()).square().mean(-1) + (z - q_sum.detach()).square().mean(-1)
        else:
            res = flat
            q_sum_flat = torch.zeros_like(flat)
            idx_flat = torch.zeros(flat.shape[0], dtype=torch.long, device=z.device)
            commit_flat = flat.new_zeros(flat.shape[0])
            mult = 1
            for s, k in enumerate(self.stage_sizes):
                if update_ema:
                    self._maybe_init(res.detach(), s, valid)
                cb = getattr(self, f"cb_{s}")
                with torch.no_grad():
                    i_s = self._sq_dist(res.detach(), cb).argmin(-1)
                    q_s = F.embedding(i_s, cb)
                    if update_ema:
                        self._ema_update(res.detach(), i_s, s, valid)
                commit_flat = commit_flat + (res - q_s.detach()).square().mean(-1)
                q_sum_flat = q_sum_flat + q_s
                res = res - q_s.detach()
                idx_flat = idx_flat + i_s * mult
                mult *= k
            q_sum = q_sum_flat.view_as(z)
            indices = idx_flat.view(z.shape[:-1])
            commit = commit_flat.view(z.shape[:-1])

        if mask is not None:
            m = mask.to(commit.dtype)
            aux = 0.25 * (commit * m).sum() / m.sum().clamp_min(1.0)
        else:
            aux = 0.25 * commit.mean()
        return q_sum, indices, aux

    @torch.no_grad()
    def kmeans_init(self, z_points: torch.Tensor, iters: int = 20) -> None:
        """Initialize all RVQ stages sequentially via K-means++ on collected latent samples."""
        res = z_points.detach().float()
        if res.ndim != 2 or res.shape[1] != self.code_dim:
            raise ValueError(f"z_points must have shape [N, {self.code_dim}]")
        for s, k in enumerate(self.stage_sizes):
            if res.shape[0] < k:
                raise ValueError(f"need at least {k} samples to initialize stage {s}")
            idx0 = torch.randint(0, res.shape[0], (1,), device=res.device)
            centers = [res[idx0]]
            for _ in range(1, k):
                c_mat = torch.cat(centers, dim=0)
                d2 = self._sq_dist(res, c_mat).clamp_min(0.0).min(dim=-1).values
                probs = d2 / d2.sum().clamp_min(1e-12)
                nxt = torch.multinomial(probs, 1)
                centers.append(res[nxt])
            cb = torch.cat(centers, dim=0)
            for _ in range(iters):
                assign = self._sq_dist(res, cb).argmin(-1)
                oh = F.one_hot(assign, k).float()
                cnt = oh.sum(0)
                new_cb = (oh.T @ res) / cnt.unsqueeze(-1).clamp_min(1.0)
                cb = torch.where(cnt.unsqueeze(-1) > 0, new_cb, cb)
            getattr(self, f"cb_{s}").copy_(cb.to(getattr(self, f"cb_{s}").dtype))
            getattr(self, f"ema_w_{s}").copy_(cb.to(getattr(self, f"ema_w_{s}").dtype))
            getattr(self, f"ema_n_{s}").fill_(1.0)
            getattr(self, f"init_{s}").fill_(True)
            assign = self._sq_dist(res, cb).argmin(-1)
            res = res - F.embedding(assign, cb)

    def quantize_with_loss(
        self,
        u: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.proj_in(self.in_norm(u))
        if getattr(self, "_continuous_bypass", False):
            latent = self.proj_out(z)
            indices = torch.zeros(u.shape[:-1], dtype=torch.long, device=u.device)
            if mask is not None:
                latent = latent * mask.unsqueeze(-1).to(latent.dtype)
            self._last_z = z
            return latent, indices, z.new_zeros(())
        q_sum, indices, aux = self._quantize_core(z, mask, update_ema=self.training)
        q_st = _rotation_ste(z, q_sum) if self.use_rotation_ste else (z + (q_sum - z).detach())
        latent = self.proj_out(q_st)
        if mask is not None:
            latent = latent * mask.unsqueeze(-1).to(latent.dtype)
            indices = indices.masked_fill(~mask.bool(), 0)
        return latent, indices, aux

    @torch.no_grad()
    def quantize_detached(self, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.proj_in(self.in_norm(u))
        q_sum, indices, _ = self._quantize_core(z, mask=None, update_ema=False)
        return self.proj_out(q_sum), indices

    def decode_indices(self, indices: torch.Tensor, durations: torch.Tensor | None = None) -> torch.Tensor:
        del durations
        indices = indices.long()
        q_sum = None
        mult = 1
        for s, k in enumerate(self.stage_sizes):
            cb = getattr(self, f"cb_{s}")
            idx = (indices // mult) % k
            mult *= k
            q = F.embedding(idx, cb)
            q_sum = q if q_sum is None else q_sum + q
        return self.proj_out(q_sum)


class DurationSpecializedEMARVQ14Bit(nn.Module):
    """4x Duration-Specialized 14-bit EMA-RVQ (4 x 128x128 = 65,536 words at zero extra wire bits).

    Because V4AR/V4G packets already transmit the 2-bit duration w in {1, 2, 3, 4}, each span
    width receives its own dedicated 14-bit Beam-4 Rotation-STE EMA-RVQ codebook.
    """

    def __init__(
        self,
        dim: int = 320,
        code_dim: int = 48,
        stage_sizes: tuple[int, ...] = (128, 128),
        decay: float = 0.99,
        beam_size: int = 4,
        use_rotation_ste: bool = True,
    ):
        super().__init__()
        self.dim = int(dim)
        self.code_dim = int(code_dim)
        self.stage_sizes = tuple(int(k) for k in stage_sizes)
        self.codebook_size = 16_384
        self.quantizers = nn.ModuleList(
            [
                EMARVQ14Bit(
                    dim=dim,
                    code_dim=code_dim,
                    stage_sizes=stage_sizes,
                    decay=decay,
                    beam_size=beam_size,
                    use_rotation_ste=use_rotation_ste,
                )
                for _ in range(4)
            ]
        )

    def set_continuous_bypass(self, enabled: bool) -> None:
        self._continuous_bypass = bool(enabled)
        for q in self.quantizers:
            q._continuous_bypass = bool(enabled)

    def quantize_with_loss(
        self,
        u: torch.Tensor,
        mask: torch.Tensor | None = None,
        durations: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if durations is None:
            durations = torch.ones(u.shape[:-1], dtype=torch.long, device=u.device)
        latent = torch.zeros_like(u)
        indices = torch.zeros(u.shape[:-1], dtype=torch.long, device=u.device)
        aux_sum = u.new_zeros(())
        n_active = 0
        z_parts: list[torch.Tensor] = []
        valid_mask = (
            mask.bool() if mask is not None else torch.ones(u.shape[:-1], dtype=torch.bool, device=u.device)
        )
        for w in range(1, 5):
            sel = (durations == w) & valid_mask
            if sel.any():
                u_w = u[sel]
                q_w, idx_w, aux_w = self.quantizers[w - 1].quantize_with_loss(u_w, mask=None)
                latent[sel] = q_w.to(latent.dtype)
                indices[sel] = idx_w
                aux_sum = aux_sum + aux_w * float(u_w.shape[0])
                n_active += int(u_w.shape[0])
                if getattr(self, "_continuous_bypass", False) and hasattr(self.quantizers[w - 1], "_last_z"):
                    z_parts.append(self.quantizers[w - 1]._last_z)
        if z_parts:
            self._last_z = torch.cat(z_parts, dim=0)
        aux = aux_sum / max(1, n_active)
        return latent, indices, aux

    @torch.no_grad()
    def quantize_detached(
        self, u: torch.Tensor, durations: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if durations is None and u.ndim == 4 and u.shape[2] == 4:
            lats, idxs = [], []
            for w in range(1, 5):
                q_w, idx_w = self.quantizers[w - 1].quantize_detached(u[:, :, w - 1])
                lats.append(q_w)
                idxs.append(idx_w)
            return torch.stack(lats, dim=2), torch.stack(idxs, dim=2)
        if durations is None:
            return self.quantizers[0].quantize_detached(u)
        latent = torch.zeros_like(u)
        indices = torch.zeros(u.shape[:-1], dtype=torch.long, device=u.device)
        for w in range(1, 5):
            sel = durations == w
            if sel.any():
                q_w, idx_w = self.quantizers[w - 1].quantize_detached(u[sel])
                latent[sel] = q_w.to(latent.dtype)
                indices[sel] = idx_w
        return latent, indices

    def decode_indices(self, indices: torch.Tensor, durations: torch.Tensor | None = None) -> torch.Tensor:
        indices = indices.long()
        if durations is None:
            return self.quantizers[0].decode_indices(indices)
        dtype = self.quantizers[0].proj_out[0].weight.dtype
        out = torch.zeros(*indices.shape, self.dim, device=indices.device, dtype=dtype)
        for w in range(1, 5):
            sel = durations == w
            if sel.any():
                out[sel] = self.quantizers[w - 1].decode_indices(indices[sel]).to(dtype)
        return out


class SimVQRVQ14Bit(nn.Module):
    """Two-stage 7+7=14-bit SimVQ Residual Vector Quantizer (128 x 128 = 16,384)."""

    def __init__(self, dim: int = 320, code_dim: int = 64, stage_size: int = 128):
        super().__init__()
        if stage_size * stage_size != 16_384:
            raise ValueError("stage_size must be 128 for 14-bit packing")
        self.dim = int(dim)
        self.code_dim = int(code_dim)
        self.stage_size = int(stage_size)
        self.codebook_size = stage_size * stage_size

        self.in_norm = nn.RMSNorm(dim, eps=1e-6)
        self.proj_in = nn.Linear(dim, code_dim)

        # SimVQ: freeze unit-norm random bases and learn linear projections W_0, W_1.
        # L2-normalize encoder projections & stage-0 codebook so all 128 codes are used uniformly.
        g = torch.Generator().manual_seed(49)
        base0 = F.normalize(torch.randn(stage_size, code_dim, generator=g), dim=-1)
        base1 = F.normalize(torch.randn(stage_size, code_dim, generator=g), dim=-1)
        self.register_buffer("base0", base0)
        self.register_buffer("base1", base1)
        self.map0 = nn.Linear(code_dim, code_dim, bias=False)
        self.map1 = nn.Linear(code_dim, code_dim, bias=False)
        nn.init.eye_(self.map0.weight)
        nn.init.eye_(self.map1.weight)
        self.res_scale = nn.Parameter(torch.tensor(0.5))

        self.proj_out = nn.Sequential(
            nn.Linear(code_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def _codebooks(self) -> tuple[torch.Tensor, torch.Tensor]:
        cb0 = F.normalize(self.map0(self.base0), dim=-1, eps=1e-6)
        cb1 = F.normalize(self.map1(self.base1), dim=-1, eps=1e-6) * self.res_scale.abs().clamp(0.1, 1.5)
        return cb0, cb1

    @staticmethod
    def _nearest(x: torch.Tensor, codebook: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        flat = x.reshape(-1, codebook.shape[-1])
        dist = (
            flat.square().sum(-1, keepdim=True)
            + codebook.square().sum(-1)[None, :]
            - 2.0 * (flat @ codebook.T)
        )
        idx = dist.argmin(dim=-1).view(x.shape[:-1])
        quant = F.embedding(idx, codebook)
        return quant, idx

    @staticmethod
    def _rotation_ste(e: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """Straight-through estimator."""
        return e + (q - e).detach()

    def quantize_with_loss(
        self,
        u: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = F.normalize(self.proj_in(self.in_norm(u)), dim=-1, eps=1e-6)
        cb0, cb1 = self._codebooks()
        q0, idx0 = self._nearest(z, cb0)
        res = z - q0.detach()
        q1, idx1 = self._nearest(res, cb1)

        q0_st = self._rotation_ste(z, q0)
        q1_st = self._rotation_ste(res, q1)
        q_sum = q0_st + q1_st
        indices = idx0 + self.stage_size * idx1

        # Scale-normalized VQ codebook + commitment loss on active tokens only.
        cb_loss = (q0 - z.detach()).square().sum(-1) + (q1 - res.detach()).square().sum(-1)
        commit_loss = (z - q0.detach()).square().sum(-1) + (res - q1.detach()).square().sum(-1)
        per_tok = cb_loss + 0.25 * commit_loss
        if mask is not None:
            m = mask.to(per_tok.dtype)
            aux_loss = (per_tok * m).sum() / m.sum().clamp_min(1.0)
        else:
            aux_loss = per_tok.mean()

        latent = self.proj_out(q_sum)
        if mask is not None:
            latent = latent * mask.unsqueeze(-1).to(latent.dtype)
            indices = indices.masked_fill(~mask.bool(), 0)
        return latent, indices, aux_loss

    @torch.no_grad()
    def quantize_detached(self, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = F.normalize(self.proj_in(self.in_norm(u)), dim=-1, eps=1e-6)
        cb0, cb1 = self._codebooks()
        q0, idx0 = self._nearest(z, cb0)
        q1, idx1 = self._nearest(z - q0, cb1)
        return self.proj_out(q0 + q1), idx0 + self.stage_size * idx1

    def decode_indices(self, indices: torch.Tensor) -> torch.Tensor:
        indices = indices.long()
        idx0 = indices % self.stage_size
        idx1 = indices // self.stage_size
        cb0, cb1 = self._codebooks()
        q = F.embedding(idx0, cb0) + F.embedding(idx1, cb1)
        return self.proj_out(q)


class IFSQ7Dim14Bit(nn.Module):
    """7-dimensional 4-level iFSQ (4^7 = 16,384) with nonlinear MLP readout."""

    LEVELS = (4, 4, 4, 4, 4, 4, 4)

    def __init__(self, dim: int = 320):
        super().__init__()
        self.dim = int(dim)
        self.code_dim = len(self.LEVELS)
        self.codebook_size = math.prod(self.LEVELS)
        self.in_norm = nn.RMSNorm(dim, eps=1e-6)
        self.proj_in = nn.Linear(dim, self.code_dim)
        nn.init.normal_(self.proj_in.weight, std=dim**-0.5)
        nn.init.zeros_(self.proj_in.bias)
        self.proj_out = nn.Sequential(
            nn.Linear(self.code_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        levels = torch.tensor(self.LEVELS, dtype=torch.float32)
        basis = torch.cumprod(torch.tensor((1, *self.LEVELS[:-1]), dtype=torch.long), dim=0)
        self.register_buffer("levels", levels)
        self.register_buffer("basis", basis)

    def _quantize_codes(self, raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Smooth CDF-like bounding into [-1.5, 1.5] with active gradients across all 4 bins.
        bounded = 1.5 * torch.tanh(0.8 * raw)
        shifted = bounded + 1.5  # [0, 3]
        hard = shifted.round().clamp(0.0, 3.0)
        codes = ((shifted + (hard - shifted).detach()) - 1.5) / 1.5  # [-1, 1]
        indices = (hard.long() * self.basis.to(raw.device)).sum(dim=-1)
        return codes, indices

    def quantize_with_loss(
        self,
        u: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raw = self.proj_in(self.in_norm(u))
        codes, indices = self._quantize_codes(raw)
        # Gentle anti-saturation penalty prevents tanh saturation and maximizes 14-bit entropy.
        if mask is not None:
            m = mask.to(raw.dtype)
            reg = (raw.square().mean(-1) * m).sum() / m.sum().clamp_min(1.0)
        else:
            reg = raw.square().mean()
        aux_loss = 0.01 * reg
        latent = self.proj_out(codes)
        if mask is not None:
            latent = latent * mask.unsqueeze(-1).to(latent.dtype)
            indices = indices.masked_fill(~mask.bool(), 0)
        return latent, indices, aux_loss

    @torch.no_grad()
    def quantize_detached(self, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        codes, indices = self._quantize_codes(self.proj_in(self.in_norm(u)))
        return self.proj_out(codes), indices

    def decode_indices(self, indices: torch.Tensor) -> torch.Tensor:
        indices = indices.long().unsqueeze(-1)
        levels = self.levels.to(device=indices.device, dtype=torch.long)
        non_centered = (indices // self.basis.to(indices.device)) % levels
        codes = (non_centered.float() - 1.5) / 1.5
        return self.proj_out(codes.to(self.proj_out[0].weight.dtype))


class BSQ14Bit(nn.Module):
    """14-dimensional Binary Spherical Quantization (2^14 = 16,384) with entropy balance."""

    def __init__(self, dim: int = 320):
        super().__init__()
        self.dim = int(dim)
        self.code_dim = 14
        self.codebook_size = 1 << self.code_dim
        self.in_norm = nn.RMSNorm(dim, eps=1e-6)
        self.proj_in = nn.Linear(dim, self.code_dim)
        nn.init.normal_(self.proj_in.weight, std=dim**-0.5)
        nn.init.zeros_(self.proj_in.bias)
        self.proj_out = nn.Sequential(
            nn.Linear(self.code_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        self.register_buffer("bit_weights", 1 << torch.arange(self.code_dim, dtype=torch.long))

    def _quantize_codes(self, raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        unit = F.normalize(raw, dim=-1, eps=1e-6)
        bits = (unit >= 0).long()
        hard = (2.0 * bits.to(unit.dtype) - 1.0) / math.sqrt(self.code_dim)
        codes = unit + (hard - unit).detach()
        indices = (bits * self.bit_weights.to(raw.device)).sum(dim=-1)
        return codes, indices, unit

    def quantize_with_loss(
        self,
        u: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raw = self.proj_in(self.in_norm(u))
        codes, indices, unit = self._quantize_codes(raw)
        # Soft bit balance + decorrelation regularizer encourages high 14-bit entropy.
        soft = torch.tanh(4.0 * unit)
        if mask is not None:
            valid = soft[mask.bool()]
        else:
            valid = soft.reshape(-1, self.code_dim)
        if valid.shape[0] > 4:
            mean_pen = valid.mean(0).square().mean()
            centered = valid - valid.mean(0, keepdim=True)
            cov = (centered.T @ centered) / max(1, valid.shape[0] - 1)
            off_diag = cov - torch.diag(cov.diagonal())
            decorr_pen = off_diag.square().mean()
            aux_loss = 0.05 * (mean_pen + decorr_pen)
        else:
            aux_loss = raw.new_zeros(())
        latent = self.proj_out(codes)
        if mask is not None:
            latent = latent * mask.unsqueeze(-1).to(latent.dtype)
            indices = indices.masked_fill(~mask.bool(), 0)
        return latent, indices, aux_loss

    @torch.no_grad()
    def quantize_detached(self, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        codes, indices, _ = self._quantize_codes(self.proj_in(self.in_norm(u)))
        return self.proj_out(codes), indices

    def decode_indices(self, indices: torch.Tensor) -> torch.Tensor:
        indices = indices.long().unsqueeze(-1)
        bits = ((indices // self.bit_weights.to(indices.device)) & 1).float()
        codes = (2.0 * bits - 1.0) / math.sqrt(self.code_dim)
        return self.proj_out(codes.to(self.proj_out[0].weight.dtype))


class ContinuousBottleneck(nn.Module):
    """Unquantized continuous bottleneck for variable-rate segmentation without VQ/FSQ."""

    def __init__(self, dim: int = 320, code_dim: int = 32, max_abs: float = 8.0):
        super().__init__()
        self.dim = int(dim)
        self.code_dim = int(code_dim)
        self.max_abs = float(max_abs)
        self.codebook_size = 0
        self.in_norm = nn.RMSNorm(dim, eps=1e-6)
        self.proj_in = nn.Linear(dim, self.code_dim)
        nn.init.normal_(self.proj_in.weight, std=dim**-0.5)
        nn.init.zeros_(self.proj_in.bias)
        self.proj_out = nn.Sequential(
            nn.Linear(self.code_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def encode_continuous(self, u: torch.Tensor) -> torch.Tensor:
        raw = self.proj_in(self.in_norm(u))
        # Smoothly bound to (-max_abs, max_abs) so float16 serialization never overflows.
        return self.max_abs * torch.tanh(raw / self.max_abs)

    def quantize_with_loss(
        self,
        u: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.encode_continuous(u)
        self._last_z = z
        if mask is not None:
            m = mask.to(z.dtype)
            reg = (z.square().mean(-1) * m).sum() / m.sum().clamp_min(1.0)
        else:
            reg = z.square().mean()
        aux_loss = 1e-3 * reg
        latent = self.proj_out(z)
        indices = torch.zeros(u.shape[:-1], dtype=torch.long, device=u.device)
        if mask is not None:
            latent = latent * mask.unsqueeze(-1).to(latent.dtype)
        return latent, indices, aux_loss

    @torch.no_grad()
    def quantize_detached(self, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode_continuous(u)
        indices = torch.zeros(u.shape[:-1], dtype=torch.long, device=u.device)
        return self.proj_out(z), indices

    def decode_continuous(self, z: torch.Tensor) -> torch.Tensor:
        return self.proj_out(z.to(self.proj_out[0].weight.dtype))

    def decode_indices(self, indices: torch.Tensor) -> torch.Tensor:
        raise RuntimeError(
            "ContinuousBottleneck has no discrete indices; use decode_continuous/decode_packet"
        )


class NSFVocosDecoder(nn.Module):
    """Neural Source-Filter Vocos decoder: continuous-phase harmonic oscillator + noise + STFT vocal tract.

    Eliminates iSTFT random-phase cancellation by driving the 321-bin complex vocal-tract
    filter with a bandlimited, phase-integrated F0 harmonic source and deterministic noise.
    """

    def __init__(
        self,
        dim: int = 256,
        n_fft: int = 640,
        hop_length: int = 160,
        window_radius: int = 32,
        n_harmonics: int = 48,
    ):
        super().__init__()
        self.dim = int(dim)
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.freq_bins = n_fft // 2 + 1
        self.n_harmonics = int(n_harmonics)

        self.in_norm = nn.RMSNorm(dim, eps=1e-6)
        self.blocks_50hz = nn.ModuleList(
            [
                ConvNeXtBlock1d(dim, dim * 3, kernel_size=7),
                ConvNeXtBlock1d(dim, dim * 3, kernel_size=7),
                SlidingWindowAttentionBlock(dim, heads=4, window_radius=window_radius),
                ConvNeXtBlock1d(dim, dim * 3, kernel_size=7),
                ConvNeXtBlock1d(dim, dim * 3, kernel_size=7),
                SlidingWindowAttentionBlock(dim, heads=4, window_radius=window_radius),
            ]
        )
        self.up_norm = nn.RMSNorm(dim, eps=1e-6)
        self.up_proj = nn.Linear(dim, 2 * dim, bias=False)
        self.blocks_100hz = nn.ModuleList(
            [
                ConvNeXtBlock1d(dim, dim * 2, kernel_size=7),
                ConvNeXtBlock1d(dim, dim * 2, kernel_size=7),
                ConvNeXtBlock1d(dim, dim * 2, kernel_size=7),
                ConvNeXtBlock1d(dim, dim * 2, kernel_size=7),
            ]
        )
        self.out_norm = nn.RMSNorm(dim, eps=1e-6)

        # Predict 100 Hz F0 (log-Hz in [65, 650]) and voicing logit from transmitted tokens.
        self.pitch_head = nn.Linear(dim, 2)
        nn.init.normal_(self.pitch_head.weight, std=0.02)
        nn.init.zeros_(self.pitch_head.bias)

        # Predict vocal-tract harmonic filter (log_mag, p_re, p_im) + noise filter (log_mag_n).
        self.filter_head = nn.Linear(dim, 4 * self.freq_bins)
        nn.init.normal_(self.filter_head.weight, std=0.02)
        nn.init.zeros_(self.filter_head.bias)
        with torch.no_grad():
            self.filter_head.bias[: self.freq_bins].fill_(-1.5)
            self.filter_head.bias[3 * self.freq_bins :].fill_(-2.5)

        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        # Fixed noise bank ensures deterministic packet decoding and exact CLI round-trip.
        gen = torch.Generator().manual_seed(12345)
        self.register_buffer("fixed_noise", torch.randn(30 * SAMPLE_RATE, generator=gen), persistent=False)

    def _synthesize_harmonic_source(self, f0_100hz: torch.Tensor, full_samples: int) -> torch.Tensor:
        """Synthesize unit-RMS bandlimited phase-continuous harmonic pulse train."""
        # Detach F0 inside cumsum so phase integration never causes gradient explosion;
        # F0 is trained cleanly via direct log-F0 supervision.
        f0 = f0_100hz.detach().float()
        f0_16k = F.interpolate(
            f0.unsqueeze(1), size=full_samples, mode="linear", align_corners=False
        ).squeeze(1)
        phase = (2.0 * math.pi / float(SAMPLE_RATE)) * torch.cumsum(f0_16k, dim=-1)
        signal = torch.zeros_like(phase)
        energy = torch.zeros_like(phase)
        chunk = 16
        for start in range(1, self.n_harmonics + 1, chunk):
            stop = min(self.n_harmonics + 1, start + chunk)
            h = torch.arange(start, stop, device=phase.device, dtype=torch.float32)[None, :, None]
            nyq = torch.sigmoid((7600.0 - h * f0_16k.unsqueeze(1)) / 250.0)
            signal = signal + (nyq * torch.sin(h * phase.unsqueeze(1))).sum(dim=1)
            energy = energy + nyq.square().sum(dim=1)
        return signal / (0.5 * energy + 1.0).sqrt()

    def _noise_source(self, batch: int, full_samples: int, device: torch.device) -> torch.Tensor:
        if self.training:
            return torch.randn(batch, full_samples, device=device, dtype=torch.float32)
        base = self.fixed_noise.to(device=device, dtype=torch.float32)
        if full_samples <= base.shape[0]:
            noise = base[:full_samples]
        else:
            reps = (full_samples + base.shape[0] - 1) // base.shape[0]
            noise = base.repeat(reps)[:full_samples]
        return noise.unsqueeze(0).expand(batch, -1)

    def forward(
        self,
        grid: torch.Tensor,
        mask: torch.Tensor | None = None,
        original_samples: int | None = None,
        *,
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        batch, frames, dim = grid.shape
        full_samples = frames * HOP_SAMPLES
        x = self.in_norm(grid)
        if mask is not None:
            x = x * mask.unsqueeze(-1).to(x.dtype)
        for block in self.blocks_50hz:
            x = block(x, mask)

        x_100 = self.up_proj(self.up_norm(x)).view(batch, frames * 2, dim)
        mask_100 = mask.repeat_interleave(2, dim=1) if mask is not None else None
        if mask_100 is not None:
            x_100 = x_100 * mask_100.unsqueeze(-1).to(x_100.dtype)
        for block in self.blocks_100hz:
            x_100 = block(x_100, mask_100)

        h = self.out_norm(x_100)
        pitch_out = self.pitch_head(h)
        log_f0_raw, voiced_logit = pitch_out[..., 0], pitch_out[..., 1]
        # Smoothly map to [65 Hz, 650 Hz].
        f0_hz = 65.0 * torch.exp(math.log(10.0) * torch.sigmoid(log_f0_raw))
        voiced_prob = torch.sigmoid(voiced_logit)

        # Generate phase-continuous harmonic + white noise STFT sources (unit RMS per bin).
        win = self.window.to(device=grid.device, dtype=torch.float32)
        s_harm = self._synthesize_harmonic_source(f0_hz, full_samples)
        s_noise = self._noise_source(batch, full_samples, grid.device)
        stft_scale = math.sqrt(float((win.square().sum()).item()))  # ~15.49
        S_harm = (
            torch.stft(
                s_harm,
                self.n_fft,
                hop_length=self.hop_length,
                win_length=self.n_fft,
                window=win,
                center=True,
                return_complex=True,
            )
            / stft_scale
        )
        S_noise = (
            torch.stft(
                s_noise,
                self.n_fft,
                hop_length=self.hop_length,
                win_length=self.n_fft,
                window=win,
                center=True,
                return_complex=True,
            )
            / stft_scale
        )

        filt = self.filter_head(h).transpose(1, 2)  # [B, 4*F, 2T]
        log_mh, p_re, p_im, log_mn = filt.chunk(4, dim=1)
        mag_h = torch.exp(log_mh.clamp(-12.0, 4.5))
        mag_n = torch.exp(log_mn.clamp(-12.0, 4.5))
        if mask_100 is not None:
            m100 = mask_100[:, None, :].to(mag_h.dtype)
            mag_h = mag_h * m100
            mag_n = mag_n * m100
        p_norm = (p_re.square() + p_im.square() + 1e-8).sqrt()
        h_re = F.pad((mag_h * p_re / p_norm).float(), (0, 1), mode="replicate")
        h_im = F.pad((mag_h * p_im / p_norm).float(), (0, 1), mode="replicate")
        m_n = F.pad(mag_n.float(), (0, 1), mode="replicate")
        v_pad = F.pad(voiced_prob.float()[:, None, :], (0, 1), mode="replicate")

        H_harm = torch.complex(h_re, h_im)
        Y = v_pad * H_harm * S_harm + m_n * S_noise
        wave = torch.istft(
            Y,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=win,
            center=True,
            length=full_samples,
        )
        if mask is not None:
            wave = wave * mask.repeat_interleave(HOP_SAMPLES, dim=1).to(wave.dtype)
        if original_samples is not None:
            if wave.shape[-1] < original_samples:
                wave = F.pad(wave, (0, original_samples - wave.shape[-1]))
            wave = wave[:, :original_samples]
        if return_aux:
            return wave, {"f0_hz": f0_hz, "voiced_logit": voiced_logit, "mask_100": mask_100}
        return wave


def vectorized_expand_spans(
    latents: torch.Tensor,
    durations: torch.Tensor,
    span_expanders: nn.ModuleList,
    frame_position: nn.Embedding,
    *,
    dur_probs_st: torch.Tensor | None = None,
    target_frames: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """100% GPU-vectorized variable-duration token expansion onto the 50 Hz frame grid.

    Uses zero Python loops over batch/tokens and zero `.tolist()` CPU-GPU syncs.
    """
    batch, k_max, dim = latents.shape
    dur_long = durations.long()
    exp_list = []
    for w in range(1, 5):
        first_pos = w * (w - 1) // 2
        pos_emb = frame_position.weight[first_pos : first_pos + w]
        exp_w = span_expanders[w - 1](latents).unflatten(-1, (w, dim)) + pos_emb
        if w < 4:
            exp_w = F.pad(exp_w, (0, 0, 0, 4 - w))
        exp_list.append(exp_w)
    all_exp = torch.stack(exp_list, dim=2)  # [B, K, 4, 4, D]

    if dur_probs_st is not None:
        token_frames = torch.einsum("bkw,bkwod->bkod", dur_probs_st.to(all_exp.dtype), all_exp)
    else:
        w_idx = (dur_long - 1).clamp(0, 3)[:, :, None, None, None].expand(-1, -1, 1, 4, dim)
        token_frames = all_exp.gather(2, w_idx).squeeze(2)  # [B, K, 4, D]

    ends = dur_long.cumsum(dim=1)  # [B, K]
    starts = ends - dur_long  # [B, K]
    total_frames = ends[:, -1]  # [B]
    t_max = int(target_frames) if target_frames is not None else int(total_frames.max().item())
    pos = torch.arange(t_max, device=latents.device, dtype=torch.long)[None, :]
    grid_mask = pos < total_frames[:, None]  # [B, T]
    tok_idx = torch.searchsorted(
        ends.contiguous(), pos.expand(batch, t_max).contiguous(), right=True
    ).clamp_max(k_max - 1)
    offset = (pos - starts.gather(1, tok_idx)).clamp(0, 3)
    flat_idx = tok_idx * 4 + offset
    grid = token_frames.reshape(batch, k_max * 4, dim).gather(1, flat_idx.unsqueeze(-1).expand(-1, -1, dim))
    grid = grid * grid_mask.unsqueeze(-1).to(grid.dtype)
    return grid, grid_mask


def batched_span_marginals_gpu(
    scores: torch.Tensor,
    counts: torch.Tensor,
    temperature: float = 0.5,
) -> torch.Tensor:
    """Differentiable batched forward-backward semi-Markov marginals entirely on GPU."""
    batch, length, _ = scores.shape
    device = scores.device
    s = scores.float() / float(temperature)
    counts_l = counts.long()
    zero = torch.zeros(batch, device=device, dtype=torch.float32)
    neg_inf = torch.full((batch,), -1e9, device=device, dtype=torch.float32)

    alpha: list[torch.Tensor] = [zero]
    for end in range(1, length + 1):
        w_max = min(4, end)
        terms = [alpha[end - w] + s[:, end - w, w - 1] for w in range(1, w_max + 1)]
        alpha.append(torch.logsumexp(torch.stack(terms, dim=-1), dim=-1))
    alpha_t = torch.stack(alpha, dim=1)  # [B, T + 1]
    log_z = alpha_t.gather(1, counts_l[:, None]).squeeze(1)  # [B]

    beta: list[torch.Tensor] = [neg_inf] * (length + 1)
    beta[length] = torch.where(counts_l == length, zero, neg_inf)
    for start in range(length - 1, -1, -1):
        w_max = min(4, length - start)
        terms = []
        for w in range(1, w_max + 1):
            valid_w = (start + w) <= counts_l
            terms.append(torch.where(valid_w, s[:, start, w - 1] + beta[start + w], neg_inf))
        val = torch.logsumexp(torch.stack(terms, dim=-1), dim=-1)
        beta[start] = torch.where(counts_l == start, zero, torch.where(start < counts_l, val, neg_inf))
    beta_t = torch.stack(beta, dim=1)  # [B, T + 1]

    cols = []
    pos_grid = torch.arange(length, device=device, dtype=torch.long)[None, :]
    for w in range(1, 5):
        c = length - w + 1
        if c <= 0:
            cols.append(torch.zeros(batch, length, device=device, dtype=torch.float32))
            continue
        valid_e = (pos_grid[:, :c] + w) <= counts_l[:, None]
        log_p = alpha_t[:, :c] + s[:, :c, w - 1] + beta_t[:, w : w + c] - log_z[:, None]
        p_w = torch.where(valid_e, log_p.clamp(-40.0, 0.0).exp(), torch.zeros_like(log_p))
        if w > 1:
            p_w = F.pad(p_w, (0, w - 1))
        cols.append(p_w)
    return torch.stack(cols, dim=-1)


class ImplicitDurationModule(nn.Module):
    """Built-in decoder module predicting token durations implicitly and expanding on GPU."""

    def __init__(self, dim: int = 320, window_radius: int = 32):
        super().__init__()
        self.dim = int(dim)
        self.in_norm = nn.RMSNorm(dim, eps=1e-6)
        self.blocks = nn.ModuleList(
            [
                ConvNeXtBlock1d(dim, dim * 2, kernel_size=5),
                SlidingWindowAttentionBlock(dim, heads=4, window_radius=window_radius),
                ConvNeXtBlock1d(dim, dim * 2, kernel_size=5),
            ]
        )
        self.dur_head = nn.Sequential(
            nn.RMSNorm(dim, eps=1e-6),
            nn.Linear(dim, dim // 2),
            nn.SiLU(),
            nn.Linear(dim // 2, 4),
        )
        self.span_expanders = nn.ModuleList([nn.Linear(dim, w * dim) for w in range(1, 5)])
        self.frame_position = nn.Embedding(10, dim)
        nn.init.normal_(self.frame_position.weight, std=0.02)

    def predict_durations(
        self,
        latents: torch.Tensor,
        token_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.in_norm(latents)
        if token_mask is not None:
            h = h * token_mask.unsqueeze(-1).to(h.dtype)
        for blk in self.blocks:
            h = blk(h, token_mask)
        dur_logits = self.dur_head(h)  # [B, K, 4]
        dur_probs = F.softmax(dur_logits.float(), dim=-1)
        pred_durations = dur_logits.argmax(dim=-1) + 1  # [B, K] in 1..4
        if token_mask is not None:
            pred_durations = pred_durations.masked_fill(~token_mask.bool(), 0)
        return dur_logits, dur_probs, pred_durations

    def forward(
        self,
        latents: torch.Tensor,
        token_mask: torch.Tensor | None = None,
        *,
        durations: torch.Tensor | None = None,
        target_frames: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dur_logits, dur_probs, pred_durations = self.predict_durations(latents, token_mask)
        used_durations = durations if durations is not None else pred_durations
        used_oh = F.one_hot((used_durations.long() - 1).clamp(0, 3), 4).float()
        dur_probs_st = dur_probs + (used_oh - dur_probs).detach()
        if token_mask is not None:
            dur_probs_st = dur_probs_st * token_mask.unsqueeze(-1).float()
        grid, grid_mask = vectorized_expand_spans(
            latents,
            used_durations,
            self.span_expanders,
            self.frame_position,
            dur_probs_st=dur_probs_st,
            target_frames=target_frames,
        )
        return grid, grid_mask, dur_logits, pred_durations


class VocosNeuralDecoder(nn.Module):
    """50 Hz -> 100 Hz ConvNeXt + Sliding-Window RoPE Attention + Vocos iSTFT + 16 kHz refiner."""

    def __init__(
        self,
        dim: int = 320,
        n_fft: int = 640,
        hop_length: int = 160,
        window_radius: int = 32,
        use_waveform_refiner: bool = True,
        implicit_duration: bool = False,
    ):
        super().__init__()
        self.dim = int(dim)
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.freq_bins = n_fft // 2 + 1
        self.use_waveform_refiner = bool(use_waveform_refiner)
        self.implicit_duration_module = (
            ImplicitDurationModule(dim=dim, window_radius=window_radius) if implicit_duration else None
        )

        self.in_norm = nn.RMSNorm(dim, eps=1e-6)
        self.blocks_50hz = nn.ModuleList(
            [
                ConvNeXtBlock1d(dim, dim * 3, kernel_size=7),
                ConvNeXtBlock1d(dim, dim * 3, kernel_size=7),
                SlidingWindowAttentionBlock(dim, heads=4, window_radius=window_radius),
                ConvNeXtBlock1d(dim, dim * 3, kernel_size=7),
                ConvNeXtBlock1d(dim, dim * 3, kernel_size=7),
                SlidingWindowAttentionBlock(dim, heads=4, window_radius=window_radius),
                ConvNeXtBlock1d(dim, dim * 3, kernel_size=7),
            ]
        )
        # 50 Hz -> 100 Hz sub-pixel upsampling (2x)
        self.up_norm = nn.RMSNorm(dim, eps=1e-6)
        self.up_proj = nn.Linear(dim, 2 * dim, bias=False)
        self.blocks_100hz = nn.ModuleList(
            [
                ConvNeXtBlock1d(dim, dim * 2, kernel_size=7),
                ConvNeXtBlock1d(dim, dim * 2, kernel_size=7),
                ConvNeXtBlock1d(dim, dim * 2, kernel_size=7),
                ConvNeXtBlock1d(dim, dim * 2, kernel_size=7),
            ]
        )
        self.out_norm = nn.RMSNorm(dim, eps=1e-6)
        # Predict log-magnitude and unit-phase (cos, sin) per frequency bin.
        self.istft_head = nn.Linear(dim, 3 * self.freq_bins)
        nn.init.normal_(self.istft_head.weight, std=0.02)
        nn.init.zeros_(self.istft_head.bias)
        with torch.no_grad():
            self.istft_head.bias[: self.freq_bins].fill_(-1.5)
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)

        if self.use_waveform_refiner:
            self.wave_refiner = nn.Sequential(
                nn.Conv1d(1, 16, kernel_size=7, padding=3, bias=False),
                nn.SiLU(),
                nn.Conv1d(16, 16, kernel_size=5, padding=2, bias=False),
                nn.SiLU(),
                nn.Conv1d(16, 1, kernel_size=3, padding=1, bias=False),
            )
            nn.init.zeros_(self.wave_refiner[-1].weight)

    def forward(
        self,
        grid: torch.Tensor,
        mask: torch.Tensor | None = None,
        original_samples: int | None = None,
    ) -> torch.Tensor:
        batch, frames, dim = grid.shape
        x = self.in_norm(grid)
        if mask is not None:
            x = x * mask.unsqueeze(-1).to(x.dtype)
        for block in self.blocks_50hz:
            x = block(x, mask)

        x_100 = self.up_proj(self.up_norm(x)).view(batch, frames * 2, dim)
        mask_100 = mask.repeat_interleave(2, dim=1) if mask is not None else None
        if mask_100 is not None:
            x_100 = x_100 * mask_100.unsqueeze(-1).to(x_100.dtype)
        for block in self.blocks_100hz:
            x_100 = block(x_100, mask_100)

        spec_params = self.istft_head(self.out_norm(x_100)).transpose(1, 2)  # [B, 3*F, 2T]
        log_mag, p_re, p_im = spec_params.chunk(3, dim=1)
        max_log_mag = 5.5 if self.implicit_duration_module is not None else 4.5
        mag = torch.exp(log_mag.clamp(-12.0, max_log_mag))
        if mask_100 is not None:
            mag = mag * mask_100[:, None, :].to(mag.dtype)
        phase_eps = 1e-4 if self.implicit_duration_module is not None else 1e-8
        norm = (p_re.square() + p_im.square() + phase_eps).sqrt()
        spec = torch.complex((mag * p_re / norm).float(), (mag * p_im / norm).float())
        # center=True iSTFT for length = frames * 320 expects 2*frames + 1 frames.
        spec = F.pad(spec, (0, 1), mode="replicate")
        full_samples = frames * HOP_SAMPLES
        wave = torch.istft(
            spec,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.window.to(device=grid.device, dtype=torch.float32),
            center=True,
            length=full_samples,
        )
        if self.use_waveform_refiner:
            wave = wave + self.wave_refiner(wave.unsqueeze(1)).squeeze(1)
        if mask is not None:
            wave = wave * mask.repeat_interleave(HOP_SAMPLES, dim=1).to(wave.dtype)
        if original_samples is not None:
            if wave.shape[-1] < original_samples:
                wave = F.pad(wave, (0, original_samples - wave.shape[-1]))
            wave = wave[:, :original_samples]
        return wave

    def decode_tokens(
        self,
        latents: torch.Tensor,
        token_mask: torch.Tensor | None = None,
        *,
        durations: torch.Tensor | None = None,
        original_samples: int | None = None,
        target_frames: int | None = None,
        grid_correction: torch.Tensor | None = None,
        return_aux: bool = False,
    ):
        if self.implicit_duration_module is None:
            raise RuntimeError("decode_tokens requires implicit_duration=True on the decoder")
        grid, grid_mask, dur_logits, pred_durations = self.implicit_duration_module(
            latents,
            token_mask=token_mask,
            durations=durations,
            target_frames=target_frames,
        )
        if grid_correction is not None:
            grid = grid + grid_correction
        wave = self.forward(grid, grid_mask, original_samples=original_samples)
        if return_aux:
            return wave, {
                "grid": grid,
                "grid_mask": grid_mask,
                "dur_logits": dur_logits,
                "pred_durations": pred_durations,
            }
        return wave


class DualResVocosDecoder(nn.Module):
    """50 Hz -> 100 Hz Vocos (n_fft=640, hop=160) with 100 Hz RoPE-Attention + 500 Hz (n_fft=128, hop=32) transient iSTFT."""

    def __init__(self, dim: int = 320, window_radius: int = 32, implicit_duration: bool = False):
        super().__init__()
        self.dim = int(dim)
        self.n_fft = 640
        self.hop_length = 160
        self.freq_bins = self.n_fft // 2 + 1
        self.implicit_duration_module = (
            ImplicitDurationModule(dim=dim, window_radius=window_radius) if implicit_duration else None
        )

        self.in_norm = nn.RMSNorm(dim, eps=1e-6)
        self.blocks_50hz = nn.ModuleList(
            [
                ConvNeXtBlock1d(dim, dim * 3, kernel_size=7),
                ConvNeXtBlock1d(dim, dim * 3, kernel_size=7),
                SlidingWindowAttentionBlock(dim, heads=4, window_radius=window_radius),
                ConvNeXtBlock1d(dim, dim * 3, kernel_size=7),
                ConvNeXtBlock1d(dim, dim * 3, kernel_size=7),
                SlidingWindowAttentionBlock(dim, heads=4, window_radius=window_radius),
                ConvNeXtBlock1d(dim, dim * 3, kernel_size=7),
            ]
        )
        self.up_norm = nn.RMSNorm(dim, eps=1e-6)
        self.up_proj = nn.Linear(dim, 2 * dim, bias=False)
        self.blocks_100hz = nn.ModuleList(
            [
                ConvNeXtBlock1d(dim, dim * 2, kernel_size=7),
                ConvNeXtBlock1d(dim, dim * 2, kernel_size=7),
                SlidingWindowAttentionBlock(dim, heads=4, window_radius=window_radius * 2),
                ConvNeXtBlock1d(dim, dim * 2, kernel_size=7),
                ConvNeXtBlock1d(dim, dim * 2, kernel_size=7),
                ConvNeXtBlock1d(dim, dim * 2, kernel_size=7),
            ]
        )
        self.out_norm = nn.RMSNorm(dim, eps=1e-6)
        self.istft_head = nn.Linear(dim, 3 * self.freq_bins)
        nn.init.normal_(self.istft_head.weight, std=0.02)
        nn.init.zeros_(self.istft_head.bias)
        with torch.no_grad():
            self.istft_head.bias[: self.freq_bins].fill_(-1.5)
        self.register_buffer("window", torch.hann_window(self.n_fft), persistent=False)

        # Zero-initialized 500 Hz (2 ms hop) residual iSTFT for crisp stop-consonants & glottal edges.
        self.trans_dim = 64
        self.up_500 = nn.Linear(dim, 5 * self.trans_dim, bias=False)
        self.blocks_500 = nn.ModuleList(
            [
                ConvNeXtBlock1d(self.trans_dim, self.trans_dim * 2, kernel_size=7),
                ConvNeXtBlock1d(self.trans_dim, self.trans_dim * 2, kernel_size=7),
            ]
        )
        self.norm_500 = nn.RMSNorm(self.trans_dim, eps=1e-6)
        self.head_128 = nn.Linear(self.trans_dim, 2 * 65)
        nn.init.zeros_(self.head_128.weight)
        nn.init.zeros_(self.head_128.bias)
        if implicit_duration:
            # Zero-mean complex STFT residual must not carry a constant 500 Hz buzz bias
            # (which otherwise causes massive silence-frame log-mel gradient spikes).
            self.head_128.bias.requires_grad_(False)
        self.register_buffer("window_128", torch.hann_window(128), persistent=False)

    def forward(
        self,
        grid: torch.Tensor,
        mask: torch.Tensor | None = None,
        original_samples: int | None = None,
    ) -> torch.Tensor:
        batch, frames, dim = grid.shape
        full_samples = frames * HOP_SAMPLES
        x = self.in_norm(grid)
        if mask is not None:
            x = x * mask.unsqueeze(-1).to(x.dtype)
        for block in self.blocks_50hz:
            x = block(x, mask)

        x_100 = self.up_proj(self.up_norm(x)).view(batch, frames * 2, dim)
        mask_100 = mask.repeat_interleave(2, dim=1) if mask is not None else None
        if mask_100 is not None:
            x_100 = x_100 * mask_100.unsqueeze(-1).to(x_100.dtype)
        for block in self.blocks_100hz:
            x_100 = block(x_100, mask_100)
        h_100 = self.out_norm(x_100)

        spec_params = self.istft_head(h_100).transpose(1, 2)
        log_mag, p_re, p_im = spec_params.chunk(3, dim=1)
        max_log_mag = 5.5 if self.implicit_duration_module is not None else 4.5
        mag = torch.exp(log_mag.clamp(-12.0, max_log_mag))
        if mask_100 is not None:
            mag = mag * mask_100[:, None, :].to(mag.dtype)
        phase_eps = 1e-4 if self.implicit_duration_module is not None else 1e-8
        norm = (p_re.square() + p_im.square() + phase_eps).sqrt()
        spec = F.pad(
            torch.complex((mag * p_re / norm).float(), (mag * p_im / norm).float()), (0, 1), mode="replicate"
        )
        wave = torch.istft(
            spec,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.window.to(device=grid.device, dtype=torch.float32),
            center=True,
            length=full_samples,
        )

        # 500 Hz transient residual
        x_500 = self.up_500(h_100).view(batch, frames * 10, self.trans_dim)
        mask_500 = mask.repeat_interleave(10, dim=1) if mask is not None else None
        if mask_500 is not None:
            x_500 = x_500 * mask_500.unsqueeze(-1).to(x_500.dtype)
        for block in self.blocks_500:
            x_500 = block(x_500, mask_500)
        ri = self.head_128(self.norm_500(x_500)).transpose(1, 2)
        re, im = ri.chunk(2, dim=1)
        if mask_500 is not None:
            m5 = mask_500[:, None, :].to(re.dtype)
            re = re * m5
            im = im * m5
        spec_128 = F.pad(torch.complex(re.float(), im.float()), (0, 1), mode="replicate")
        wave = wave + torch.istft(
            spec_128,
            n_fft=128,
            hop_length=32,
            win_length=128,
            window=self.window_128.to(device=grid.device, dtype=torch.float32),
            center=True,
            length=full_samples,
        )
        if mask is not None:
            wave = wave * mask.repeat_interleave(HOP_SAMPLES, dim=1).to(wave.dtype)
        if original_samples is not None:
            if wave.shape[-1] < original_samples:
                wave = F.pad(wave, (0, original_samples - wave.shape[-1]))
            wave = wave[:, :original_samples]
        return wave

    def decode_tokens(
        self,
        latents: torch.Tensor,
        token_mask: torch.Tensor | None = None,
        *,
        durations: torch.Tensor | None = None,
        original_samples: int | None = None,
        target_frames: int | None = None,
        grid_correction: torch.Tensor | None = None,
        return_aux: bool = False,
    ):
        if self.implicit_duration_module is None:
            raise RuntimeError("decode_tokens requires implicit_duration=True on the decoder")
        grid, grid_mask, dur_logits, pred_durations = self.implicit_duration_module(
            latents,
            token_mask=token_mask,
            durations=durations,
            target_frames=target_frames,
        )
        if grid_correction is not None:
            grid = grid + grid_correction
        wave = self.forward(grid, grid_mask, original_samples=original_samples)
        if return_aux:
            return wave, {
                "grid": grid,
                "grid_mask": grid_mask,
                "dur_logits": dur_logits,
                "pred_durations": pred_durations,
            }
        return wave


class ComplexDualResDecoder(nn.Module):
    """Phase-coherent direct complex-STFT Dual-Res Decoder (100 Hz 640-FFT + 500 Hz 128-FFT, no polar singularities)."""

    def __init__(self, dim: int = 320, window_radius: int = 32, implicit_duration: bool = False):
        super().__init__()
        self.dim = int(dim)
        self.n_fft = 640
        self.hop_length = 160
        self.freq_bins = self.n_fft // 2 + 1
        self.implicit_duration_module = (
            ImplicitDurationModule(dim=dim, window_radius=window_radius) if implicit_duration else None
        )
        self.in_norm = nn.RMSNorm(dim, eps=1e-6)
        self.blocks_50hz = nn.ModuleList(
            [
                ConvNeXtBlock1d(dim, dim * 3, kernel_size=7),
                ConvNeXtBlock1d(dim, dim * 3, kernel_size=7),
                SlidingWindowAttentionBlock(dim, heads=4, window_radius=window_radius),
                ConvNeXtBlock1d(dim, dim * 3, kernel_size=7),
                ConvNeXtBlock1d(dim, dim * 3, kernel_size=7),
                SlidingWindowAttentionBlock(dim, heads=4, window_radius=window_radius),
                ConvNeXtBlock1d(dim, dim * 3, kernel_size=7),
            ]
        )
        self.up_norm = nn.RMSNorm(dim, eps=1e-6)
        self.up_proj = nn.Linear(dim, 2 * dim, bias=False)
        self.blocks_100hz = nn.ModuleList(
            [
                ConvNeXtBlock1d(dim, dim * 2, kernel_size=7),
                ConvNeXtBlock1d(dim, dim * 2, kernel_size=7),
                SlidingWindowAttentionBlock(dim, heads=4, window_radius=window_radius * 2),
                ConvNeXtBlock1d(dim, dim * 2, kernel_size=7),
                ConvNeXtBlock1d(dim, dim * 2, kernel_size=7),
                ConvNeXtBlock1d(dim, dim * 2, kernel_size=7),
            ]
        )
        self.out_norm = nn.RMSNorm(dim, eps=1e-6)
        self.istft_head = nn.Linear(dim, 2 * self.freq_bins)
        nn.init.normal_(self.istft_head.weight, std=0.01)
        nn.init.zeros_(self.istft_head.bias)
        self.register_buffer("window", torch.hann_window(self.n_fft), persistent=False)

        self.trans_dim = 64
        self.up_500 = nn.Linear(dim, 5 * self.trans_dim, bias=False)
        self.blocks_500 = nn.ModuleList(
            [
                ConvNeXtBlock1d(self.trans_dim, self.trans_dim * 2, kernel_size=7),
                ConvNeXtBlock1d(self.trans_dim, self.trans_dim * 2, kernel_size=7),
            ]
        )
        self.norm_500 = nn.RMSNorm(self.trans_dim, eps=1e-6)
        self.head_128 = nn.Linear(self.trans_dim, 2 * 65)
        nn.init.zeros_(self.head_128.weight)
        nn.init.zeros_(self.head_128.bias)
        if implicit_duration:
            # Zero-mean complex STFT residual must not carry a constant 500 Hz buzz bias
            # (which otherwise causes massive silence-frame log-mel gradient spikes).
            self.head_128.bias.requires_grad_(False)
        self.register_buffer("window_128", torch.hann_window(128), persistent=False)

    def forward(
        self,
        grid: torch.Tensor,
        mask: torch.Tensor | None = None,
        original_samples: int | None = None,
    ) -> torch.Tensor:
        batch, frames, dim = grid.shape
        x = self.in_norm(grid)
        if mask is not None:
            x = x * mask.unsqueeze(-1).to(x.dtype)
        for block in self.blocks_50hz:
            x = block(x, mask)

        x_100 = self.up_proj(self.up_norm(x)).view(batch, frames * 2, dim)
        mask_100 = mask.repeat_interleave(2, dim=1) if mask is not None else None
        if mask_100 is not None:
            x_100 = x_100 * mask_100.unsqueeze(-1).to(x_100.dtype)
        for block in self.blocks_100hz:
            x_100 = block(x_100, mask_100)

        ri_100 = self.istft_head(self.out_norm(x_100)).transpose(1, 2)
        re_100, im_100 = ri_100.chunk(2, dim=1)
        if mask_100 is not None:
            m100 = mask_100[:, None, :].to(re_100.dtype)
            re_100 = re_100 * m100
            im_100 = im_100 * m100
        spec = F.pad(torch.complex(re_100.float(), im_100.float()), (0, 1), mode="replicate")
        full_samples = frames * HOP_SAMPLES
        wave = torch.istft(
            spec,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.window.to(device=grid.device, dtype=torch.float32),
            center=True,
            length=full_samples,
        )

        x_500 = self.up_500(x_100).view(batch, frames * 10, self.trans_dim)
        mask_500 = mask.repeat_interleave(10, dim=1) if mask is not None else None
        if mask_500 is not None:
            x_500 = x_500 * mask_500.unsqueeze(-1).to(x_500.dtype)
        for block in self.blocks_500:
            x_500 = block(x_500, mask_500)
        ri_500 = self.head_128(self.norm_500(x_500)).transpose(1, 2)
        re_500, im_500 = ri_500.chunk(2, dim=1)
        if mask_500 is not None:
            m5 = mask_500[:, None, :].to(re_500.dtype)
            re_500 = re_500 * m5
            im_500 = im_500 * m5
        spec_128 = F.pad(torch.complex(re_500.float(), im_500.float()), (0, 1), mode="replicate")
        wave = wave + torch.istft(
            spec_128,
            n_fft=128,
            hop_length=32,
            win_length=128,
            window=self.window_128.to(device=grid.device, dtype=torch.float32),
            center=True,
            length=full_samples,
        )
        if mask is not None:
            wave = wave * mask.repeat_interleave(HOP_SAMPLES, dim=1).to(wave.dtype)
        if original_samples is not None:
            if wave.shape[-1] < original_samples:
                wave = F.pad(wave, (0, original_samples - wave.shape[-1]))
            wave = wave[:, :original_samples]
        return wave

    def decode_tokens(
        self,
        latents: torch.Tensor,
        token_mask: torch.Tensor | None = None,
        *,
        durations: torch.Tensor | None = None,
        original_samples: int | None = None,
        target_frames: int | None = None,
        grid_correction: torch.Tensor | None = None,
        return_aux: bool = False,
    ):
        if self.implicit_duration_module is None:
            raise RuntimeError("decode_tokens requires implicit_duration=True on the decoder")
        grid, grid_mask, dur_logits, pred_durations = self.implicit_duration_module(
            latents,
            token_mask=token_mask,
            durations=durations,
            target_frames=target_frames,
        )
        if grid_correction is not None:
            grid = grid + grid_correction
        wave = self.forward(grid, grid_mask, original_samples=original_samples)
        if return_aux:
            return wave, {
                "grid": grid,
                "grid_mask": grid_mask,
                "dur_logits": dur_logits,
                "pred_durations": pred_durations,
            }
        return wave


class LaplacianVocos500Decoder(nn.Module):
    """50 Hz -> 500 Hz band-orthogonal Laplacian iSTFT + F0-locked WaveHarmonicExciter + Snake refiner.

    Adapts the +12.6 dB SI-SDR LaplacianV3Decoder architecture to an arbitrary-length
    50 Hz adaptive frame grid (exact integer rates 100 / 250 / 500 Hz for every T >= 1).
    """

    def __init__(self, dim: int = 256, window_radius: int = 32):
        super().__init__()
        self.dim = int(dim)
        self.dec_dim = max(64, dim // 2)  # 128 when dim=256
        self.rate_mult = 10  # 50 Hz -> 500 Hz (hop=32, 2 ms resolution)

        self.in_norm = nn.RMSNorm(dim, eps=1e-6)
        self.blocks_50hz = nn.ModuleList(
            [
                ConvNeXtBlock1d(dim, dim * 3, kernel_size=7),
                ConvNeXtBlock1d(dim, dim * 3, kernel_size=7),
                SlidingWindowAttentionBlock(dim, heads=4, window_radius=window_radius),
                ConvNeXtBlock1d(dim, dim * 3, kernel_size=7),
                SlidingWindowAttentionBlock(dim, heads=4, window_radius=window_radius),
            ]
        )
        self.trunk_norm = nn.RMSNorm(dim, eps=1e-6)
        self.up = nn.Linear(dim, self.rate_mult * self.dec_dim, bias=False)

        # Stage 0: 100 Hz (hop=160, 0 - 2.2 kHz, exact 2 frames per 20 ms)
        self.block_100 = DilatedContextBlock(self.dec_dim, self.dec_dim, kernel_size=5, dilation=2)
        self.norm_100 = nn.RMSNorm(self.dec_dim)
        self.head_100 = BandLimitedISTFTHead(self.dec_dim, n_fft=512, hop_length=160, lo_hz=0.0, hi_hz=2200.0)

        # Stage 1: 250 Hz (hop=64, 1.8 - 4.9 kHz, exact 5 frames per 20 ms)
        self.block_250 = DilatedContextBlock(self.dec_dim, self.dec_dim, kernel_size=7, dilation=2)
        self.norm_250 = nn.RMSNorm(self.dec_dim)
        self.head_250 = BandLimitedISTFTHead(
            self.dec_dim, n_fft=512, hop_length=64, lo_hz=1800.0, hi_hz=4900.0
        )

        # Stage 2: 500 Hz harmonic/transient residual + WaveHarmonicExciter (2-8 kHz)
        self.up_mix = MultiScaleUpsampleMix(self.dec_dim, hidden=max(32, self.dec_dim // 2))
        self.feature_jitter_std = 0.012
        self.blocks_500 = nn.ModuleList(
            [
                LocalBlock(self.dec_dim, 2 * self.dec_dim, kernel_size=7),
                LocalBlock(self.dec_dim, 2 * self.dec_dim, kernel_size=7),
            ]
        )
        self.context_blocks_500 = nn.ModuleList(
            [DilatedContextBlock(self.dec_dim, self.dec_dim, kernel_size=7, dilation=d) for d in (2, 6, 18)]
        )
        self.out_norm = nn.RMSNorm(self.dec_dim)
        self.wave_exciter = WaveHarmonicExciter(self.dec_dim, n_fft=512, hop_length=64, lo_hz=2000.0)
        self.harmonic_istft = HarmonicISTFT512Head(self.dec_dim, n_fft=512, hop_length=64)
        self.istft_500 = ScaledISTFTHead(self.dec_dim, n_fft=128, hop_length=32)
        self.mag_gate_128 = nn.Linear(self.dec_dim, 65)
        nn.init.zeros_(self.mag_gate_128.weight)
        nn.init.zeros_(self.mag_gate_128.bias)
        self.waveform_refiner = HarmonicWaveformRefiner(self.dec_dim, channels=16)

    @staticmethod
    def _fft_lowpass_2200(waveform: torch.Tensor) -> torch.Tensor:
        n = waveform.shape[-1]
        freqs = torch.fft.rfftfreq(n, d=1.0 / float(SAMPLE_RATE), device=waveform.device)
        t = ((freqs - 2000.0) / 400.0).clamp(0.0, 1.0)
        mask = 0.5 * (1.0 + torch.cos(torch.pi * t))
        return torch.fft.irfft(torch.fft.rfft(waveform.float(), dim=-1) * mask, n=n, dim=-1)

    def forward(
        self,
        grid: torch.Tensor,
        mask: torch.Tensor | None = None,
        original_samples: int | None = None,
        *,
        return_pyramid: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, frames, _ = grid.shape
        full_samples = frames * HOP_SAMPLES
        x = self.in_norm(grid)
        if mask is not None:
            x = x * mask.unsqueeze(-1).to(x.dtype)
        for block in self.blocks_50hz:
            x = block(x, mask)
        h_tok = self.trunk_norm(x)

        n_500 = frames * self.rate_mult
        mask_500 = mask.repeat_interleave(self.rate_mult, dim=1) if mask is not None else None
        x_500_raw = self.up(h_tok).reshape(batch, n_500, self.dec_dim)
        if mask_500 is not None:
            x_500_raw = x_500_raw * mask_500.unsqueeze(-1).to(x_500_raw.dtype)

        # Stage 0: 100 Hz (0 - 2.2 kHz)
        mask_100 = mask.repeat_interleave(2, dim=1) if mask is not None else None
        h_100 = F.avg_pool1d(x_500_raw.transpose(1, 2), kernel_size=5, stride=5).transpose(1, 2)
        h_100 = self.block_100(h_100, mask_100)
        x_0 = self.head_100(self.norm_100(h_100), full_samples)

        # Stage 1: 250 Hz (1.8 - 4.9 kHz)
        mask_250 = mask.repeat_interleave(5, dim=1) if mask is not None else None
        h_100_up = F.interpolate(
            h_100.transpose(1, 2), size=frames * 5, mode="linear", align_corners=False
        ).transpose(1, 2)
        h_250 = (
            F.avg_pool1d(x_500_raw.transpose(1, 2), kernel_size=2, stride=2).transpose(1, 2) + 0.5 * h_100_up
        )
        h_250 = self.block_250(h_250, mask_250)
        dx_1 = self.head_250(self.norm_250(h_250), full_samples)
        x_1 = x_0 + dx_1

        # Stage 2: 500 Hz full-band + harmonic exciter + Snake waveform refiner
        x_500 = x_500_raw + 0.25 * h_250.repeat_interleave(2, dim=1)
        x_500 = self.up_mix(
            x_500,
            mask_500hz=mask_500,
            feature_jitter_std=self.feature_jitter_std if self.training else 0.0,
        )
        for blk in self.blocks_500:
            x_500 = blk(x_500, mask_500)
        for cblk in self.context_blocks_500:
            x_500 = cblk(x_500, mask_500)
        normed = self.out_norm(x_500)

        ri = self.istft_500.head(normed).transpose(1, 2)
        re, im = ri.chunk(2, dim=1)
        scale = torch.exp(self.istft_500.log_bin_scale.clamp(-8.0, 4.0)) * torch.exp(
            self.mag_gate_128(normed).transpose(1, 2).clamp(-4.0, 4.0)
        )
        spec_128 = torch.complex((re * scale).float(), (im * scale).float())
        wave_128 = torch.istft(
            F.pad(spec_128, (0, 1)),
            n_fft=128,
            hop_length=32,
            win_length=128,
            window=self.istft_500.window,
            center=True,
            length=full_samples,
        )
        wave_512 = self.harmonic_istft(x_500, full_samples)
        wave_base = x_1 + wave_512 + wave_128
        low_ref = self._fft_lowpass_2200(wave_base.detach())
        wave_exc = self.wave_exciter(low_ref, normed, full_samples)
        wave = self.waveform_refiner(wave_base + wave_exc, x_500)

        if mask is not None:
            smask = mask.repeat_interleave(HOP_SAMPLES, dim=1).to(wave.dtype)
            wave = wave * smask
            x_0 = x_0 * smask
            x_1 = x_1 * smask
        if original_samples is not None:
            if wave.shape[-1] < original_samples:
                pad_n = original_samples - wave.shape[-1]
                wave = F.pad(wave, (0, pad_n))
                x_0 = F.pad(x_0, (0, pad_n))
                x_1 = F.pad(x_1, (0, pad_n))
            wave = wave[:, :original_samples]
            x_0 = x_0[:, :original_samples]
            x_1 = x_1[:, :original_samples]
        if return_pyramid:
            return wave, x_0, x_1
        return wave


class NeuralAdaptiveCodec(nn.Module):
    """Variable-rate (12.5-50 Hz) neural speech codec with continuous and discrete bottlenecks."""

    decoder_kind = NEURAL_ADAPTIVE_KIND
    receiver_span_routing = True

    def __init__(
        self,
        *,
        dim: int = 320,
        base_channels: int = 32,
        quantizer_kind: str = "ema_rvq",
        decoder_type: str = "vocos",
        code_dim: int = 32,
        enc_n_fft: int = 512,
        use_rotation_ste: bool = True,
        target_token_hz: float = 37.5,
        rate_mode: str = "adaptive",
        window_radius: int = 32,
        merge_tolerance: float = 0.25,
        use_waveform_refiner: bool = False,
        normalize_packet_level: bool = True,
        packet_max_hz: float | None = 37.5,
        implicit_duration: bool = False,
        enc_complex_stft: bool = False,
        router_kind: str = "mel_probe",
    ):
        super().__init__()
        if quantizer_kind not in ("continuous", "duration_ema_rvq", "ema_rvq", "simvq_rvq", "ifsq7", "bsq14"):
            raise ValueError(f"unknown quantizer_kind={quantizer_kind!r}")
        if decoder_type not in (
            "complex_dual_res",
            "dual_res_vocos",
            "nsf_vocos",
            "laplacian500",
            "hifigan",
            "vocos",
        ):
            raise ValueError(f"unknown decoder_type={decoder_type!r}")
        if implicit_duration and decoder_type not in (
            "complex_dual_res",
            "dual_res_vocos",
            "hifigan",
            "vocos",
        ):
            raise ValueError(
                f"implicit_duration=True requires decoder_type in ('complex_dual_res', 'dual_res_vocos', 'hifigan', 'vocos'), got {decoder_type!r}"
            )
        if router_kind not in ("mel_probe", "latent_rd"):
            raise ValueError(f"unknown router_kind={router_kind!r}")
        self.dim = int(dim)
        self.base_channels = int(base_channels)
        self.quantizer_kind = str(quantizer_kind)
        self.decoder_type = str(decoder_type)
        self.code_dim = int(code_dim)
        self.enc_n_fft = int(enc_n_fft)
        self.enc_complex_stft = bool(enc_complex_stft)
        self.router_kind = str(router_kind)
        self.use_rotation_ste = bool(use_rotation_ste)
        self.target_token_hz = float(target_token_hz)
        self.rate_mode = str(rate_mode)
        self.window_radius = int(window_radius)
        self.use_waveform_refiner = bool(use_waveform_refiner)
        self.normalize_packet_level = bool(normalize_packet_level)
        self.packet_max_hz = packet_max_hz
        self.implicit_duration = bool(implicit_duration)
        self.frames_per_token = 4
        self.token_samples = HOP_SAMPLES * self.frames_per_token
        self.codebook_size = 0 if quantizer_kind == "continuous" else 16_384

        self.encoder = AcousticEncoder50Hz(
            dim=dim,
            base_channels=base_channels,
            window_radius=window_radius,
            enc_n_fft=enc_n_fft,
            enc_complex_stft=self.enc_complex_stft,
        )

        # Duration-aware ordered span encoders: width w -> Linear(w * dim, dim).
        self.span_encoders = nn.ModuleList([nn.Linear(w * dim, dim) for w in range(1, 5)])
        self.span_norms = nn.ModuleList([nn.RMSNorm(dim, eps=1e-6) for _ in range(4)])
        self.duration_embedding = nn.Embedding(4, dim)
        nn.init.normal_(self.duration_embedding.weight, std=0.02)

        if quantizer_kind == "continuous":
            self.quantizer = ContinuousBottleneck(dim=dim, code_dim=code_dim)
        elif quantizer_kind == "duration_ema_rvq":
            self.quantizer = DurationSpecializedEMARVQ14Bit(
                dim=dim, code_dim=code_dim, use_rotation_ste=use_rotation_ste
            )
        elif quantizer_kind == "ema_rvq":
            self.quantizer = EMARVQ14Bit(dim=dim, code_dim=code_dim, use_rotation_ste=use_rotation_ste)
        elif quantizer_kind == "simvq_rvq":
            self.quantizer = SimVQRVQ14Bit(dim=dim, code_dim=code_dim)
        elif quantizer_kind == "ifsq7":
            self.quantizer = IFSQ7Dim14Bit(dim=dim)
        else:
            self.quantizer = BSQ14Bit(dim=dim)

        # When implicit_duration=True, span_expanders and frame_position live inside self.decoder.implicit_duration_module.
        if not self.implicit_duration:
            self.span_expanders = nn.ModuleList([nn.Linear(dim, w * dim) for w in range(1, 5)])
            self.frame_position = nn.Embedding(10, dim)
            nn.init.normal_(self.frame_position.weight, std=0.02)

        # Lightweight acoustic probe (legacy mel_probe router) + learned frame importance.
        self.n_probe_mels = 40
        if self.router_kind == "mel_probe":
            probe_unit_sum = quantizer_kind == "continuous"
            self.register_buffer(
                "probe_mel_fb",
                _mel_filterbank_50hz(512, self.n_probe_mels, unit_sum=probe_unit_sum),
                persistent=False,
            )
            self.register_buffer("probe_window", torch.hann_window(512), persistent=False)
            self.mel_probe = nn.Sequential(
                nn.RMSNorm(dim, eps=1e-6),
                nn.Linear(dim, dim // 2),
                nn.SiLU(),
                nn.Linear(dim // 2, self.n_probe_mels),
            )
        # Named `span_score` so existing diagnostic tools detect the learned segment scorer.
        self.span_score = nn.Sequential(
            nn.RMSNorm(dim, eps=1e-6),
            nn.Linear(dim, dim // 4),
            nn.SiLU(),
            nn.Linear(dim // 4, 1),
        )
        nn.init.zeros_(self.span_score[-1].weight)
        nn.init.zeros_(self.span_score[-1].bias)

        self.register_buffer("route_threshold", torch.tensor(0.0))
        self.register_buffer("merge_tolerance", torch.tensor(float(merge_tolerance)))
        self.register_buffer("retained_fraction_ema", torch.tensor(target_token_hz / 50.0))

        if self.decoder_type == "complex_dual_res":
            self.decoder = ComplexDualResDecoder(
                dim=dim, window_radius=window_radius, implicit_duration=self.implicit_duration
            )
        elif self.decoder_type == "dual_res_vocos":
            self.decoder = DualResVocosDecoder(
                dim=dim, window_radius=window_radius, implicit_duration=self.implicit_duration
            )
        elif self.decoder_type == "nsf_vocos":
            self.decoder = NSFVocosDecoder(dim=dim, n_fft=640, hop_length=160, window_radius=window_radius)
        elif self.decoder_type == "laplacian500":
            self.decoder = LaplacianVocos500Decoder(dim=dim, window_radius=window_radius)
        elif self.decoder_type == "hifigan":
            self.decoder = TimeDomainNeuralDecoder(
                dim=dim, window_radius=window_radius, implicit_duration=self.implicit_duration
            )
        else:
            self.decoder = VocosNeuralDecoder(
                dim=dim,
                n_fft=640,
                hop_length=160,
                window_radius=window_radius,
                use_waveform_refiner=use_waveform_refiner,
                implicit_duration=self.implicit_duration,
            )

    @property
    def _active_span_expanders(self) -> nn.ModuleList:
        return (
            self.decoder.implicit_duration_module.span_expanders
            if self.implicit_duration
            else self.span_expanders
        )

    @property
    def _active_frame_position(self) -> nn.Embedding:
        return (
            self.decoder.implicit_duration_module.frame_position
            if self.implicit_duration
            else self.frame_position
        )

    @property
    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @property
    def bitrate_bps(self) -> float:
        hz = self.target_token_hz if self.rate_mode == "adaptive" else float(self.rate_mode)
        if isinstance(self.quantizer, ContinuousBottleneck):
            return hz * (self.code_dim * 16.0 if self.implicit_duration else self.code_dim * 16.0 + 2.0)
        return hz * 16.0

    def model_config(self) -> dict[str, object]:
        return {
            "decoder_kind": self.decoder_kind,
            "dim": self.dim,
            "base_channels": self.base_channels,
            "quantizer_kind": self.quantizer_kind,
            "decoder_type": self.decoder_type,
            "code_dim": self.code_dim,
            "enc_n_fft": self.enc_n_fft,
            "use_rotation_ste": self.use_rotation_ste,
            "target_token_hz": self.target_token_hz,
            "rate_mode": self.rate_mode,
            "window_radius": self.window_radius,
            "merge_tolerance": float(self.merge_tolerance),
            "use_waveform_refiner": self.use_waveform_refiner,
            "normalize_packet_level": self.normalize_packet_level,
            "packet_max_hz": self.packet_max_hz,
            "implicit_duration": self.implicit_duration,
            "enc_complex_stft": self.enc_complex_stft,
            "router_kind": self.router_kind,
            "codebook_size": self.codebook_size,
            "frames_per_token": self.frames_per_token,
        }

    @torch.no_grad()
    def source_mel_50hz(
        self, waveform: torch.Tensor, sample_mask: torch.Tensor | None, frames: int
    ) -> torch.Tensor:
        """Compute aligned 50 Hz log-mel [B, frames, 40] directly from waveform."""
        if waveform.ndim == 3 and waveform.shape[1] == 1:
            waveform = waveform[:, 0]
        audio = waveform.float()
        if sample_mask is not None:
            audio = audio.masked_fill(~sample_mask.bool(), 0.0)
        pad = frames * HOP_SAMPLES - audio.shape[-1]
        if pad > 0:
            audio = F.pad(audio, (0, pad))
        spec = torch.stft(
            audio,
            n_fft=512,
            hop_length=HOP_SAMPLES,
            win_length=512,
            window=self.probe_window.to(device=audio.device, dtype=torch.float32),
            center=True,
            pad_mode="constant",
            return_complex=True,
        )
        # Drop trailing boundary frame so length is exact `frames`.
        power = spec[..., :frames].abs().square()
        mel = torch.matmul(self.probe_mel_fb.to(device=audio.device, dtype=torch.float32), power)
        return torch.log(mel.clamp_min(1e-5)).transpose(1, 2)  # [B, frames, 40]

    def _span_features(self, h: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        """Compute ordered span summaries [B, T, 4, D] for widths 1..4."""
        batch, length, dim = h.shape
        grid = torch.arange(length, device=h.device)[None, :]
        last = (counts - 1)[:, None]
        row = torch.arange(batch, device=h.device)[:, None]
        spans = []
        for w in range(1, 5):
            parts = [h[row, (grid + j).minimum(last)] for j in range(w)]
            cat = torch.cat(parts, dim=-1)
            u = self.span_norms[w - 1](self.span_encoders[w - 1](cat) + self.duration_embedding.weight[w - 1])
            spans.append(u)
        return torch.stack(spans, dim=2)  # [B, T, 4, D]

    def _expand_single_width(self, latents: torch.Tensor, width: int) -> torch.Tensor:
        """Expand [..., D] tokens of fixed width w into [..., w, D]."""
        first_pos = width * (width - 1) // 2
        pos_emb = self._active_frame_position.weight[first_pos : first_pos + width]
        expanded = self._active_span_expanders[width - 1](latents).unflatten(-1, (width, self.dim))
        return expanded + pos_emb

    def _compute_scores(
        self,
        h: torch.Tensor,
        span_u: torch.Tensor,
        counts: torch.Tensor,
        source_mel: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score every candidate span (t, w) via pure bottleneck rate-distortion or acoustic mel probe."""
        batch, length, _ = h.shape
        grid = torch.arange(length, device=h.device)[None, :]
        last = (counts - 1)[:, None]
        row = torch.arange(batch, device=h.device)[:, None]

        # Smoothly bounded positive frame importance in (0.5, 1.5) centered at 1.0.
        raw_imp = self.span_score(h).squeeze(-1)
        imp_scale = raw_imp.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
        importance = 1.0 + 0.5 * torch.tanh(raw_imp / imp_scale)  # [B, T]

        with torch.no_grad():
            q_cand, _ = self.quantizer.quantize_detached(span_u)  # [B, T, 4, D]
            if self.router_kind == "latent_rd":
                z_ref = self._expand_single_width(q_cand[:, :, 0], 1).squeeze(2)  # [B, T, D]

        costs = []
        for w in range(1, 5):
            with torch.no_grad():
                if self.router_kind == "latent_rd":
                    if w == 1:
                        frame_err = h.new_zeros(batch, length, 1)
                    else:
                        z_exp = self._expand_single_width(q_cand[:, :, w - 1], w)  # [B, T, w, D]
                        ref_stack = torch.stack(
                            [z_ref[row, (grid + j).minimum(last)] for j in range(w)], dim=2
                        )
                        frame_err = (z_exp - ref_stack).abs().mean(-1)  # [B, T, w]
                else:
                    assert source_mel is not None
                    z_exp = self._expand_single_width(q_cand[:, :, w - 1], w)  # [B, T, w, D]
                    mel_hat = self.mel_probe(z_exp)  # [B, T, w, M]
                    mel_stack = torch.stack(
                        [source_mel[row, (grid + j).minimum(last)] for j in range(w)], dim=2
                    )
                    mel_err = (mel_hat - mel_stack).abs().mean(-1)  # [B, T, w]
                    if w > 1:
                        mel_mean = mel_stack.mean(dim=2, keepdim=True)
                        flux_err = (mel_stack - mel_mean).abs().mean(-1)
                    else:
                        flux_err = torch.zeros_like(mel_err)
                    frame_err = mel_err + 0.50 * flux_err  # [B, T, w]

            imp_stack = torch.stack([importance[row, (grid + j).minimum(last)] for j in range(w)], dim=2)
            span_cost = (imp_stack * frame_err).sum(dim=2)  # [B, T]
            costs.append(span_cost)

        costs = torch.stack(costs, dim=2)  # [B, T, 4]
        scores = -costs - self.merge_tolerance + self.route_threshold
        return scores, importance

    def _paths(
        self,
        scores: torch.Tensor,
        counts: torch.Tensor,
        *,
        target_hz: float | None = None,
        max_hz: float | None = None,
        per_item_target_hz: list[float | None] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if per_item_target_hz is None and target_hz is None and max_hz is None:
            max_hz = self.packet_max_hz
        if max_hz is not None and (
            (target_hz is not None and per_item_target_hz is None)
            or self.rate_mode != "adaptive"
            or not 12.5 <= max_hz <= 50.0
        ):
            raise ValueError("max_hz requires adaptive routing, a ceiling in [12.5, 50], and no exact target")
        if target_hz is not None and (self.rate_mode != "adaptive" or not 12.5 <= target_hz <= 50.0):
            raise ValueError("target_hz requires adaptive routing and a rate in [12.5, 50]")

        # Single batched GPU -> CPU copy for DP path recovery (avoids B separate device syncs).
        scores_cpu = scores.detach().float().cpu()
        rt_cpu = float(self.route_threshold.detach().cpu())
        counts_list = counts.detach().cpu().tolist()
        item_hzs = per_item_target_hz if per_item_target_hz is not None else [target_hz] * len(counts_list)

        spans = []
        for idx, (length, hz_i) in enumerate(zip(counts_list, item_hzs, strict=True)):
            row = scores_cpu[idx, :length]
            eff_max = None if hz_i is not None else max_hz
            if eff_max is not None:
                limit = max((length + 3) // 4, int(length * eff_max / 50.0))
                path = active_boundary.best_partition(row - rt_cpu, max_tokens=limit)
            elif hz_i is not None:
                tokens = max((length + 3) // 4, int(length * hz_i / 50.0 + 0.5))
                path = active_boundary.fixed_count_path(row, tokens)
            elif self.rate_mode == "adaptive":
                path = active_boundary.best_partition(row)
            else:
                w = round(50.0 / float(self.rate_mode))
                path = [(i, min(w, length - i)) for i in range(0, length, w)]
            spans.append(torch.tensor(path, dtype=torch.long))
        packed = pad_sequence(spans, batch_first=True).to(device=scores.device, non_blocking=True)
        return packed[..., 0], packed[..., 1]

    def _expand_tokens(
        self,
        latents: torch.Tensor,
        durations: torch.Tensor,
        *,
        target_frames: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """GPU-vectorized expansion of variable-duration token latents [B, K, D] onto [B, T, D]."""
        if durations is None or durations.shape != latents.shape[:2] or durations.is_floating_point():
            raise ValueError("one integer duration in [1, 4] is required per token")
        if (durations < 0).any() or (durations > 4).any() or not (durations > 0).any(dim=1).all():
            raise ValueError("durations must be in [0, 4] with at least one valid token")
        return vectorized_expand_spans(
            latents,
            durations,
            self._active_span_expanders,
            self._active_frame_position,
            target_frames=target_frames,
        )

    def encode(
        self,
        waveform: torch.Tensor,
        sample_mask: torch.Tensor | None = None,
        *,
        return_stats: bool = False,
        target_hz: float | None = None,
        max_hz: float | None = None,
        per_item_target_hz: list[float | None] | None = None,
    ):
        h, frame_mask, original_samples = self.encoder(waveform, sample_mask)
        counts = frame_mask.sum(1).long()
        frames = h.shape[1]
        source_mel = (
            self.source_mel_50hz(waveform, sample_mask, frames) if self.router_kind == "mel_probe" else None
        )
        span_u = self._span_features(h, counts)
        scores, _ = self._compute_scores(h, span_u, counts, source_mel)

        starts, durations = self._paths(
            scores,
            counts,
            target_hz=target_hz,
            max_hz=max_hz,
            per_item_target_hz=per_item_target_hz,
        )

        token_mask = durations > 0
        batch_idx = torch.arange(len(h), device=h.device)[:, None]
        selected_u = span_u[batch_idx, starts, (durations - 1).clamp_min(0)]
        if isinstance(self.quantizer, DurationSpecializedEMARVQ14Bit):
            latent, indices, vq_loss = self.quantizer.quantize_with_loss(
                selected_u, token_mask, durations=durations
            )
        else:
            latent, indices, vq_loss = self.quantizer.quantize_with_loss(selected_u, token_mask)

        stats = {
            "indices": indices,
            "durations": durations,
            "mask": token_mask,
            "grid_frames": counts,
            "vq_loss": vq_loss,
            "source_mel": source_mel,
            "scores": scores,
            "span_u": span_u,
            "frame_mask": frame_mask,
        }
        if isinstance(self.quantizer, ContinuousBottleneck):
            stats["continuous_z"] = self.quantizer._last_z
        if return_stats:
            return latent, token_mask, original_samples, stats
        return latent, token_mask, original_samples

    def decode(
        self,
        z: torch.Tensor,
        token_mask: torch.Tensor | None = None,
        original_samples: int | None = None,
        *,
        durations: torch.Tensor | None = None,
        return_grid: bool = False,
        **kwargs,
    ):
        del kwargs
        if self.implicit_duration:
            if (
                token_mask is not None
                and durations is not None
                and not torch.equal(token_mask.bool(), durations > 0)
            ):
                raise ValueError("token mask and packet durations disagree")
            if return_grid:
                wave, aux = self.decoder.decode_tokens(
                    z,
                    token_mask=token_mask,
                    durations=durations,
                    original_samples=original_samples,
                    return_aux=True,
                )
                return wave, aux["grid"], aux["grid_mask"]
            return self.decoder.decode_tokens(
                z,
                token_mask=token_mask,
                durations=durations,
                original_samples=original_samples,
                return_aux=False,
            )
        if token_mask is not None and (
            durations is None or not torch.equal(token_mask.bool(), durations > 0)
        ):
            raise ValueError("token mask and packet durations disagree")
        grid, grid_mask = self._expand_tokens(z, durations)
        wave = self.decoder(grid, grid_mask, original_samples=original_samples)
        if return_grid:
            return wave, grid, grid_mask
        return wave

    def decode_indices(
        self,
        indices: torch.Tensor,
        token_mask: torch.Tensor | None = None,
        original_samples: int | None = None,
        *,
        durations: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        device = next(self.decoder.parameters()).device
        indices = indices.to(device)
        if durations is not None:
            durations = durations.to(device)
        if isinstance(self.quantizer, DurationSpecializedEMARVQ14Bit):
            latent = self.quantizer.decode_indices(indices, durations=durations)
        else:
            latent = self.quantizer.decode_indices(indices)
        if token_mask is not None:
            token_mask = token_mask.to(device)
            latent = latent * token_mask.unsqueeze(-1).to(latent.dtype)
        return self.decode(latent, token_mask, original_samples, durations=durations, **kwargs)

    def forward(
        self,
        waveform: torch.Tensor,
        sample_mask: torch.Tensor | None = None,
        *,
        return_stats: bool = False,
        target_hz: float | None = None,
        max_hz: float | None = None,
        per_item_target_hz: list[float | None] | None = None,
        boundary_surrogate: bool = True,
        **kwargs,
    ):
        del kwargs
        latent, token_mask, original_samples, stats = self.encode(
            waveform,
            sample_mask,
            return_stats=True,
            target_hz=target_hz,
            max_hz=max_hz,
            per_item_target_hz=per_item_target_hz,
        )
        frames = stats["frame_mask"].shape[1]

        # 100% GPU-vectorized straight-through soft span marginals train `span_score` end-to-end.
        grid_correction = None
        if self.training and boundary_surrogate and torch.is_grad_enabled() and self.rate_mode == "adaptive":
            counts = stats["grid_frames"]
            probs = batched_span_marginals_gpu(stats["scores"], counts, temperature=0.5).to(latent.dtype)
            with torch.no_grad():
                q_cand, _ = self.quantizer.quantize_detached(stats["span_u"])
                cand_expanded = [self._expand_single_width(q_cand[:, :, w - 1], w) for w in range(1, 5)]
            soft_grid = latent.new_zeros(latent.shape[0], frames, self.dim)
            for width in range(1, min(4, frames) + 1):
                count = frames - width + 1
                p = probs[:, :count, width - 1, None]  # [B, count, 1]
                exp_w = cand_expanded[width - 1][:, :count]  # [B, count, width, D]
                for offset in range(width):
                    soft_grid[:, offset : offset + count] = (
                        soft_grid[:, offset : offset + count] + p * exp_w[:, :, offset]
                    )
            grid_correction = soft_grid - soft_grid.detach()

        if self.implicit_duration:
            wave, dec_aux = self.decoder.decode_tokens(
                latent,
                token_mask=token_mask,
                durations=stats["durations"],
                original_samples=original_samples,
                target_frames=frames,
                grid_correction=grid_correction,
                return_aux=True,
            )
            grid = dec_aux["grid"]
            grid_mask = dec_aux["grid_mask"]
            dur_logits = dec_aux["dur_logits"]
            pred_durations = dec_aux["pred_durations"]
            stats["dur_logits"] = dur_logits
            stats["pred_durations"] = pred_durations
            if self.training:
                gt_dur = stats["durations"]
                ce = F.cross_entropy(dur_logits[token_mask].float(), (gt_dur[token_mask] - 1).long())
                exp_dur = (
                    F.softmax(dur_logits.float(), dim=-1)
                    * torch.arange(1, 5, device=dur_logits.device, dtype=torch.float32)
                ).sum(-1)
                exp_len = (exp_dur * token_mask.float()).sum(dim=1)
                gt_len = gt_dur.float().sum(dim=1)
                len_l = F.smooth_l1_loss(exp_len, gt_len) / float(max(1, frames))
                stats["dur_loss"] = ce + 0.15 * len_l
                stats["dur_acc"] = (
                    (pred_durations == gt_dur) & token_mask
                ).float().sum() / token_mask.float().sum().clamp_min(1.0)
            stats["grid"] = grid
            stats["grid_mask"] = grid_mask
            if self.training:
                if self.router_kind == "mel_probe":
                    pred_mel = self.mel_probe(grid.detach())
                    fm = grid_mask.to(pred_mel.dtype)
                    mel_diff = (pred_mel - stats["source_mel"]).abs().mean(-1)
                    stats["probe_loss"] = (mel_diff * fm).sum() / fm.sum().clamp_min(1.0)
                else:
                    stats["probe_loss"] = grid.new_zeros(())
        else:
            grid, grid_mask = self._expand_tokens(latent, stats["durations"], target_frames=frames)
            if grid_correction is not None:
                grid = grid + grid_correction
            stats["grid"] = grid
            stats["grid_mask"] = grid_mask
            if self.training:
                if self.router_kind == "mel_probe":
                    pred_mel = self.mel_probe(grid.detach())
                    fm = grid_mask.to(pred_mel.dtype)
                    mel_diff = (pred_mel - stats["source_mel"]).abs().mean(-1)
                    stats["probe_loss"] = (mel_diff * fm).sum() / fm.sum().clamp_min(1.0)
                else:
                    stats["probe_loss"] = grid.new_zeros(())

            if self.decoder_type == "nsf_vocos" and self.training:
                wave, aux = self.decoder(grid, grid_mask, original_samples=original_samples, return_aux=True)
                stats.update(aux)
            elif self.decoder_type == "laplacian500" and self.training:
                wave, x_0, x_1 = self.decoder(
                    grid, grid_mask, original_samples=original_samples, return_pyramid=True
                )
                stats["pyramid_x0"] = x_0
                stats["pyramid_x1"] = x_1
            else:
                wave = self.decoder(grid, grid_mask, original_samples=original_samples)

        if return_stats:
            return wave, latent, stats
        return wave, latent

    @torch.no_grad()
    def _encode_packet(
        self,
        waveform: torch.Tensor,
        **encode_options,
    ) -> AdaptivePacket | ContinuousAdaptivePacket | ImplicitContinuousPacket:
        if waveform.ndim != 2 or waveform.shape[0] != 1:
            raise ValueError("one mono waveform is required per packet")
        device = next(self.parameters()).device
        _, mask, samples, stats = self.encode(waveform.to(device), return_stats=True, **encode_options)
        if isinstance(self.quantizer, ContinuousBottleneck):
            if self.implicit_duration:
                return ImplicitContinuousPacket(
                    stats["continuous_z"][mask].cpu(),
                    samples,
                    durations=stats["durations"][mask].cpu(),
                )
            return ContinuousAdaptivePacket(
                stats["continuous_z"][mask].cpu(), stats["durations"][mask].cpu(), samples
            )
        return AdaptivePacket(stats["indices"][mask].cpu(), stats["durations"][mask].cpu(), samples)

    @torch.no_grad()
    def encode_packet(
        self,
        waveform: torch.Tensor,
        *,
        normalize_level: bool | None = None,
        **encode_options,
    ) -> AdaptivePacket | ContinuousAdaptivePacket | ImplicitContinuousPacket:
        """Encode one utterance to a V4AR/V4G (discrete), V4C (continuous), or V4I (implicit duration) packet."""
        if normalize_level is None:
            normalize_level = self.normalize_packet_level
        if not normalize_level:
            return self._encode_packet(waveform, **encode_options)
        if waveform.ndim != 2 or waveform.shape[0] != 1 or not waveform.shape[1]:
            raise ValueError("one nonempty mono waveform is required per packet")
        peak = float(waveform.abs().amax())
        if not math.isfinite(peak):
            raise ValueError("packet input must be finite")
        mantissa, exponent = math.frexp(peak)
        exponent = max(-126, min(126, exponent - int(mantissa == 0.5)))
        packet = self._encode_packet(waveform * math.ldexp(1.0, -exponent), **encode_options)
        packet.level_exponent = exponent
        return packet

    @torch.no_grad()
    def decode_packet(self, data: bytes) -> torch.Tensor:
        device = next(self.parameters()).device
        if isinstance(self.quantizer, ContinuousBottleneck):
            if self.implicit_duration or data[:3] == b"V4I":
                packet = ImplicitContinuousPacket.from_bytes(data)
                z = packet.latents[None].to(device)
                latent = self.quantizer.decode_continuous(z)
                wave = self.decode(latent, durations=None, original_samples=packet.samples).cpu()
                return wave * packet.level_scale if packet.level_exponent else wave
            packet = ContinuousAdaptivePacket.from_bytes(data)
            z = packet.latents[None].to(device)
            durations = packet.durations[None].to(device)
            latent = self.quantizer.decode_continuous(z)
            wave = self.decode(latent, durations=durations, original_samples=packet.samples).cpu()
            return wave * packet.level_scale if packet.level_exponent else wave
        packet = AdaptivePacket.from_bytes(data)
        indices = packet.indices[None].to(device)
        durations = None if self.implicit_duration else packet.durations[None].to(device)
        wave = self.decode_indices(indices, durations=durations, original_samples=packet.samples)
        wave = wave.cpu()
        return wave * packet.level_scale if packet.level_exponent else wave
