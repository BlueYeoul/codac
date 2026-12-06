"""Train the variable-rate codec with the clean DAC or complex STFT objective."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchaudio.functional import melscale_fbanks

from .data import build_wav_dir_cache
from .discriminator import MultiPeriodWaveformDiscriminator
from .metrics import measures, periodic_frames
from .model import SAMPLE_RATE
from .neural_adaptive import (
    HOP_SAMPLES,
    ContinuousBottleneck,
    DurationSpecializedEMARVQ14Bit,
    EMARVQ14Bit,
    NeuralAdaptiveCodec,
)


class MultiScaleMelLoss(nn.Module):
    """Pure 6-scale unit-sum log-mel L1 distance (exact DAC/Vocos reconstruction term)."""

    def __init__(self, sample_rate: int = SAMPLE_RATE):
        super().__init__()
        self.configs = (
            (64, 16, 10),
            (128, 32, 20),
            (256, 64, 40),
            (512, 128, 80),
            (1024, 256, 128),
            (2048, 512, 160),
        )
        for n_fft, _, n_mels in self.configs:
            fb = melscale_fbanks(
                n_freqs=n_fft // 2 + 1,
                f_min=0.0,
                f_max=sample_rate / 2.0,
                n_mels=n_mels,
                sample_rate=sample_rate,
                norm=None,
                mel_scale="slaney",
            ).T.contiguous()
            fb = fb / fb.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            self.register_buffer(f"fb_{n_fft}", fb, persistent=False)
            self.register_buffer(f"win_{n_fft}", torch.hann_window(n_fft), persistent=False)

    def forward(self, pred: torch.Tensor, target: torch.Tensor, sample_mask: torch.Tensor) -> torch.Tensor:
        m = sample_mask.float()
        p = pred.float() * m
        t = target.float() * m
        total = p.new_zeros(())
        for n_fft, hop, _ in self.configs:
            win = getattr(self, f"win_{n_fft}").to(device=p.device)
            fb = getattr(self, f"fb_{n_fft}").to(device=p.device)
            sp = torch.stft(p, n_fft, hop_length=hop, win_length=n_fft, window=win, return_complex=True)
            st = torch.stft(t, n_fft, hop_length=hop, win_length=n_fft, window=win, return_complex=True)
            p_mag = (sp.real.square() + sp.imag.square() + 1e-10).sqrt()
            t_mag = (st.real.square() + st.imag.square() + 1e-10).sqrt()
            mp = torch.matmul(fb, p_mag)
            mt = torch.matmul(fb, t_mag)
            total = total + (torch.log(mp + 1e-4) - torch.log(mt + 1e-4)).abs().mean()
        return total / float(len(self.configs))


class MRComplexSTFTLoss(nn.Module):
    """Single clean multi-resolution complex + log-magnitude STFT distance across dyadic scales."""

    def __init__(self, fft_sizes: tuple[int, ...] = (128, 256, 512, 1024, 2048)):
        super().__init__()
        self.fft_sizes = tuple(int(n) for n in fft_sizes)
        for n in self.fft_sizes:
            self.register_buffer(f"win_{n}", torch.hann_window(n), persistent=False)

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor, sample_mask: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        m = sample_mask.float()
        p = pred.float() * m
        t = target.float() * m
        log_mag_total = p.new_zeros(())
        cplx_total = p.new_zeros(())
        for n in self.fft_sizes:
            hop = n // 4
            win = getattr(self, f"win_{n}").to(device=p.device)
            sp = torch.stft(p, n, hop_length=hop, win_length=n, window=win, return_complex=True)
            st = torch.stft(t, n, hop_length=hop, win_length=n, window=win, return_complex=True)
            p_mag = (sp.real.square() + sp.imag.square() + 1e-10).sqrt()
            t_mag = (st.real.square() + st.imag.square() + 1e-10).sqrt()
            log_mag_total = log_mag_total + (torch.log(p_mag + 1e-5) - torch.log(t_mag + 1e-5)).abs().mean()
            denom = t_mag.mean().clamp_min(1e-4)
            cplx_total = (
                cplx_total + ((sp.real - st.real).abs().mean() + (sp.imag - st.imag).abs().mean()) / denom
            )
        scale = float(len(self.fft_sizes))
        log_mag = log_mag_total / scale
        cplx = cplx_total / scale
        return {"total": log_mag + cplx, "log_mag": log_mag, "cplx": cplx}


class MultiScaleMelSTFTLoss(nn.Module):
    """Unit-sum 6-scale Mel (1e-5 floor) + 4-scale STFT Mag + Shift-Invariant IF/DD_GD Phase + RMS."""

    def __init__(self, sample_rate: int = SAMPLE_RATE):
        super().__init__()
        self.mel_configs = (
            (64, 16, 10),
            (128, 32, 20),
            (256, 64, 40),
            (512, 128, 80),
            (1024, 256, 128),
            (2048, 512, 160),
        )
        self.stft_configs = (
            (256, 64),
            (512, 128),
            (1024, 256),
            (2048, 512),
        )
        for n_fft, _, n_mels in self.mel_configs:
            fb = melscale_fbanks(
                n_freqs=n_fft // 2 + 1,
                f_min=0.0,
                f_max=sample_rate / 2.0,
                n_mels=n_mels,
                sample_rate=sample_rate,
                norm=None,
                mel_scale="slaney",
            ).T.contiguous()
            fb = fb / fb.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            self.register_buffer(f"fb_{n_fft}", fb, persistent=False)
            self.register_buffer(f"win_{n_fft}", torch.hann_window(n_fft), persistent=False)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        sample_mask: torch.Tensor,
        *,
        compute_phase: bool = True,
    ) -> dict[str, torch.Tensor]:
        mask = sample_mask.to(pred.dtype)
        pred_m = (pred * mask).float()
        targ_m = (target * mask).float()
        valid = mask.sum().clamp_min(1.0)

        wave_l1 = ((pred_m - targ_m).abs() * mask).sum() / valid

        # Utterance-level RMS matching prevents systematic level drift (LVL -> 0 dB).
        per_item_valid = mask.float().sum(-1).clamp_min(1.0)
        p_utt_rms = (pred_m.square().sum(-1) / per_item_valid + 1e-7).sqrt()
        t_utt_rms = (targ_m.square().sum(-1) / per_item_valid + 1e-7).sqrt()
        rms_loss = (torch.log(p_utt_rms + 1e-4) - torch.log(t_utt_rms + 1e-4)).abs().mean()

        # Multi-scale frame RMS envelope loss for accurate loudness & silence floor.
        env_loss = pred_m.new_zeros(())
        for hop in (80, 320):
            pad = (-pred_m.shape[-1]) % hop
            p_pad = F.pad(pred_m, (0, pad)) if pad else pred_m
            t_pad = F.pad(targ_m, (0, pad)) if pad else targ_m
            p_rms = (p_pad.unflatten(-1, (-1, hop)).square().mean(-1) + 1e-6).sqrt()
            t_rms = (t_pad.unflatten(-1, (-1, hop)).square().mean(-1) + 1e-6).sqrt()
            env_loss = env_loss + (torch.log(p_rms + 1e-4) - torch.log(t_rms + 1e-4)).abs().mean()
        env_loss = env_loss / 2.0

        mel_loss = pred_m.new_zeros(())
        stft_cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        for n_fft, hop, _ in self.mel_configs:
            win = getattr(self, f"win_{n_fft}").to(device=pred_m.device)
            fb = getattr(self, f"fb_{n_fft}").to(device=pred_m.device)
            sp = torch.stft(pred_m, n_fft, hop_length=hop, win_length=n_fft, window=win, return_complex=True)
            st = torch.stft(targ_m, n_fft, hop_length=hop, win_length=n_fft, window=win, return_complex=True)
            p_mag = (sp.real.square() + sp.imag.square() + 1e-9).sqrt()
            t_mag = (st.real.square() + st.imag.square() + 1e-9).sqrt()
            stft_cache[n_fft] = (sp, st, p_mag, t_mag)
            mp = torch.matmul(fb, p_mag)
            mt = torch.matmul(fb, t_mag)
            log_l1 = (torch.log(mp.clamp_min(1e-5)) - torch.log(mt.clamp_min(1e-5))).abs().mean()
            lin_l1 = (mp - mt).abs().mean()
            mel_loss = mel_loss + log_l1 + 0.25 * lin_l1
        mel_loss = mel_loss / len(self.mel_configs)

        stft_mag_loss = pred_m.new_zeros(())
        for n_fft, _ in self.stft_configs:
            _, _, p_mag, t_mag = stft_cache[n_fft]
            sc = (p_mag - t_mag).norm(dim=(-2, -1)) / t_mag.norm(dim=(-2, -1)).clamp_min(1e-3)
            log_mag = (torch.log(p_mag.clamp_min(1e-5)) - torch.log(t_mag.clamp_min(1e-5))).abs().mean()
            stft_mag_loss = stft_mag_loss + sc.mean() + log_mag
        stft_mag_loss = stft_mag_loss / len(self.stft_configs)

        # Shift-invariant Instantaneous Frequency + 2nd-order Group Delay Dispersion phase loss.
        phase_loss = pred_m.new_zeros(())
        if compute_phase:
            for n_fft in (512, 1024, 2048):
                sp, st, p_mag, t_mag = stft_cache[n_fft]
                up = sp / (p_mag + 1e-6)
                ut = st / (t_mag + 1e-6)
                w_m = (t_mag / t_mag.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-4)).clamp(0.0, 5.0)
                if_p = up[..., 1:] * up[..., :-1].conj()
                if_t = ut[..., 1:] * ut[..., :-1].conj()
                l_if = (w_m[..., 1:] * (1.0 - (if_p.real * if_t.real + if_p.imag * if_t.imag))).mean()
                gd_p = up[:, 1:, :] * up[:, :-1, :].conj()
                gd_t = ut[:, 1:, :] * ut[:, :-1, :].conj()
                dd_p = gd_p[:, 1:, :] * gd_p[:, :-1, :].conj()
                dd_t = gd_t[:, 1:, :] * gd_t[:, :-1, :].conj()
                l_dd = (w_m[:, 2:, :] * (1.0 - (dd_p.real * dd_t.real + dd_p.imag * dd_t.imag))).mean()
                phase_loss = phase_loss + l_if + l_dd
            phase_loss = phase_loss / 3.0

        return {
            "wave_l1": wave_l1,
            "rms_loss": rms_loss,
            "env_loss": env_loss,
            "mel_loss": mel_loss,
            "stft_mag_loss": stft_mag_loss,
            "phase_loss": phase_loss,
        }


class SingleSTFTCritic(nn.Module):
    """Lightweight 2D complex-STFT critic (real, imag, log-mag channels)."""

    def __init__(self, n_fft: int, hop_length: int, base_channels: int = 24):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        c = base_channels
        self.layers = nn.ModuleList(
            [
                weight_norm(nn.Conv2d(3, c, kernel_size=(5, 5), stride=(2, 1), padding=(2, 2))),
                weight_norm(nn.Conv2d(c, 2 * c, kernel_size=(5, 3), stride=(2, 2), padding=(2, 1))),
                weight_norm(nn.Conv2d(2 * c, 4 * c, kernel_size=(5, 3), stride=(2, 2), padding=(2, 1))),
                weight_norm(nn.Conv2d(4 * c, 4 * c, kernel_size=(3, 3), stride=(2, 1), padding=(1, 1))),
            ]
        )
        self.out = weight_norm(nn.Conv2d(4 * c, 1, kernel_size=(3, 3), padding=(1, 1)))

    def forward(self, waveform: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        if waveform.ndim == 3:
            waveform = waveform[:, 0]
        spec = torch.stft(
            waveform.float(),
            self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.window.to(device=waveform.device),
            return_complex=True,
        )
        mag = (spec.real.square() + spec.imag.square() + 1e-7).sqrt()
        x = torch.stack((spec.real, spec.imag, torch.log(mag + 1e-4)), dim=1)
        feats = []
        for layer in self.layers:
            x = F.leaky_relu(layer(x), 0.1)
            feats.append(x)
        logits = self.out(x)
        return logits, feats


class CombinedDiscriminator(nn.Module):
    """RMS-normalized Multi-Period Waveform + Multi-Resolution Complex STFT Discriminator."""

    def __init__(self):
        super().__init__()
        self.mpd = MultiPeriodWaveformDiscriminator(periods=(2, 3, 5, 7, 11), base_channels=24)
        self.mrd = nn.ModuleList(
            [
                SingleSTFTCritic(256, 64, base_channels=24),
                SingleSTFTCritic(512, 128, base_channels=24),
                SingleSTFTCritic(1024, 256, base_channels=24),
                SingleSTFTCritic(2048, 512, base_channels=24),
            ]
        )

    def forward_split(self, waveform: torch.Tensor):
        wn = waveform / (waveform.square().mean(-1, keepdim=True) + 1e-5).sqrt()
        mpd_outs = [(out.logits, out.features[:-1]) for out in self.mpd(wn)]
        mrd_outs = [critic(wn) for critic in self.mrd]
        return mpd_outs, mrd_outs

    def forward(self, waveform: torch.Tensor) -> list[tuple[torch.Tensor, list[torch.Tensor]]]:
        mpd_outs, mrd_outs = self.forward_split(waveform)
        return mpd_outs + mrd_outs


def _hinge_d_loss(real_outs, fake_outs) -> torch.Tensor:
    loss = real_outs[0][0].new_zeros(())
    for (r_log, _), (f_log, _) in zip(real_outs, fake_outs, strict=True):
        loss = loss + F.relu(1.0 - r_log).mean() + F.relu(1.0 + f_log).mean()
    return loss


def _hinge_g_and_fm_loss(real_outs, fake_outs) -> tuple[torch.Tensor, torch.Tensor]:
    g_loss = fake_outs[0][0].new_zeros(())
    fm_loss = fake_outs[0][0].new_zeros(())
    for (_, r_feats), (f_log, f_feats) in zip(real_outs, fake_outs, strict=True):
        g_loss = g_loss + F.relu(1.0 - f_log).mean()
        for rf, ff in zip(r_feats, f_feats, strict=True):
            fm_loss = fm_loss + (ff - rf.detach()).abs().mean() / rf.detach().abs().mean().clamp_min(1e-2)
    return g_loss / len(fake_outs), fm_loss / len(fake_outs)


class SyncedAudioWhisperDataset(Dataset):
    """Sample-accurate random 50 Hz-aligned crops with optional precomputed Whisper features."""

    def __init__(
        self,
        items: dict[int, dict[str, object]],
        indices: list[int],
        segment_sec: float,
        whisper_feats: dict[int, torch.Tensor] | None = None,
    ):
        self.items = items
        self.indices = list(indices)
        self.seg_frames = max(4, int(round(segment_sec * 50.0)))
        self.seg_samples = self.seg_frames * HOP_SAMPLES
        self.whisper_feats = whisper_feats

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, pos: int) -> dict[str, torch.Tensor]:
        idx = self.indices[pos]
        audio = self.items[idx]["audio"].float()
        total_samples = audio.numel()
        total_frames = max(1, math.ceil(total_samples / HOP_SAMPLES))
        if total_frames > self.seg_frames:
            start_f = random.randint(0, total_frames - self.seg_frames)
            start_s = start_f * HOP_SAMPLES
            crop = audio[start_s : start_s + self.seg_samples]
        else:
            start_f = 0
            crop = audio
        valid_s = min(crop.numel(), self.seg_samples)
        out_audio = torch.zeros(self.seg_samples, dtype=torch.float32)
        out_audio[:valid_s] = crop[:valid_s]
        sample_mask = torch.zeros(self.seg_samples, dtype=torch.bool)
        sample_mask[:valid_s] = True
        frame_mask = sample_mask.view(self.seg_frames, HOP_SAMPLES).any(-1)

        row: dict[str, torch.Tensor] = {
            "audio": out_audio,
            "sample_mask": sample_mask,
            "frame_mask": frame_mask,
            "has_whisper": torch.tensor(self.whisper_feats is not None, dtype=torch.bool),
        }
        if self.whisper_feats is not None:
            wf = self.whisper_feats[idx]
            w_slice = wf[start_f : start_f + self.seg_frames]
            out_w = torch.zeros(self.seg_frames, wf.shape[-1], dtype=torch.float32)
            out_w[: w_slice.shape[0]] = w_slice.float()
            row["whisper_feat"] = out_w
        return row


def load_or_build_flac_index(flac_dir: Path, *, min_samples: int = 6400) -> list[tuple[str, int]]:
    """Index 16 kHz FLAC/WAV files under `flac_dir` by reading only file headers."""
    index_path = flac_dir.parent / f"{flac_dir.name}_index.json"
    if index_path.exists():
        data = json.loads(index_path.read_text())
        if data.get("root") == str(flac_dir.name) and data.get("entries"):
            return [(str(p), int(n)) for p, n in data["entries"]]
    t0 = time.monotonic()
    entries: list[tuple[str, int]] = []
    for ext in ("*.flac", "*.wav"):
        for path in sorted(flac_dir.rglob(ext)):
            try:
                info = sf.info(path)
            except Exception:
                continue
            if info.samplerate == SAMPLE_RATE and info.frames >= min_samples:
                entries.append((str(path.relative_to(flac_dir)), int(info.frames)))
    if not entries:
        raise ValueError(f"no eligible 16 kHz audio files found under {flac_dir}")
    total_hours = sum(n for _, n in entries) / float(SAMPLE_RATE * 3600)
    payload = {
        "root": str(flac_dir.name),
        "count": len(entries),
        "hours": round(total_hours, 2),
        "entries": entries,
    }
    with tempfile.TemporaryDirectory(dir=index_path.parent) as tmp:
        staging = Path(tmp) / index_path.name
        staging.write_text(json.dumps(payload))
        staging.replace(index_path)
    print(
        f"[flac_index] dir={flac_dir} files={len(entries):,} hours={total_hours:.2f}h elapsed={time.monotonic() - t0:.1f}s",
        flush=True,
    )
    return entries


class StreamingFlacDataset(Dataset):
    """Low-RAM streaming random 50 Hz-aligned crops directly from FLAC/WAV via SoundFile.seek."""

    def __init__(
        self,
        flac_dir: Path,
        entries: list[tuple[str, int]],
        segment_sec: float,
        whisper_dim: int = 0,
    ):
        self.flac_dir = Path(flac_dir)
        self.entries = entries
        self.seg_frames = max(4, int(round(segment_sec * 50.0)))
        self.seg_samples = self.seg_frames * HOP_SAMPLES
        self.whisper_dim = int(whisper_dim)

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, pos: int) -> dict[str, torch.Tensor]:
        raw: np.ndarray | None = None
        for attempt in range(5):
            idx = pos if attempt == 0 else random.randrange(len(self.entries))
            rel, total_samples = self.entries[idx]
            max_start_f = max(0, (total_samples - self.seg_samples) // HOP_SAMPLES)
            start_s = random.randint(0, max_start_f) * HOP_SAMPLES if max_start_f > 0 else 0
            path = self.flac_dir / rel
            try:
                with sf.SoundFile(path, mode="r") as f:
                    safe_start = min(start_s, max(0, f.frames - 1))
                    if safe_start > 0:
                        f.seek(safe_start)
                    raw = f.read(self.seg_samples, dtype="float32", always_2d=False)
                break
            except Exception:
                try:
                    full, _ = sf.read(path, dtype="float32", always_2d=False)
                    if full.ndim == 2:
                        full = full.mean(axis=1)
                    safe_start = min(start_s, max(0, len(full) - self.seg_samples))
                    raw = full[safe_start : safe_start + self.seg_samples]
                    break
                except Exception:
                    continue
        if raw is None:
            raw = np.zeros(self.seg_samples, dtype=np.float32)
        if raw.ndim == 2:
            raw = raw.mean(axis=1)
        crop = torch.from_numpy(np.ascontiguousarray(raw, dtype=np.float32))
        valid_s = min(crop.numel(), self.seg_samples)
        out_audio = torch.zeros(self.seg_samples, dtype=torch.float32)
        out_audio[:valid_s] = crop[:valid_s]
        sample_mask = torch.zeros(self.seg_samples, dtype=torch.bool)
        sample_mask[:valid_s] = True
        frame_mask = sample_mask.view(self.seg_frames, HOP_SAMPLES).any(-1)

        row: dict[str, torch.Tensor] = {
            "audio": out_audio,
            "sample_mask": sample_mask,
            "frame_mask": frame_mask,
            "has_whisper": torch.tensor(False, dtype=torch.bool),
        }
        if self.whisper_dim > 0:
            row["whisper_feat"] = torch.zeros(self.seg_frames, self.whisper_dim, dtype=torch.float32)
        return row


class MixedCorpusDataset(Dataset):
    """Mix weighted primary (Korean) dataset with a large streaming secondary corpus (LibriSpeech 360)."""

    def __init__(
        self,
        primary: SyncedAudioWhisperDataset,
        primary_weights: list[float],
        secondary: StreamingFlacDataset,
        secondary_ratio: float = 0.75,
    ):
        self.primary = primary
        self.primary_weights = np.asarray(primary_weights, dtype=np.float64)
        self.primary_weights = self.primary_weights / self.primary_weights.sum()
        self.primary_cdf = np.cumsum(self.primary_weights)
        self.secondary = secondary
        self.secondary_ratio = float(secondary_ratio)

    def __len__(self) -> int:
        return max(len(self.secondary), len(self.primary))

    def __getitem__(self, pos: int) -> dict[str, torch.Tensor]:
        if random.random() < self.secondary_ratio:
            return self.secondary[pos % len(self.secondary)]
        u = random.random()
        idx = int(np.searchsorted(self.primary_cdf, u, side="right"))
        idx = min(idx, len(self.primary) - 1)
        return self.primary[idx]


def _augment_synced_batch(
    audio: torch.Tensor,
    sample_mask: torch.Tensor,
    frame_mask: torch.Tensor,
    whisper_feat: torch.Tensor | None = None,
    *,
    has_whisper: torch.Tensor | None = None,
    splice_prob: float = 0.35,
    gain_min: float = 0.30,
    gain_max: float = 1.80,
    silence_prob: float = 0.12,
    polarity_prob: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Frame-aligned speech augmentation keeping Whisper semantic targets synchronized."""
    batch = audio.shape[0]
    frames = frame_mask.shape[1]
    audio = audio.clone()
    sample_mask = sample_mask.clone()
    sem_mask = frame_mask.clone()
    if has_whisper is not None:
        sem_mask = sem_mask & has_whisper.to(device=sem_mask.device, dtype=torch.bool)[:, None]
    w_feat = whisper_feat.clone() if whisper_feat is not None else None

    gains = torch.empty(batch, 1, device=audio.device).uniform_(gain_min, gain_max)
    if polarity_prob > 0:
        flip = torch.where(torch.rand(batch, 1, device=audio.device) < polarity_prob, -1.0, 1.0)
        gains = gains * flip
    audio = audio * gains.to(audio.dtype)

    if splice_prob > 0 and batch >= 2 and frames >= 8:
        src_audio = audio.clone()
        src_sm = sample_mask.clone()
        src_fm = sem_mask.clone()
        src_w = w_feat.clone() if w_feat is not None else None
        for b in range(batch):
            if random.random() < splice_prob:
                donor = (b + random.randint(1, batch - 1)) % batch
                cut_f = random.randint(frames // 4, 3 * frames // 4)
                cut_s = cut_f * HOP_SAMPLES
                audio[b, cut_s:] = src_audio[donor, cut_s:]
                sample_mask[b, cut_s:] = src_sm[donor, cut_s:]
                sem_mask[b, cut_f:] = src_fm[donor, cut_f:]
                if w_feat is not None and src_w is not None:
                    w_feat[b, cut_f:] = src_w[donor, cut_f:]

    if silence_prob > 0 and frames >= 16:
        for b in range(batch):
            if random.random() < silence_prob:
                valid_f = int(sample_mask[b].sum().item()) // HOP_SAMPLES
                if valid_f >= 16:
                    span = random.randint(4, min(valid_f // 2, 24))
                    start = random.randint(0, valid_f - span)
                    audio[b, start * HOP_SAMPLES : (start + span) * HOP_SAMPLES] = 0.0
                    sem_mask[b, start : start + span] = False

    audio = audio.masked_fill(~sample_mask, 0.0).clamp(-1.5, 1.5)
    return audio, sample_mask, w_feat, sem_mask


@torch.no_grad()
def _kmeans_init_from_loader(
    model: NeuralAdaptiveCodec,
    loader: DataLoader,
    device: torch.device,
    *,
    n_batches: int = 32,
    iters: int = 20,
) -> None:
    """Collect multi-rate span latents from the warm-started encoder and run K-means++."""
    was_training = model.training
    model.eval()
    if isinstance(model.quantizer, DurationSpecializedEMARVQ14Bit):
        zs_by_w: list[list[torch.Tensor]] = [[] for _ in range(4)]
        it = iter(loader)
        for _ in range(n_batches):
            try:
                b = next(it)
            except StopIteration:
                it = iter(loader)
                b = next(it)
            x = b["audio"].to(device=device, dtype=torch.float32)
            sm = b["sample_mask"].to(device=device, dtype=torch.bool)
            h, fm, _ = model.encoder(x, sm)
            span_u = model._span_features(h, fm.sum(1).long())
            for w_idx in range(4):
                qw = model.quantizer.quantizers[w_idx]
                z_w = qw.proj_in(qw.in_norm(span_u[:, :, w_idx]))
                zs_by_w[w_idx].append(z_w[fm].float())
        eranks = []
        for w_idx in range(4):
            pts = torch.cat(zs_by_w[w_idx], dim=0)
            if pts.shape[0] > 16_384:
                pts = pts[torch.randperm(pts.shape[0], device=pts.device)[:16_384]]
            sv = torch.linalg.svdvals((pts - pts.mean(0)).cpu())
            p = (sv**2) / (sv**2).sum().clamp_min(1e-12)
            eranks.append(round(float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum())), 1))
            model.quantizer.quantizers[w_idx].kmeans_init(pts, iters=iters)
        print(
            f"[kmeans_init] 4x duration codebooks eranks={eranks}/{model.code_dim} iters={iters}", flush=True
        )
    elif isinstance(model.quantizer, EMARVQ14Bit):
        zs = []
        it = iter(loader)
        for _ in range(n_batches):
            try:
                b = next(it)
            except StopIteration:
                it = iter(loader)
                b = next(it)
            x = b["audio"].to(device=device, dtype=torch.float32)
            sm = b["sample_mask"].to(device=device, dtype=torch.bool)
            h, fm, _ = model.encoder(x, sm)
            span_u = model._span_features(h, fm.sum(1).long())
            for w_idx in range(4):
                z_w = model.quantizer.proj_in(model.quantizer.in_norm(span_u[:, :, w_idx]))
                valid = fm[:, :: (w_idx + 1)] if w_idx > 0 else fm
                z_w = z_w[:, :: (w_idx + 1)] if w_idx > 0 else z_w
                zs.append(z_w[valid].float())
        pts = torch.cat(zs, dim=0)
        if pts.shape[0] > 16_384:
            pts = pts[torch.randperm(pts.shape[0], device=pts.device)[:16_384]]
        sv = torch.linalg.svdvals((pts - pts.mean(0)).cpu())
        p = (sv**2) / (sv**2).sum().clamp_min(1e-12)
        erank = float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum()))
        model.quantizer.kmeans_init(pts, iters=iters)
        print(
            f"[kmeans_init] collected={pts.shape[0]} erank={erank:.1f}/{pts.shape[1]} iters={iters}",
            flush=True,
        )
    if was_training:
        model.train()


@torch.no_grad()
def _update_ema(ema: nn.Module, model: nn.Module, step: int, decay: float) -> None:
    effective = min(decay, (1.0 + step) / (10.0 + step))
    for p_ema, p in zip(ema.parameters(), model.parameters(), strict=True):
        p_ema.lerp_(p.detach(), 1.0 - effective)
    for b_ema, b in zip(ema.buffers(), model.buffers(), strict=True):
        b_ema.copy_(b)


def _lr_scale(step: int, total_steps: int, warmup: int) -> float:
    if step < warmup:
        return float(step + 1) / float(max(1, warmup))
    progress = float(step - warmup) / float(max(1, total_steps - warmup))
    return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


@torch.inference_mode()
def evaluate_fleurs_panel(
    model: NeuralAdaptiveCodec,
    panel_dir: Path,
    *,
    max_items: int = 24,
    target_hz: float | None = None,
) -> dict[str, float]:
    """Quick validation on FLEURS panel (eSTOI, PESQ-WB, SNR, male/female pitch, bitrate)."""
    manifest = json.loads((panel_dir / "manifest.json").read_text())
    rows = manifest["rows"][:max_items]
    estois, pesqs = [], []
    total_energy, total_sse, total_dec_energy = 0.0, 0.0, 0.0
    total_voiced, total_pitch = 0, 0
    male_v, male_p, fem_v, fem_p = 0, 0, 0, 0
    total_samples, total_bytes, total_words = 0, 0, 0
    was_training = model.training
    model.eval()
    for item in rows:
        wave, _ = sf.read(panel_dir / item["wave"], dtype="float32")
        x = torch.from_numpy(wave)[None]
        opts = {"target_hz": target_hz} if target_hz is not None else {}
        pkt = model.encode_packet(x, **opts)
        wire = pkt.to_bytes()
        y = model.decode_packet(wire)[0]
        m = measures(wave, y.numpy())
        if m["estoi"] is not None:
            estois.append(m["estoi"])
        if m["pesq_wb"] is not None:
            pesqs.append(m["pesq_wb"])
        total_energy += float(x[0].double().square().sum())
        total_sse += float((x[0] - y).double().square().sum())
        total_dec_energy += float(y.double().square().sum())
        rms, lags, c = periodic_frames(x[0])
        _, l2, c2 = periodic_frames(y)
        voice = (rms > 0.05 * rms.max()) & (c >= 0.8)
        nv = int(voice.sum())
        np_ = int((voice & (c2 >= 0.7) & (12 * (lags / l2).log2().abs() <= 1)).sum())
        total_voiced += nv
        total_pitch += np_
        if item.get("gender") == 0:
            male_v += nv
            male_p += np_
        elif item.get("gender") == 1:
            fem_v += nv
            fem_p += np_
        total_samples += len(wave)
        total_bytes += len(wire)
        total_words += len(pkt.indices)
    if was_training:
        model.train()
    return {
        "estoi": float(np.mean(estois)) if estois else 0.0,
        "pesq_wb": float(np.mean(pesqs)) if pesqs else 0.0,
        "snr_db": float(10.0 * math.log10(total_energy / max(total_sse, 1e-12))),
        "level_db": float(10.0 * math.log10(max(total_dec_energy, 1e-12) / max(total_energy, 1e-12))),
        "pitch_fraction": float(total_pitch / max(1, total_voiced)),
        "male_pitch": float(male_p / max(1, male_v)),
        "fem_pitch": float(fem_p / max(1, fem_v)),
        "token_hz": float(SAMPLE_RATE * total_words / total_samples),
        "wire_bps": float(8.0 * SAMPLE_RATE * total_bytes / total_samples),
    }


@torch.inference_mode()
def evaluate_flac_panel(
    model: NeuralAdaptiveCodec,
    flac_dir: Path,
    *,
    max_items: int = 16,
    target_hz: float | None = None,
) -> dict[str, float]:
    """Quick validation on a LibriSpeech FLAC directory (eSTOI, PESQ-WB, SNR, Pitch, tok/s)."""
    entries = load_or_build_flac_index(flac_dir)
    step_stride = max(1, len(entries) // max(1, max_items))
    selected = entries[::step_stride][:max_items]
    estois, pesqs = [], []
    total_energy, total_sse, total_dec_energy = 0.0, 0.0, 0.0
    total_voiced, total_pitch = 0, 0
    total_samples, total_bytes, total_words = 0, 0, 0
    was_training = model.training
    model.eval()
    for rel, _ in selected:
        wave, _ = sf.read(flac_dir / rel, dtype="float32")
        if wave.ndim == 2:
            wave = wave.mean(axis=1)
        x = torch.from_numpy(wave)[None]
        opts = {"target_hz": target_hz} if target_hz is not None else {}
        pkt = model.encode_packet(x, **opts)
        wire = pkt.to_bytes()
        y = model.decode_packet(wire)[0]
        m = measures(wave, y.numpy())
        if m["estoi"] is not None:
            estois.append(m["estoi"])
        if m["pesq_wb"] is not None:
            pesqs.append(m["pesq_wb"])
        total_energy += float(x[0].double().square().sum())
        total_sse += float((x[0] - y).double().square().sum())
        total_dec_energy += float(y.double().square().sum())
        rms, lags, c = periodic_frames(x[0])
        _, l2, c2 = periodic_frames(y)
        voice = (rms > 0.05 * rms.max()) & (c >= 0.8)
        total_voiced += int(voice.sum())
        total_pitch += int((voice & (c2 >= 0.7) & (12 * (lags / l2).log2().abs() <= 1)).sum())
        total_samples += len(wave)
        total_bytes += len(wire)
        total_words += len(pkt.indices)
    if was_training:
        model.train()
    return {
        "estoi": float(np.mean(estois)) if estois else 0.0,
        "pesq_wb": float(np.mean(pesqs)) if pesqs else 0.0,
        "snr_db": float(10.0 * math.log10(total_energy / max(total_sse, 1e-12))),
        "level_db": float(10.0 * math.log10(max(total_dec_energy, 1e-12) / max(total_energy, 1e-12))),
        "pitch_fraction": float(total_pitch / max(1, total_voiced)),
        "token_hz": float(SAMPLE_RATE * total_words / total_samples),
        "wire_bps": float(8.0 * SAMPLE_RATE * total_bytes / total_samples),
    }


def save_deployment(
    output: Path,
    ema: NeuralAdaptiveCodec,
    *,
    step: int,
    training_config: dict[str, object],
    val_summary: dict[str, object] | None = None,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": {k: v.detach().cpu() for k, v in ema.state_dict().items()},
        "model_config": ema.model_config(),
        "step": int(step),
        "training_config": training_config,
        "val_summary": val_summary,
    }
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staging = Path(tmp) / "deployment.pt"
        torch.save(payload, staging)
        staging.replace(output)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wav-dir", type=Path, default=Path("v4_codec/runs/mixed_korean_training/pool"))
    p.add_argument(
        "--extra-flac-dir",
        type=Path,
        default=None,
        help="Optional large FLAC/WAV corpus (e.g. LibriSpeech train-clean-360).",
    )
    p.add_argument(
        "--extra-mix-ratio",
        type=float,
        default=0.75,
        help="Fraction of batch crops drawn from --extra-flac-dir.",
    )
    p.add_argument(
        "--extra-val-dir",
        type=Path,
        default=None,
        help="Optional extra FLAC validation directory (e.g. LibriSpeech test-clean).",
    )
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--val-panel", type=Path, default=Path("v4_codec/runs/fleurs_korean_validation24"))
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument(
        "--quantizer",
        choices=("continuous", "duration_ema_rvq", "ema_rvq", "simvq_rvq", "ifsq7", "bsq14"),
        default="continuous",
    )
    p.add_argument(
        "--decoder-type",
        choices=("complex_dual_res", "dual_res_vocos", "vocos", "nsf_vocos", "laplacian500", "hifigan"),
        default="dual_res_vocos",
    )
    p.add_argument(
        "--objective",
        choices=("clean_stft", "clean_dac"),
        default="clean_dac",
        help="clean_stft: MRComplexSTFT only; clean_dac: canonical DAC/Vocos 2-term (MultiScaleMel + MPD/MRD GAN).",
    )
    p.add_argument(
        "--enc-complex-stft",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use pure phase-preserving complex STFT encoder frontend instead of Mel+F0.",
    )
    p.add_argument(
        "--router-kind",
        choices=("mel_probe", "latent_rd"),
        default="latent_rd",
        help="latent_rd uses pure bottleneck self-consistency distortion with zero auxiliary probe loss.",
    )
    p.add_argument("--dim", type=int, default=320)
    p.add_argument("--base-channels", type=int, default=32)
    p.add_argument("--code-dim", type=int, default=64)
    p.add_argument("--enc-n-fft", type=int, default=1024)
    p.add_argument("--no-rotation-ste", action="store_true")
    p.add_argument(
        "--implicit-duration",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Embed ImplicitDurationModule inside the decoder (no duration bits transmitted).",
    )
    p.add_argument(
        "--dur-weight", type=float, default=1.0, help="Weight on implicit duration CE + length loss."
    )
    p.add_argument("--merge-tolerance", type=float, default=1.70)
    p.add_argument("--waveform-refiner", action="store_true", default=False)
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--warmup-cont-steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--segment-sec", type=float, default=1.28)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--disc-lr", type=float, default=2e-4)
    p.add_argument("--grad-clip", type=float, default=10.0)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--ema-decay", type=float, default=0.997)
    p.add_argument("--gan-start-step", type=int, default=0)
    p.add_argument("--gan-ramp-steps", type=int, default=100)
    p.add_argument("--gan-weight", type=float, default=1.0)
    p.add_argument("--fm-weight", type=float, default=2.0)
    p.add_argument("--mel-weight", type=float, default=45.0)
    p.add_argument("--f0-balanced-sampler", action="store_true", default=True)
    p.add_argument("--no-f0-balanced-sampler", dest="f0_balanced_sampler", action="store_false")
    p.add_argument("--no-gan", action="store_true")
    p.add_argument("--use-gan", dest="no_gan", action="store_false")
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--seed", type=int, default=49)
    p.add_argument("--device", type=str, default="auto", help="auto (cuda > mps > cpu), cuda, mps, or cpu.")
    p.add_argument(
        "--amp",
        action="store_true",
        default=False,
        help="Enable bfloat16 mixed-precision forward on CUDA/MPS.",
    )
    p.add_argument("--compile", action="store_true", default=False, help="Enable torch.compile on CUDA GPUs.")
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--eval-count", type=int, default=16)
    p.add_argument("--resume", type=Path, default=None)
    return p


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    if requested == "mps" and not torch.backends.mps.is_available():
        return torch.device("cpu")
    return torch.device(requested)


def load_warmstart_state(
    model: NeuralAdaptiveCodec, state_dict: dict[str, torch.Tensor]
) -> tuple[list[str], list[str]]:
    """Load checkpoint weights, automatically remapping explicit span expanders into decoder's ImplicitDurationModule."""
    mapped: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        if model.implicit_duration and (k.startswith("span_expanders.") or k.startswith("frame_position.")):
            mapped[f"decoder.implicit_duration_module.{k}"] = v
        else:
            mapped[k] = v
    missing, unexpected = model.load_state_dict(mapped, strict=False)
    if (
        model.implicit_duration
        and hasattr(model.decoder, "head_128")
        and model.decoder.head_128.bias is not None
    ):
        with torch.no_grad():
            model.decoder.head_128.bias.zero_()
    return list(missing), list(unexpected)


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.steps < 1 or args.log_every < 1:
        raise ValueError("steps and log-every must be positive")
    if args.eval_every > 0 and not (args.val_panel / "manifest.json").is_file():
        raise ValueError("Provide --val-panel with manifest.json or use --eval-every 0")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = resolve_device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    use_amp = bool(args.amp and device.type in ("cuda", "mps"))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    pool = build_wav_dir_cache(args.wav_dir, sample_accurate=True)
    items = pool["items"]
    indices = pool["splits"]["train"]
    train_minutes = pool["train_seconds"] / 60
    fingerprint = hashlib.sha256()
    for index in indices:
        item = items[index]
        name = str(Path(item["member"]).relative_to(args.wav_dir)).encode()
        fingerprint.update(len(name).to_bytes(4, "little") + name)
        fingerprint.update(hashlib.sha256(item["audio"].numpy().tobytes()).digest())
    pool_sha256 = fingerprint.hexdigest()

    train_dataset = SyncedAudioWhisperDataset(items, indices, args.segment_sec)

    if args.f0_balanced_sampler:
        buckets = []
        for i in indices:
            it = items[i]
            spk = it["speaker"]
            if spk == "fleurs_class_0":
                rms, lags, c = periodic_frames(it["audio"])
                v = (rms > 0.05 * rms.max()) & (c >= 0.8)
                f0 = float((SAMPLE_RATE / lags[v]).median()) if v.any() else 150.0
                buckets.append("male_deep" if f0 < 140.0 else "male_mid")
            else:
                buckets.append(spk)
        bcnt = Counter(buckets)
        target_w = {
            "male_deep": 0.30,
            "male_mid": 0.18,
            "fleurs_class_1": 0.26,
            "genshin_Nahida": 0.13,
            "genshin_Paimon": 0.13,
        }
        sample_weights = [target_w.get(b, 0.25) / bcnt[b] for b in buckets]
    else:
        speakers = [items[i]["speaker"] for i in indices]
        spk_counts = Counter(speakers)
        sample_weights = [1.0 / spk_counts[s] for s in speakers]

    extra_entries: list[tuple[str, int]] = []
    extra_hours = 0.0
    if args.extra_flac_dir is not None:
        extra_entries = load_or_build_flac_index(args.extra_flac_dir)
        extra_hours = sum(n for _, n in extra_entries) / float(SAMPLE_RATE * 3600)
        extra_ds = StreamingFlacDataset(
            args.extra_flac_dir,
            extra_entries,
            args.segment_sec,
            whisper_dim=0,
        )
        mixed_ds = MixedCorpusDataset(
            train_dataset,
            sample_weights,
            extra_ds,
            secondary_ratio=args.extra_mix_ratio,
        )
        train_loader = DataLoader(
            mixed_ds,
            batch_size=min(args.batch_size, len(mixed_ds)),
            shuffle=True,
            drop_last=True,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=args.num_workers > 0,
        )
    else:
        sampler = WeightedRandomSampler(
            sample_weights,
            len(sample_weights),
            replacement=True,
            generator=torch.Generator().manual_seed(args.seed),
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=min(args.batch_size, len(train_dataset)),
            sampler=sampler,
            drop_last=True,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
        )

    model = NeuralAdaptiveCodec(
        dim=args.dim,
        base_channels=args.base_channels,
        quantizer_kind=args.quantizer,
        decoder_type=args.decoder_type,
        code_dim=args.code_dim,
        enc_n_fft=args.enc_n_fft,
        use_rotation_ste=not args.no_rotation_ste,
        target_token_hz=37.5,
        rate_mode="adaptive",
        merge_tolerance=args.merge_tolerance,
        use_waveform_refiner=args.waveform_refiner,
        normalize_packet_level=True,
        packet_max_hz=37.5,
        implicit_duration=args.implicit_duration,
        enc_complex_stft=args.enc_complex_stft,
        router_kind=args.router_kind,
    ).to(device)
    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=True)
        missing, unexpected = load_warmstart_state(model, ckpt["model"])
        if missing or unexpected:
            print(f"[resume] warmstart missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    if args.compile and device.type == "cuda":
        model = torch.compile(model)

    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    clean_stft_fn = MRComplexSTFTLoss().to(device) if args.objective == "clean_stft" else None
    clean_mel_fn = MultiScaleMelLoss().to(device) if args.objective == "clean_dac" else None
    use_gan = not args.no_gan
    disc = CombinedDiscriminator().to(device) if use_gan else None

    g_params = list(model.parameters())
    opt_g = torch.optim.AdamW(g_params, lr=args.lr, betas=(0.8, 0.99), weight_decay=args.weight_decay)
    warmup = min(200, max(10, args.steps // 25))
    sched_g = torch.optim.lr_scheduler.LambdaLR(opt_g, lambda s: _lr_scale(s, args.steps, warmup))

    opt_mpd = (
        torch.optim.AdamW(disc.mpd.parameters(), lr=args.disc_lr, betas=(0.8, 0.99), weight_decay=1e-4)
        if disc is not None
        else None
    )
    opt_mrd = (
        torch.optim.AdamW(disc.mrd.parameters(), lr=args.disc_lr, betas=(0.8, 0.99), weight_decay=1e-4)
        if disc is not None
        else None
    )

    training_config = {
        "wav_dir": str(args.wav_dir),
        "pool_sha256": pool_sha256,
        "train_records": len(train_dataset),
        "train_minutes": round(train_minutes, 3),
        "extra_flac_dir": str(args.extra_flac_dir) if args.extra_flac_dir is not None else None,
        "extra_files": len(extra_entries),
        "extra_hours": round(extra_hours, 2),
        "extra_mix_ratio": args.extra_mix_ratio if args.extra_flac_dir is not None else 0.0,
        "quantizer": args.quantizer,
        "decoder_type": args.decoder_type,
        "objective": args.objective,
        "enc_complex_stft": args.enc_complex_stft,
        "router_kind": args.router_kind,
        "implicit_duration": args.implicit_duration,
        "dur_weight": args.dur_weight if args.implicit_duration else 0.0,
        "amp": use_amp,
        "dim": args.dim,
        "base_channels": args.base_channels,
        "code_dim": args.code_dim,
        "enc_n_fft": args.enc_n_fft,
        "use_rotation_ste": not args.no_rotation_ste,
        "steps": args.steps,
        "warmup_cont_steps": args.warmup_cont_steps,
        "batch_size": args.batch_size,
        "segment_sec": args.segment_sec,
        "lr": args.lr,
        "ema_decay": args.ema_decay,
        "use_gan": use_gan,
        "mel_weight": args.mel_weight,
        "gan_weight": args.gan_weight,
        "fm_weight": args.fm_weight,
        "grad_clip": args.grad_clip,
        "disc_lr": args.disc_lr,
        "merge_tolerance": args.merge_tolerance,
        "f0_balanced_sampler": args.f0_balanced_sampler,
        "augment": not args.no_augment,
        "seed": args.seed,
        "device": str(device),
        "parameter_count": model.parameter_count,
    }
    (args.output_dir / "launch.json").write_text(json.dumps(training_config, indent=2))
    print(
        f"[neural_adaptive] params={model.parameter_count:,} obj={args.objective} quantizer={args.quantizer} "
        f"decoder={args.decoder_type} router={args.router_kind} implicit_dur={args.implicit_duration} "
        f"enc_cplx={args.enc_complex_stft} dim={args.dim} code_dim={args.code_dim} "
        f"train={len(train_dataset)} ({train_minutes:.2f}m) extra={len(extra_entries)} ({extra_hours:.1f}h) "
        f"gan={use_gan} amp={use_amp} device={device}",
        flush=True,
    )

    # 5-rate schedule ensures all 4 duration spans (w=1,2,3,4) are densely trained every batch.
    rate_choices = (12.5, 16.67, 25.0, 37.5, 50.0)
    rate_weights = (0.20, 0.15, 0.20, 0.30, 0.15)

    is_continuous = isinstance(model.quantizer, ContinuousBottleneck)
    code_counts = torch.zeros(max(1, model.codebook_size), dtype=torch.long)
    best_score = -1e9
    best_val_estoi = -1.0
    history: list[dict[str, float | int]] = []
    started = time.monotonic()
    iterator = iter(train_loader)
    model.train()
    if disc is not None:
        disc.train()

    for step in range(1, args.steps + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            batch = next(iterator)

        supports_bypass = isinstance(model.quantizer, (EMARVQ14Bit, DurationSpecializedEMARVQ14Bit))
        in_cont_warmup = (
            (not is_continuous)
            and args.warmup_cont_steps > 0
            and supports_bypass
            and step <= args.warmup_cont_steps
        )
        if supports_bypass:
            if step == 1 and in_cont_warmup:
                if isinstance(model.quantizer, DurationSpecializedEMARVQ14Bit):
                    model.quantizer.set_continuous_bypass(True)
                else:
                    model.quantizer._continuous_bypass = True
            elif args.warmup_cont_steps > 0 and step == args.warmup_cont_steps + 1:
                if isinstance(model.quantizer, DurationSpecializedEMARVQ14Bit):
                    model.quantizer.set_continuous_bypass(False)
                else:
                    model.quantizer._continuous_bypass = False
                _kmeans_init_from_loader(model, train_loader, device, n_batches=32, iters=20)
                ema.load_state_dict(model.state_dict())
                code_counts.zero_()

        target = batch["audio"].to(device=device, dtype=torch.float32, non_blocking=True)
        sample_mask = batch["sample_mask"].to(device=device, dtype=torch.bool, non_blocking=True)
        frame_mask = batch["frame_mask"].to(device=device, dtype=torch.bool, non_blocking=True)
        if not args.no_augment:
            target, sample_mask, _, _ = _augment_synced_batch(target, sample_mask, frame_mask)
        else:
            target = target.masked_fill(~sample_mask, 0.0)

        per_item_hz = random.choices(rate_choices, weights=rate_weights, k=target.shape[0])

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            generated, _, stats = model(
                target,
                sample_mask,
                return_stats=True,
                per_item_target_hz=per_item_hz,
                boundary_surrogate=(step > 200) if is_continuous else (not in_cont_warmup),
            )
        generated = generated.float()

        gan_alpha = 0.0
        if use_gan and step > args.gan_start_step:
            gan_alpha = min(1.0, float(step - args.gan_start_step) / float(max(1, args.gan_ramp_steps)))

        d_loss_val = 0.0
        if disc is not None and gan_alpha > 0.0:
            opt_mpd.zero_grad(set_to_none=True)
            opt_mrd.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                rm, rs = disc.forward_split(target)
                fm_d, fs_d = disc.forward_split(generated.detach())
                lm = _hinge_d_loss(rm, fm_d) / len(rm)
                ls = _hinge_d_loss(rs, fs_d) / len(rs)
            (lm.float() + ls.float()).backward()
            torch.nn.utils.clip_grad_norm_(disc.mpd.parameters(), 10.0)
            torch.nn.utils.clip_grad_norm_(disc.mrd.parameters(), 10.0)
            opt_mpd.step()
            opt_mrd.step()
            d_loss_val = float((lm + ls).detach())

        opt_g.zero_grad(set_to_none=True)
        vq_loss = stats["vq_loss"]
        probe_loss = stats["probe_loss"]
        dur_loss = stats.get("dur_loss", generated.new_zeros(()))
        dur_acc_val = float(stats["dur_acc"].detach()) if "dur_acc" in stats else 0.0

        if clean_stft_fn is not None:
            # Pure clean objective: ONLY MRComplexSTFTLoss (+ structural duration CE if implicit_duration).
            c_losses = clean_stft_fn(generated, target, sample_mask)
            losses = {
                "mel_loss": c_losses["log_mag"],
                "stft_mag_loss": c_losses["cplx"],
                "phase_loss": generated.new_zeros(()),
                "rms_loss": generated.new_zeros(()),
            }
            ac_loss = generated.new_zeros(())
            g_total = c_losses["total"] + (args.dur_weight * dur_loss if args.implicit_duration else 0.0)
        else:
            # Canonical DAC / Vocos clean 2-term objective: MultiScaleMel + MPD/MRD GAN (+ structural dur CE).
            mel_l = clean_mel_fn(generated, target, sample_mask)
            losses = {
                "mel_loss": mel_l,
                "stft_mag_loss": generated.new_zeros(()),
                "phase_loss": generated.new_zeros(()),
                "rms_loss": generated.new_zeros(()),
            }
            ac_loss = generated.new_zeros(())
            g_total = args.mel_weight * mel_l + (
                args.dur_weight * dur_loss if args.implicit_duration else 0.0
            )
        g_adv_val, fm_val = 0.0, 0.0
        if disc is not None and gan_alpha > 0.0:
            for p in disc.parameters():
                p.requires_grad_(False)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                rm, rs = disc.forward_split(target)
                fm_g, fs_g = disc.forward_split(generated)
                gm, fmm = _hinge_g_and_fm_loss(rm, fm_g)
                gs, fms = _hinge_g_and_fm_loss(rs, fs_g)
            g_total = g_total + gan_alpha * (
                args.gan_weight * (gm.float() + gs.float()) + args.fm_weight * (fmm.float() + fms.float())
            )
            g_adv_val = float((gm + gs).detach())
            fm_val = float((fmm + fms).detach())
            for p in disc.parameters():
                p.requires_grad_(True)

        g_total.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(g_params, args.grad_clip))
        opt_g.step()
        sched_g.step()

        ema_step = step if (is_continuous or in_cont_warmup) else max(1, step - args.warmup_cont_steps)
        _update_ema(ema, model, ema_step, args.ema_decay)

        if not is_continuous and not in_cont_warmup:
            valid_indices = stats["indices"][stats["mask"]].detach().cpu()
            code_counts += torch.bincount(valid_indices, minlength=model.codebook_size)

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            if is_continuous:
                z_valid = stats["continuous_z"][stats["mask"]].detach().float()
                z_std = float(z_valid.std(dim=0).mean()) if z_valid.shape[0] > 1 else 0.0
                code_util_val = round(z_std, 4)
                perplexity = 0.0
            else:
                probs = code_counts.float() / code_counts.sum().clamp_min(1)
                active = probs > 0
                perplexity = (
                    float((-(probs[active] * probs[active].log()).sum()).exp()) if active.any() else 0.0
                )
                code_util_val = round(float(active.float().mean()), 4)
            token_hz = float(50.0 * stats["mask"].sum().float() / stats["durations"].sum().clamp_min(1))
            row = {
                "step": step,
                "stage": "cont" if (is_continuous or in_cont_warmup) else "disc",
                "seconds": round(time.monotonic() - started, 2),
                "total_loss": round(float(g_total.detach()), 4),
                "mel_loss": round(float(losses["mel_loss"].detach()), 4),
                "stft_mag": round(float(losses["stft_mag_loss"].detach()), 4),
                "phase_loss": round(float(losses["phase_loss"].detach()), 4),
                "ac_loss": round(float(ac_loss.detach()), 4),
                "rms_loss": round(float(losses["rms_loss"].detach()), 4),
                "vq_loss": round(float(vq_loss.detach()), 4),
                "probe_loss": round(float(probe_loss.detach()), 4),
                "dur_loss": round(float(dur_loss.detach()), 4),
                "dur_acc": round(dur_acc_val, 4),
                "d_loss": round(d_loss_val, 4),
                "g_adv": round(g_adv_val, 4),
                "fm_loss": round(fm_val, 4),
                "grad_norm": round(grad_norm, 3),
                "token_hz": round(token_hz, 2),
                "z_std" if is_continuous else "code_util": code_util_val,
                "perplexity": round(perplexity, 1),
                "lr": round(opt_g.param_groups[0]["lr"], 6),
            }
            history.append(row)
            print(json.dumps(row), flush=True)

        if args.eval_every > 0 and not in_cont_warmup and (step % args.eval_every == 0 or step == args.steps):
            val_auto = evaluate_fleurs_panel(ema, args.val_panel, max_items=args.eval_count)
            val_min = evaluate_fleurs_panel(
                ema, args.val_panel, max_items=min(8, args.eval_count), target_hz=12.5
            )
            val_summary = {"auto": val_auto, "min_12_5hz": val_min}
            if args.extra_val_dir is not None and args.extra_val_dir.exists():
                val_summary["extra_auto"] = evaluate_flac_panel(
                    ema, args.extra_val_dir, max_items=args.eval_count
                )
            print(json.dumps({"eval_step": step, **val_summary}), flush=True)
            save_deployment(
                args.output_dir / "deployment.pt",
                ema,
                step=step,
                training_config=training_config,
                val_summary=val_summary,
            )
            composite = (
                val_auto["estoi"]
                + 0.20 * max(0.0, val_auto["pesq_wb"] - 1.0)
                + 0.15 * val_auto["pitch_fraction"]
                + 0.20 * val_min["estoi"]
            )
            if val_auto["estoi"] > best_val_estoi:
                best_val_estoi = val_auto["estoi"]
            if composite > best_score:
                best_score = composite
                save_deployment(
                    args.output_dir / "best_deployment.pt",
                    ema,
                    step=step,
                    training_config=training_config,
                    val_summary=val_summary,
                )

    if args.eval_every <= 0 or in_cont_warmup:
        save_deployment(args.output_dir / "deployment.pt", ema, step=step, training_config=training_config)

    (args.output_dir / "metrics.json").write_text(
        json.dumps(
            {
                "training_config": training_config,
                "best_val_estoi": best_val_estoi,
                "best_composite": best_score,
                "history": history,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
