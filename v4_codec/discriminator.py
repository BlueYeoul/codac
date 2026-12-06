"""Multi-period waveform discriminator."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm


@dataclass
class CriticOutput:
    logits: torch.Tensor
    features: list[torch.Tensor]
    temporal_axis: int


class PeriodCritic(nn.Module):
    def __init__(self, period: int, base_channels: int = 16):
        super().__init__()
        self.period = period
        channels = (1, base_channels, 4 * base_channels, 8 * base_channels, 16 * base_channels)
        self.layers = nn.ModuleList(
            [
                weight_norm(
                    nn.Conv2d(
                        cin,
                        cout,
                        kernel_size=(5, 1),
                        stride=(3, 1),
                        padding=(2, 0),
                    )
                )
                for cin, cout in zip(channels[:-1], channels[1:], strict=True)
            ]
        )
        self.output = weight_norm(nn.Conv2d(channels[-1], 1, kernel_size=(3, 1), padding=(1, 0)))

    def forward(self, waveform: torch.Tensor) -> CriticOutput:
        if waveform.ndim == 2:
            waveform = waveform.unsqueeze(1)
        if waveform.ndim != 3 or waveform.shape[1] != 1:
            raise ValueError("waveform must have shape [B,S] or [B,1,S]")
        remainder = waveform.shape[-1] % self.period
        if remainder:
            waveform = F.pad(waveform, (0, self.period - remainder), mode="reflect")
        x = waveform.reshape(waveform.shape[0], 1, waveform.shape[-1] // self.period, self.period)
        features = []
        for layer in self.layers:
            x = F.leaky_relu(layer(x), negative_slope=0.1)
            features.append(x)
        logits = self.output(x)
        features.append(logits)
        return CriticOutput(logits=logits, features=features, temporal_axis=-2)


class MultiPeriodWaveformDiscriminator(nn.Module):
    def __init__(
        self,
        periods: tuple[int, ...] = (2, 3, 5, 7, 11),
        base_channels: int = 16,
    ):
        super().__init__()
        self.periods = periods
        self.critics = nn.ModuleList([PeriodCritic(period, base_channels) for period in periods])

    def forward(self, waveform: torch.Tensor) -> list[CriticOutput]:
        return [critic(waveform) for critic in self.critics]
