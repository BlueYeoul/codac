"""Wire formats for continuous (V4I and V4C) and discrete ablations."""

import math
import struct
from dataclasses import dataclass

import torch

from .model import SAMPLE_RATE


@dataclass
class AdaptivePacket:
    indices: torch.Tensor
    durations: torch.Tensor
    samples: int
    level_exponent: int = 0

    def validate(self):
        if (
            self.indices.ndim != 1
            or self.durations.shape != self.indices.shape
            or self.indices.is_floating_point()
            or self.durations.is_floating_point()
            or self.samples < 1
            or self.samples > 0xFFFFFFFF
            or type(self.level_exponent) is not int
            or not -126 <= self.level_exponent <= 126
            or not self.indices.numel()
            or (self.indices < 0).any()
            or (self.indices >= 16384).any()
            or (self.durations < 1).any()
            or (self.durations > 4).any()
            or int(self.durations.sum()) != math.ceil(self.samples / 320)
        ):
            raise ValueError("invalid adaptive packet or inconsistent duration coverage")

    def to_bytes(self):
        self.validate()
        words = (self.indices.long().cpu() | ((self.durations.long().cpu() - 1) << 14)).tolist()
        tag = b"V4AR" if self.level_exponent == 0 else struct.pack("<3sb", b"V4G", self.level_exponent)
        return struct.pack("<4sI", tag, self.samples) + struct.pack(f"<{len(words)}H", *words)

    @classmethod
    def from_bytes(cls, data):
        if len(data) < 10 or (len(data) - 8) % 2:
            raise ValueError("truncated adaptive packet")
        magic, samples = struct.unpack_from("<4sI", data)
        if magic == b"V4AR":
            exponent = 0
        elif magic[:3] == b"V4G":
            exponent = struct.unpack_from("<b", magic, 3)[0]
        else:
            raise ValueError("unknown adaptive packet format")
        words = torch.tensor(struct.unpack_from(f"<{(len(data) - 8) // 2}H", data, 8), dtype=torch.long)
        result = cls(words & 16383, (words >> 14) + 1, samples, exponent)
        result.validate()
        return result

    @property
    def token_hz(self):
        return 50 * self.indices.numel() / int(self.durations.sum())

    @property
    def level_scale(self):
        return math.ldexp(1.0, self.level_exponent)

    @property
    def wire_bps(self):
        return 8 * len(self.to_bytes()) * SAMPLE_RATE / self.samples


@dataclass
class ContinuousAdaptivePacket:
    """Variable-rate (1..4 frames/token) continuous float16 packet without quantization."""

    latents: torch.Tensor
    durations: torch.Tensor
    samples: int
    level_exponent: int = 0

    @property
    def indices(self) -> torch.Tensor:
        """Placeholder length-K tensor for compatibility with discrete packet diagnostics."""
        return torch.zeros(self.durations.shape[0], dtype=torch.long)

    def validate(self):
        if (
            self.latents.ndim != 2
            or self.durations.ndim != 1
            or self.latents.shape[0] != self.durations.shape[0]
            or self.durations.is_floating_point()
            or not torch.isfinite(self.latents).all()
            or self.samples < 1
            or self.samples > 0xFFFFFFFF
            or type(self.level_exponent) is not int
            or not -126 <= self.level_exponent <= 126
            or not 1 <= self.durations.numel() <= 0xFFFF
            or not 1 <= self.latents.shape[1] <= 0xFFFF
            or (self.durations < 1).any()
            or (self.durations > 4).any()
            or int(self.durations.sum()) != math.ceil(self.samples / 320)
        ):
            raise ValueError("invalid continuous adaptive packet or inconsistent duration coverage")

    def to_bytes(self) -> bytes:

        self.validate()
        k, d = int(self.latents.shape[0]), int(self.latents.shape[1])
        header = struct.pack("<3sbIHH", b"V4C", self.level_exponent, self.samples, k, d)
        dur = (self.durations.long().cpu() - 1).tolist()
        packed_dur = bytearray((k + 3) // 4)
        for i, v in enumerate(dur):
            packed_dur[i >> 2] |= (v & 3) << ((i & 3) * 2)
        lat_bytes = (
            self.latents.detach()
            .cpu()
            .to(torch.float16)
            .contiguous()
            .numpy()
            .astype("<f2", copy=False)
            .tobytes()
        )
        return header + bytes(packed_dur) + lat_bytes

    @classmethod
    def from_bytes(cls, data: bytes) -> "ContinuousAdaptivePacket":
        import numpy as np

        if len(data) < 12 or data[:3] != b"V4C":
            raise ValueError("unknown or truncated continuous adaptive packet")
        _, exponent, samples, k, d = struct.unpack_from("<3sbIHH", data, 0)
        dur_bytes = (k + 3) // 4
        expected = 12 + dur_bytes + k * d * 2
        if len(data) != expected:
            raise ValueError(f"continuous packet size mismatch: got {len(data)}, expected {expected}")
        packed = data[12 : 12 + dur_bytes]
        dur = torch.tensor([((packed[i >> 2] >> ((i & 3) * 2)) & 3) + 1 for i in range(k)], dtype=torch.long)
        arr = np.frombuffer(data, dtype="<f2", count=k * d, offset=12 + dur_bytes).copy()
        latents = torch.from_numpy(arr).float().view(k, d)
        result = cls(latents, dur, int(samples), int(exponent))
        result.validate()
        return result

    @property
    def token_hz(self) -> float:
        return 50.0 * self.durations.numel() / int(self.durations.sum())

    @property
    def level_scale(self) -> float:
        return math.ldexp(1.0, self.level_exponent)

    @property
    def wire_bps(self) -> float:
        return 8.0 * len(self.to_bytes()) * SAMPLE_RATE / self.samples


@dataclass
class ImplicitContinuousPacket:
    """Variable-rate continuous float16 packet WITHOUT transmitted duration bytes (V4I).

    The wire bitstream carries only the 12-byte header and float16 token latents;
    the decoder's built-in ImplicitDurationModule predicts per-token durations at decode time.
    Optional sender-side `durations` is kept in memory for diagnostics only and never serialized.
    """

    latents: torch.Tensor
    samples: int
    level_exponent: int = 0
    durations: torch.Tensor | None = None

    @property
    def indices(self) -> torch.Tensor:
        return torch.zeros(self.latents.shape[0], dtype=torch.long)

    def validate(self):
        if (
            self.latents.ndim != 2
            or not torch.isfinite(self.latents).all()
            or self.samples < 1
            or self.samples > 0xFFFFFFFF
            or type(self.level_exponent) is not int
            or not -126 <= self.level_exponent <= 126
            or not 1 <= self.latents.shape[0] <= 0xFFFF
            or not 1 <= self.latents.shape[1] <= 0xFFFF
        ):
            raise ValueError("invalid implicit continuous packet")
        if self.durations is not None:
            if (
                self.durations.ndim != 1
                or self.durations.shape[0] != self.latents.shape[0]
                or self.durations.is_floating_point()
                or (self.durations < 1).any()
                or (self.durations > 4).any()
                or int(self.durations.sum()) != math.ceil(self.samples / 320)
            ):
                raise ValueError("invalid sender-side durations metadata")

    def to_bytes(self) -> bytes:

        self.validate()
        k, d = int(self.latents.shape[0]), int(self.latents.shape[1])
        header = struct.pack("<3sbIHH", b"V4I", self.level_exponent, self.samples, k, d)
        lat_bytes = (
            self.latents.detach()
            .cpu()
            .to(torch.float16)
            .contiguous()
            .numpy()
            .astype("<f2", copy=False)
            .tobytes()
        )
        return header + lat_bytes

    @classmethod
    def from_bytes(cls, data: bytes) -> "ImplicitContinuousPacket":
        import numpy as np

        if len(data) < 12 or data[:3] != b"V4I":
            raise ValueError("unknown or truncated implicit continuous packet")
        _, exponent, samples, k, d = struct.unpack_from("<3sbIHH", data, 0)
        expected = 12 + k * d * 2
        if len(data) != expected:
            raise ValueError(f"implicit packet size mismatch: got {len(data)}, expected {expected}")
        arr = np.frombuffer(data, dtype="<f2", count=k * d, offset=12).copy()
        latents = torch.from_numpy(arr).float().view(k, d)
        result = cls(latents, int(samples), int(exponent), durations=None)
        result.validate()
        return result

    @property
    def token_hz(self) -> float:
        return 50.0 * self.latents.shape[0] / math.ceil(self.samples / 320)

    @property
    def level_scale(self) -> float:
        return math.ldexp(1.0, self.level_exponent)

    @property
    def wire_bps(self) -> float:
        return 8.0 * len(self.to_bytes()) * SAMPLE_RATE / self.samples
