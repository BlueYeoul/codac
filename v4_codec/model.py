"""Load the exported EMA parameters and exact codec configuration."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .neural_adaptive import NeuralAdaptiveCodec
SAMPLE_RATE = 16_000


def load_v4_checkpoint(
    checkpoint_path: str | Path,
    *,
    device: str | torch.device = "cpu",
    use_raw: bool = False,
) -> tuple[NeuralAdaptiveCodec, dict[str, object]]:
    checkpoint = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
    config = checkpoint["model_config"]
    decoder_kind = str(config.get("decoder_kind", ""))
    from .neural_adaptive import NEURAL_ADAPTIVE_KIND, NeuralAdaptiveCodec

    if decoder_kind == NEURAL_ADAPTIVE_KIND:
        model = NeuralAdaptiveCodec(
            dim=int(config.get("dim", 320)),
            base_channels=int(config.get("base_channels", 32)),
            quantizer_kind=str(config.get("quantizer_kind", "simvq_rvq")),
            decoder_type=str(config.get("decoder_type", "vocos")),
            code_dim=int(config.get("code_dim", 64)),
            enc_n_fft=int(config.get("enc_n_fft", 512)),
            use_rotation_ste=bool(config.get("use_rotation_ste", True)),
            target_token_hz=float(config.get("target_token_hz", 37.5)),
            rate_mode=str(config.get("rate_mode", "adaptive")),
            window_radius=int(config.get("window_radius", 32)),
            merge_tolerance=float(config.get("merge_tolerance", 0.25)),
            use_waveform_refiner=bool(config.get("use_waveform_refiner", True)),
            normalize_packet_level=bool(config.get("normalize_packet_level", True)),
            packet_max_hz=config.get("packet_max_hz", 37.5),
            implicit_duration=bool(config.get("implicit_duration", False)),
            enc_complex_stft=bool(config.get("enc_complex_stft", False)),
            router_kind=str(config.get("router_kind", "mel_probe")),
        ).to(device)
        state_key = "model_raw" if use_raw and checkpoint.get("model_raw") is not None else "model"
        model.load_state_dict(checkpoint[state_key], strict=True)
        model.eval()
        return model, checkpoint
    raise ValueError(f"Unsupported decoder kind: {decoder_kind!r}")
