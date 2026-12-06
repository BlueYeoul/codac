"""Deterministic file-based split for the small in-memory training corpus."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import soundfile as sf
import torch
import torch.nn.functional as F

from .model import SAMPLE_RATE

TOKEN_SAMPLES = 1600


def _decode_waveform_tensor(
    waveform: torch.Tensor, sr: int, *, pad_frames: bool = True
) -> tuple[torch.Tensor, int]:
    waveform = waveform.mean(dim=0, keepdim=True)
    if sr != SAMPLE_RATE:
        import torchaudio

        waveform = torchaudio.functional.resample(waveform, sr, SAMPLE_RATE)
    audio = waveform.squeeze(0).to(dtype=torch.float32)
    if audio.numel() == 0:
        if not pad_frames:
            raise ValueError("sample-accurate audio must be nonempty")
        audio = torch.zeros(TOKEN_SAMPLES, dtype=torch.float32)
    tokens_10hz = max(1, math.ceil(audio.numel() / TOKEN_SAMPLES))
    if not pad_frames:
        return audio.clone(), tokens_10hz
    padded = tokens_10hz * TOKEN_SAMPLES
    if audio.numel() < padded:
        audio = F.pad(audio, (0, padded - audio.numel()))
    return audio[:padded].clone(), tokens_10hz


def build_wav_dir_cache(
    wav_dir: Path, *, max_files: int = 2000, sample_accurate: bool = False
) -> dict[str, object]:
    """Build deterministic train/val/test cache from any local folder of .wav/.flac files."""
    files = sorted(p for p in Path(wav_dir).rglob("*") if p.suffix.lower() in (".wav", ".flac", ".ogg"))[
        :max_files
    ]
    if len(files) < 6:
        raise ValueError(f"Need at least 6 audio files in {wav_dir}, found {len(files)}")
    items: dict[int, dict[str, object]] = {}
    for i, path in enumerate(files):
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        wf = torch.from_numpy(data.T.copy())
        audio, tokens_10hz = _decode_waveform_tensor(wf, int(sr), pad_frames=not sample_accurate)
        items[i] = {
            "audio": audio,
            "tokens_10hz": tokens_10hz,
            "speaker": path.parent.name or "spk",
            "text": path.stem,
            "member": str(path),
        }
        if sample_accurate:
            items[i]["valid_samples"] = audio.numel()
    n = len(files)
    n_val = max(2, min(32, n // 10))
    n_test = max(2, min(64, n // 10))
    order = sorted(range(n), key=lambda i: hashlib.blake2b(files[i].name.encode(), digest_size=8).digest())
    val_idx = order[:n_val]
    test_idx = order[n_val : n_val + n_test]
    train_idx = order[n_val + n_test :]
    train_eval_idx = train_idx[: min(32, len(train_idx))]
    train_seconds = sum(
        (items[i]["audio"].numel() if sample_accurate else items[i]["tokens_10hz"] * TOKEN_SAMPLES)
        / SAMPLE_RATE
        for i in train_idx
    )
    return {
        "sample_accurate": sample_accurate,
        "split_name": "wav_dir",
        "splits": {"train": train_idx, "train_eval": train_eval_idx, "val": val_idx, "test": test_idx},
        "items": items,
        "train_seconds": float(train_seconds),
    }
