"""Perceptual quality and pitch measurements on decoded packets."""

import math
import warnings
from contextlib import contextmanager

import numpy as np
import torch
from pesq import PesqError, pesq
from pystoi import stoi

from .model import SAMPLE_RATE


@contextmanager
def fixed_estoi_noise():
    # pystoi's extended normalization adds a tiny random dither. Use the
    # same realization for paired waveform comparisons and preserve the caller's RNG.
    state = np.random.get_state()
    np.random.seed(0)
    try:
        yield
    finally:
        np.random.set_state(state)


def measures(reference, degraded):
    result, issues = {}, []
    try:
        result["pesq_wb"] = float(pesq(SAMPLE_RATE, reference, degraded, "wb"))
    except PesqError as error:
        result["pesq_wb"] = None
        issues.append(f"pesq_wb: {type(error).__name__}: {error}")
    for name, extended in (("stoi", False), ("estoi", True)):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            if extended:
                with fixed_estoi_noise():
                    value = float(stoi(reference, degraded, SAMPLE_RATE, extended=True))
            else:
                value = float(stoi(reference, degraded, SAMPLE_RATE, extended=False))
        if caught or not math.isfinite(value):
            result[name] = None
            issues.extend(f"{name}: {warning.message}" for warning in caught)
            if not math.isfinite(value):
                issues.append(f"{name}: non-finite score")
        else:
            result[name] = value
    result["issues"] = issues
    return result


def periodic_frames(audio):
    """Estimate a period from the earliest strong local autocorrelation peak."""
    frames = audio.unfold(0, 1024, 256)
    rms = frames.square().mean(-1).sqrt()
    frames = frames - frames.mean(-1, keepdim=True)
    lags = torch.arange(24, 202)
    ac = torch.fft.irfft(torch.fft.rfft(frames, 2048).abs().square(), 2048)[:, lags]
    energy = torch.nn.functional.pad(frames.square().cumsum(-1), (1, 0))
    norm = (energy[:, 1024 - lags] * (energy[:, -1:] - energy[:, lags])).clamp_min(1e-16).sqrt()
    ac = (ac / norm).clamp(-1, 1)
    mid = ac[:, 1:-1]
    peaks = (mid > ac[:, :-2]) & (mid >= ac[:, 2:])
    strength = mid.masked_fill(~peaks, -1)
    candidates = peaks & (mid >= 0.9 * strength.max(-1, keepdim=True).values.clamp_min(0))
    idx = candidates.int().argmax(-1)
    confidence = torch.where(candidates.any(-1), mid.gather(1, idx[:, None]).flatten(), 0.0)
    return rms, lags[1:-1][idx], confidence
