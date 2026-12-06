"""Re-encode at an equal token count to isolate boundary placement."""

from unittest.mock import patch

import torch

from .eval_sources import packet_rate_options


def waveform_snr(waveform, decoded):
    if decoded.shape != waveform.shape:
        raise ValueError("decoded packet and source lengths differ")
    error = (decoded - waveform).square().sum()
    return float(10 * torch.log10(waveform.square().sum().clamp_min(1e-12) / error.clamp_min(1e-12)))


def packet_snr(model, waveform, packet):
    return waveform_snr(waveform, model.decode_packet(packet.to_bytes()))


def compare_partition_order(
    model, audio, permutations, seed, perceptual=False, *, uniform=False, target_hz=None
):
    def measure(packet):
        waveform = model.decode_packet(packet.to_bytes())
        result = {"snr_db": waveform_snr(audio, waveform)}
        if perceptual:
            from .metrics import measures

            quality = measures(audio[0].numpy(), waveform[0].numpy())
            result.update(estoi=quality["estoi"], pesq_wb=quality["pesq_wb"], issues=quality["issues"])
        return result

    packet = model.encode_packet(audio, **packet_rate_options(model, target_hz))
    learned = measure(packet)

    def reencode(durations):
        ends = durations.cumsum(0)
        # Re-encode the source under the intervention so the packet budget stays fixed.
        partition = patch(
            "v4_codec.active_boundary.best_partition",
            return_value=list(zip((ends - durations).tolist(), durations.tolist(), strict=True)),
        )
        with partition:
            control = model.encode_packet(audio, **packet_rate_options(model, None))
        if not torch.equal(control.durations, durations) or len(control.to_bytes()) != len(packet.to_bytes()):
            raise RuntimeError("partition control did not preserve the assigned durations and byte budget")
        return measure(control)

    result = dict(learned_snr_db=learned["snr_db"])
    if uniform:
        words = len(packet.indices)
        edges = (torch.arange(words + 1) * int(packet.durations.sum()) + words // 2) // words
        regular = reencode(edges.diff())
        result["uniform"] = {
            k: learned[k] - regular[k] if learned[k] is not None and regular[k] is not None else None
            for k in learned
            if k != "issues"
        }
    if not permutations:
        return result
    generator = torch.Generator().manual_seed(seed)
    shuffled = [
        reencode(packet.durations[torch.randperm(len(packet.indices), generator=generator)])
        for _ in range(permutations)
    ]
    snrs = [m["snr_db"] for m in shuffled]
    result.update(shuffled_snr_db=snrs, delta_db=learned["snr_db"] - sum(snrs) / len(snrs))
    if perceptual:
        result.update(learned_measures=learned, shuffled_measures=shuffled)
        for metric in ("estoi", "pesq_wb"):
            values = [m[metric] for m in shuffled]
            result[f"{metric}_delta"] = (
                learned[metric] - sum(values) / len(values)
                if learned[metric] is not None and all(v is not None for v in values)
                else None
            )
    return result
