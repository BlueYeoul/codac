"""Measure reconstruction from V4I bytes on a manifest of 16 kHz mono clips."""

import argparse
import json
import math
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .adaptive import ImplicitContinuousPacket
from .diagnose_allocation import compare_partition_order
from .metrics import measures, periodic_frames
from .model import SAMPLE_RATE, load_v4_checkpoint


def normalized(text: str) -> str:
    return "".join(
        character.lower() for character in unicodedata.normalize("NFC", text) if character.isalnum()
    )


def edits(reference: str, hypothesis: str) -> int:
    previous = list(range(len(hypothesis) + 1))
    for i, left in enumerate(reference, 1):
        current = [i]
        for j, right in enumerate(hypothesis, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (left != right)))
        previous = current
    return previous[-1]


def transcribe(recognizer, processor, waveform, language):
    inputs = processor(
        waveform.numpy(), sampling_rate=SAMPLE_RATE, return_attention_mask=True, return_tensors="pt"
    )
    tokens = recognizer.generate(
        input_features=inputs.input_features,
        attention_mask=inputs.attention_mask,
        language=language,
        task="transcribe",
        do_sample=False,
        max_new_tokens=128,
        return_timestamps=False,
    )
    return processor.batch_decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]


def _score_wave(x: torch.Tensor, y: torch.Tensor) -> dict[str, float | int | None]:
    m = measures(x.numpy(), y.numpy())
    rms, lags, c = periodic_frames(x)
    _, l2, c2 = periodic_frames(y)
    voice = (rms > 0.05 * rms.max()) & (c >= 0.8)
    pitch = voice & (c2 >= 0.7) & (12.0 * (lags / l2).log2().abs() <= 1.0)
    return {
        "estoi": m["estoi"],
        "pesq_wb": m["pesq_wb"],
        "sse": float((x - y).double().square().sum()),
        "decoded_energy": float(y.double().square().sum()),
        "voiced": int(voice.sum()),
        "pitch": int(pitch.sum()),
    }


def _paired_ci(deltas: list[float], seed: int = 49) -> dict[str, object]:
    arr = np.asarray(deltas, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(arr), size=(5000, len(arr)))
    means = arr[idx].mean(axis=1)
    return {
        "mean": float(arr.mean()),
        "improved": int((arr > 0).sum()),
        "total": int(len(arr)),
        "interval_95": np.quantile(means, [0.025, 0.975]).tolist(),
    }


def _summarize_rows(rows: list[dict], mode_names: tuple[str, ...]) -> dict[str, dict]:
    energy = sum(r["energy"] for r in rows)
    samples = sum(r["samples"] for r in rows)
    chars = sum(r["chars"] for r in rows)
    summary: dict[str, dict] = {}
    for name in mode_names:
        items = [r["modes"][name] for r in rows]
        estois = [m["estoi"] for m in items if m["estoi"] is not None]
        pesqs = [m["pesq_wb"] for m in items if m["pesq_wb"] is not None]
        sse = sum(m["sse"] for m in items)
        dec_energy = sum(m["decoded_energy"] for m in items)
        voiced = sum(m["voiced"] for m in items)
        pitch = sum(m["pitch"] for m in items)
        entry = {
            "estoi": float(np.mean(estois)) if estois else None,
            "pesq_wb": float(np.mean(pesqs)) if pesqs else None,
            "snr_db": float(10.0 * math.log10(energy / max(sse, 1e-12))),
            "level_db": float(10.0 * math.log10(max(dec_energy, 1e-12) / max(energy, 1e-12))),
            "pitch_fraction": float(pitch / max(1, voiced)),
            "token_hz": float(SAMPLE_RATE * sum(m["words"] for m in items) / samples),
            "wire_bps": float(8.0 * SAMPLE_RATE * sum(m["bytes"] for m in items) / samples),
        }
        if chars and "edits" in items[0]:
            entry["cer"] = float(sum(m["edits"] for m in items) / chars)
        summary[name] = entry
    return summary


@torch.inference_mode()
def evaluate(model, panel, *, target_hz=None, limit=None, asr=None, uniform=False):
    records = json.loads((panel / "manifest.json").read_text())["rows"][:limit]
    if not records:
        raise ValueError("Empty evaluation panel")
    rows = []
    for item in records:
        wave, sr = sf.read(panel / item["wave"], dtype="float32")
        if (
            sr != SAMPLE_RATE
            or wave.ndim != 1
            or len(wave) < 1024
            or not np.isfinite(wave).all()
            or not wave.any()
        ):
            raise ValueError(f"Expected non-silent 16 kHz mono speech in {item['wave']}")
        x = torch.from_numpy(wave)
        packet = model.encode_packet(x[None], target_hz=target_hz)
        wire = packet.to_bytes()
        parsed = ImplicitContinuousPacket.from_bytes(wire)
        y = model.decode_packet(wire)[0]
        if x.shape != y.shape or not y.isfinite().all():
            raise RuntimeError(f"Invalid decoded waveform for {item['wave']}")
        latent = model.quantizer.decode_continuous(parsed.latents[None])
        _, _, predicted = model.decoder.implicit_duration_module.predict_durations(latent)
        scores = _score_wave(x, y)
        scores.update(
            words=len(parsed.latents),
            bytes=len(wire),
            correct_durations=int((predicted[0] == packet.durations).sum()),
        )
        row = dict(
            id=item.get("id", item["wave"]),
            samples=len(wave),
            energy=float(x.double().square().sum()),
            chars=0,
            modes={"decoded": scores},
        )
        if uniform:
            row["delta"] = compare_partition_order(
                model, x[None], 0, 0, True, uniform=True, target_hz=target_hz
            )["uniform"]
        if asr:
            recognizer, processor, language = asr
            text = normalized(item["text"])
            if not text or len(wave) > 30 * SAMPLE_RATE:
                raise ValueError("Whisper evaluation needs a transcript and a clip up to 30 seconds")
            row["chars"] = len(text)
            for audio, metrics in [(x, row), (y, scores)]:
                hypothesis = transcribe(recognizer, processor, audio, language)
                metrics["edits"] = edits(text, normalized(hypothesis))
        rows.append(row)

    summary = _summarize_rows(rows, ("decoded",))["decoded"]
    metrics = [row["modes"]["decoded"] for row in rows]
    summary["duration_accuracy"] = sum(m["correct_durations"] for m in metrics) / sum(
        m["words"] for m in metrics
    )
    for name in ("estoi", "pesq_wb"):
        summary[name + "_count"] = sum(m[name] is not None for m in metrics)
    if asr:
        summary["source_cer"] = sum(row["edits"] for row in rows) / sum(row["chars"] for row in rows)
    if uniform:
        summary["learned_minus_uniform"] = {}
        for key in ("estoi", "pesq_wb", "snr_db"):
            values = [r["delta"][key] for r in rows if r["delta"][key] is not None]
            summary["learned_minus_uniform"][key] = _paired_ci(values) if values else None
    return {"count": len(rows), "target_hz": target_hz, "summary": summary, "rows": rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--panel", type=Path, required=True)
    p.add_argument("--target-hz", type=float)
    p.add_argument("--limit", type=int)
    p.add_argument("--uniform", action="store_true", help="Compare learned and uniformly spaced boundaries.")
    p.add_argument(
        "--whisper", choices=("ko", "en"), help="Compute Whisper-small CER in the specified language."
    )
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be positive")
    if args.output and (
        args.output.suffix != ".json" or args.output.resolve() == (args.panel / "manifest.json").resolve()
    ):
        p.error("Use a separate .json file for the report")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    model, payload = load_v4_checkpoint(args.checkpoint)
    asr = None
    if args.whisper:
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        name = "openai/whisper-small"
        asr = (
            WhisperForConditionalGeneration.from_pretrained(name).eval(),
            WhisperProcessor.from_pretrained(name),
            args.whisper,
        )
    report = evaluate(
        model, args.panel, target_hz=args.target_hz, limit=args.limit, asr=asr, uniform=args.uniform
    )
    report.update(step=payload.get("step"), whisper_language=args.whisper)
    print(json.dumps(report["summary"], indent=2))
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
