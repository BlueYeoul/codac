"""Unit tests for the active adaptive neural speech codec (V4I and ablations)."""

from __future__ import annotations

import math

import pytest
import soundfile as sf
import torch

from . import active_boundary
from .__main__ import main as cli_main
from .adaptive import AdaptivePacket, ContinuousAdaptivePacket, ImplicitContinuousPacket
from .diagnose_allocation import compare_partition_order
from .eval_sources import packet_rate_options
from .model import SAMPLE_RATE, load_v4_checkpoint
from .neural_adaptive import (
    NeuralAdaptiveCodec,
    batched_span_marginals_gpu,
)
from .train_neural_adaptive import (
    MixedCorpusDataset,
    MultiScaleMelSTFTLoss,
    StreamingFlacDataset,
    SyncedAudioWhisperDataset,
    _augment_synced_batch,
    load_or_build_flac_index,
    load_warmstart_state,
)


@pytest.mark.parametrize("quantizer_kind", ["duration_ema_rvq", "ema_rvq", "simvq_rvq", "ifsq7", "bsq14"])
@pytest.mark.parametrize("decoder_type", ["dual_res_vocos", "nsf_vocos", "laplacian500", "hifigan", "vocos"])
def test_forward_gradients_and_packet_roundtrip(quantizer_kind: str, decoder_type: str, tmp_path):
    torch.manual_seed(7)
    model = NeuralAdaptiveCodec(
        dim=64,
        base_channels=8,
        quantizer_kind=quantizer_kind,
        decoder_type=decoder_type,
        code_dim=16,
        enc_n_fft=1024 if decoder_type == "dual_res_vocos" else 512,
        window_radius=8,
        merge_tolerance=0.2,
    )
    assert model.codebook_size == 16_384
    assert hasattr(model, "span_score")
    assert model.receiver_span_routing is True

    # Non-multiple-of-320 sample count with partial final frame.
    samples = 5000
    x = 0.3 * torch.randn(2, samples)
    mask = torch.ones(2, samples, dtype=torch.bool)
    mask[1, 4100:] = False

    model.train()
    y, latent, stats = model(x, mask, return_stats=True, per_item_target_hz=[37.5, 25.0])
    assert y.shape == x.shape
    loss_dict = MultiScaleMelSTFTLoss()(y, x, mask)
    total = (
        loss_dict["mel_loss"]
        + loss_dict["stft_mag_loss"]
        + loss_dict["phase_loss"]
        + loss_dict["wave_l1"]
        + stats["vq_loss"]
        + stats["probe_loss"]
    )
    total.backward()

    # Verify gradients reach every major submodule.
    assert model.encoder.stem.weight.grad is not None and model.encoder.stem.weight.grad.abs().sum() > 0
    assert model.span_score[-1].weight.grad is not None and model.span_score[-1].weight.grad.abs().sum() > 0
    assert model.mel_probe[-1].weight.grad is not None and model.mel_probe[-1].weight.grad.abs().sum() > 0
    if decoder_type == "nsf_vocos":
        dec_head = model.decoder.filter_head
    elif decoder_type == "laplacian500":
        dec_head = model.decoder.head_100.head
    elif decoder_type == "hifigan":
        dec_head = model.decoder.final_conv
    else:
        dec_head = model.decoder.istft_head
    assert dec_head.weight.grad is not None and dec_head.weight.grad.abs().sum() > 0

    # Save & reload via load_v4_checkpoint and verify exact V4AR/V4G packet roundtrip.
    model.eval()
    ckpt = tmp_path / f"{quantizer_kind}.pt"
    torch.save({"model": model.state_dict(), "model_config": model.model_config(), "step": 1}, ckpt)
    loaded, payload = load_v4_checkpoint(ckpt)
    assert payload["step"] == 1

    mono = x[:1, :4513]  # odd length
    for opts in ({}, {"target_hz": 12.5}, {"target_hz": 37.5}, {"target_hz": 50.0}, {"max_hz": 37.5}):
        pkt = loaded.encode_packet(mono, **opts)
        wire = pkt.to_bytes()
        parsed = AdaptivePacket.from_bytes(wire)
        assert parsed.samples == mono.shape[1]
        assert int(parsed.durations.sum()) == math.ceil(mono.shape[1] / 320)
        assert len(wire) == 8 + 2 * len(parsed.indices)
        decoded = loaded.decode_packet(wire)
        assert decoded.shape == mono.shape
        assert torch.isfinite(decoded).all()
        if "target_hz" in opts:
            expected_tokens = max(
                (math.ceil(mono.shape[1] / 320) + 3) // 4,
                int(math.ceil(mono.shape[1] / 320) * opts["target_hz"] / 50.0 + 0.5),
            )
            assert len(parsed.indices) == expected_tokens


def test_silence_compression_and_cli_and_timing_control(tmp_path):
    torch.manual_seed(11)
    model = NeuralAdaptiveCodec(
        dim=64,
        base_channels=8,
        quantizer_kind="simvq_rvq",
        code_dim=16,
        window_radius=8,
        merge_tolerance=0.5,
    ).eval()

    # Silence region should compress to width-4 (12.5 Hz) under max_hz ceiling.
    t = torch.linspace(0, 1.28, 20480)
    speech = 0.5 * torch.sin(2 * math.pi * 220 * t) + 0.2 * torch.randn_like(t)
    silenced = speech.clone()
    silenced[5120:15360] = 0.0
    pkt_sil = model.encode_packet(silenced[None], max_hz=37.5)
    density = 50.0 / pkt_sil.durations.float().repeat_interleave(pkt_sil.durations)
    mid_hz = float(density[16:48].mean())
    assert mid_hz <= 20.0, f"expected silence to compress strongly, got {mid_hz:.2f} Hz"

    # Verify compatibility with packet_rate_options and compare_partition_order (timing.py).
    opts = packet_rate_options(model, 37.5)
    assert opts == {"target_hz": 37.5}
    timing = compare_partition_order(model, speech[None], 0, 0, False, uniform=True, target_hz=37.5)
    assert "uniform" in timing and "snr_db" in timing["uniform"]

    # Verify CLI encode + decode exact match.
    ckpt = tmp_path / "deploy.pt"
    torch.save({"model": model.state_dict(), "model_config": model.model_config(), "step": 1}, ckpt)
    wav_in = tmp_path / "in.wav"
    pkt_out = tmp_path / "out.v4ar"
    wav_out = tmp_path / "out.wav"
    sf.write(wav_in, speech.numpy(), SAMPLE_RATE, subtype="FLOAT")
    cli_main(["encode", str(wav_in), str(pkt_out), "--checkpoint", str(ckpt)])
    cli_main(["decode", str(pkt_out), str(wav_out), "--checkpoint", str(ckpt)])
    decoded_cli, sr = sf.read(wav_out, dtype="float32")
    assert sr == SAMPLE_RATE and len(decoded_cli) == len(speech)
    direct = model.encode_packet(speech[None])
    assert pkt_out.read_bytes() == direct.to_bytes()
    assert torch.allclose(torch.from_numpy(decoded_cli), model.decode_packet(direct.to_bytes())[0], atol=1e-5)


def test_continuous_segmentation_gradients_packet_cli_and_timing(tmp_path):
    torch.manual_seed(13)
    model = NeuralAdaptiveCodec(
        dim=64,
        base_channels=8,
        quantizer_kind="continuous",
        decoder_type="dual_res_vocos",
        code_dim=16,
        enc_n_fft=1024,
        window_radius=8,
        merge_tolerance=0.4,
    )
    assert model.codebook_size == 0

    samples = 5000
    x = 0.3 * torch.randn(2, samples)
    mask = torch.ones(2, samples, dtype=torch.bool)
    mask[1, 4100:] = False

    model.train()
    y, latent, stats = model(x, mask, return_stats=True, per_item_target_hz=[37.5, 25.0])
    assert y.shape == x.shape
    assert "continuous_z" in stats and stats["continuous_z"].shape[-1] == 16
    loss_dict = MultiScaleMelSTFTLoss()(y, x, mask)
    total = (
        loss_dict["mel_loss"]
        + loss_dict["stft_mag_loss"]
        + loss_dict["phase_loss"]
        + stats["vq_loss"]
        + stats["probe_loss"]
    )
    total.backward()
    assert model.encoder.stem.weight.grad is not None and model.encoder.stem.weight.grad.abs().sum() > 0
    assert (
        model.quantizer.proj_in.weight.grad is not None
        and model.quantizer.proj_in.weight.grad.abs().sum() > 0
    )
    assert model.span_score[-1].weight.grad is not None and model.span_score[-1].weight.grad.abs().sum() > 0
    assert (
        model.decoder.istft_head.weight.grad is not None
        and model.decoder.istft_head.weight.grad.abs().sum() > 0
    )

    # Save & reload via load_v4_checkpoint and verify V4C continuous packet round-trip.
    model.eval()
    ckpt = tmp_path / "continuous.pt"
    torch.save({"model": model.state_dict(), "model_config": model.model_config(), "step": 1}, ckpt)
    loaded, _ = load_v4_checkpoint(ckpt)

    mono = x[:1, :4513]
    for opts in ({}, {"target_hz": 12.5}, {"target_hz": 37.5}, {"target_hz": 50.0}, {"max_hz": 37.5}):
        pkt = loaded.encode_packet(mono, **opts)
        assert isinstance(pkt, ContinuousAdaptivePacket)
        wire = pkt.to_bytes()
        parsed = ContinuousAdaptivePacket.from_bytes(wire)
        k = len(parsed.durations)
        assert parsed.samples == mono.shape[1]
        assert int(parsed.durations.sum()) == math.ceil(mono.shape[1] / 320)
        assert len(wire) == 12 + (k + 3) // 4 + k * 16 * 2
        decoded = loaded.decode_packet(wire)
        assert decoded.shape == mono.shape and torch.isfinite(decoded).all()

    # Silence compression, timing.py control, and CLI round-trip.
    t = torch.linspace(0, 1.28, 20480)
    speech = 0.5 * torch.sin(2 * math.pi * 220 * t) + 0.2 * torch.randn_like(t)
    silenced = speech.clone()
    silenced[5120:15360] = 0.0
    pkt_sil = loaded.encode_packet(silenced[None], max_hz=37.5)
    density = 50.0 / pkt_sil.durations.float().repeat_interleave(pkt_sil.durations)
    assert float(density[16:48].mean()) <= 20.0

    timing = compare_partition_order(loaded, speech[None], 0, 0, False, uniform=True, target_hz=37.5)
    assert "uniform" in timing and "snr_db" in timing["uniform"]

    wav_in = tmp_path / "in.wav"
    pkt_out = tmp_path / "out.v4c"
    wav_out = tmp_path / "out.wav"
    sf.write(wav_in, speech.numpy(), SAMPLE_RATE, subtype="FLOAT")
    cli_main(["encode", str(wav_in), str(pkt_out), "--checkpoint", str(ckpt)])
    cli_main(["decode", str(pkt_out), str(wav_out), "--checkpoint", str(ckpt)])
    decoded_cli, sr = sf.read(wav_out, dtype="float32")
    assert sr == SAMPLE_RATE and len(decoded_cli) == len(speech)
    direct = loaded.encode_packet(speech[None])
    assert pkt_out.read_bytes() == direct.to_bytes()
    assert torch.allclose(
        torch.from_numpy(decoded_cli), loaded.decode_packet(direct.to_bytes())[0], atol=1e-5
    )


def test_streaming_flac_and_mixed_corpus_dataset(tmp_path):
    flac_dir = tmp_path / "libri_mini"
    (flac_dir / "spk1").mkdir(parents=True)
    t = torch.linspace(0, 2.0, 32000)
    for i in range(3):
        sf.write(
            flac_dir / "spk1" / f"u{i}.flac",
            (0.2 * torch.sin(2 * math.pi * (200 + 30 * i) * t)).numpy(),
            SAMPLE_RATE,
        )

    entries = load_or_build_flac_index(flac_dir)
    assert len(entries) == 3
    extra_ds = StreamingFlacDataset(flac_dir, entries, segment_sec=1.28, whisper_dim=16)

    items = {0: {"audio": 0.2 * torch.sin(2 * math.pi * 220 * t), "member": "k0.wav", "speaker": "k"}}
    w_feats = {0: torch.ones(100, 16, dtype=torch.float16)}
    kor_ds = SyncedAudioWhisperDataset(items, [0], segment_sec=1.28, whisper_feats=w_feats)
    mixed = MixedCorpusDataset(kor_ds, [1.0], extra_ds, secondary_ratio=0.5)

    batch_rows = [kor_ds[0], extra_ds[0]]
    audio = torch.stack([r["audio"] for r in batch_rows])
    sm = torch.stack([r["sample_mask"] for r in batch_rows])
    fm = torch.stack([r["frame_mask"] for r in batch_rows])
    wf = torch.stack([r["whisper_feat"] for r in batch_rows])
    hw = torch.stack([r["has_whisper"] for r in batch_rows])
    assert hw.tolist() == [True, False]
    assert len(mixed) == 3
    _, _, _, sem_mask = _augment_synced_batch(
        audio, sm, fm, wf, has_whisper=hw, splice_prob=0.0, silence_prob=0.0
    )
    assert sem_mask[0].all() and not sem_mask[1].any()


def test_batched_gpu_span_marginals_matches_cpu_reference():
    torch.manual_seed(42)
    scores = torch.randn(3, 19, 4, requires_grad=True)
    counts = torch.tensor([19, 13, 7], dtype=torch.long)
    batched = batched_span_marginals_gpu(scores, counts, temperature=0.5)
    for b, n in enumerate(counts.tolist()):
        ref = active_boundary.span_marginals(scores[b, :n], temperature=0.5)
        assert torch.allclose(batched[b, :n], ref, atol=1e-5, rtol=1e-4)
        if n < 19:
            assert (batched[b, n:] == 0).all()
    batched.sum().backward()
    assert scores.grad is not None and torch.isfinite(scores.grad).all()


@pytest.mark.parametrize("decoder_type", ["complex_dual_res", "dual_res_vocos", "hifigan", "vocos"])
def test_implicit_duration_decoder_warmstart_packet_cli_and_timing(decoder_type: str, tmp_path):
    torch.manual_seed(21)
    # 1. Verify warm-start weight remapping from an explicit-duration checkpoint.
    explicit = NeuralAdaptiveCodec(
        dim=64,
        base_channels=8,
        quantizer_kind="continuous",
        decoder_type=decoder_type,
        code_dim=16,
        enc_n_fft=1024,
        window_radius=8,
        merge_tolerance=0.4,
        implicit_duration=False,
    )
    model = NeuralAdaptiveCodec(
        dim=64,
        base_channels=8,
        quantizer_kind="continuous",
        decoder_type=decoder_type,
        code_dim=16,
        enc_n_fft=1024,
        window_radius=8,
        merge_tolerance=0.4,
        implicit_duration=True,
    )
    assert not hasattr(model, "span_expanders")
    assert model.decoder.implicit_duration_module is not None
    missing, unexpected = load_warmstart_state(model, explicit.state_dict())
    assert not unexpected
    assert all(k.startswith("decoder.implicit_duration_module.") for k in missing)
    assert torch.equal(
        model.decoder.implicit_duration_module.frame_position.weight,
        explicit.frame_position.weight,
    )

    # 2. Forward + backward gradients into ImplicitDurationModule, encoder, bottleneck, router, decoder.
    samples = 5000
    x = 0.3 * torch.randn(2, samples)
    mask = torch.ones(2, samples, dtype=torch.bool)
    mask[1, 4100:] = False
    model.train()
    y, latent, stats = model(x, mask, return_stats=True, per_item_target_hz=[37.5, 25.0])
    assert y.shape == x.shape
    assert "dur_loss" in stats and "dur_acc" in stats
    ld = MultiScaleMelSTFTLoss()(y, x, mask)
    total = ld["mel_loss"] + ld["stft_mag_loss"] + stats["dur_loss"] + stats["probe_loss"] + stats["vq_loss"]
    total.backward()
    assert model.decoder.implicit_duration_module.dur_head[-1].weight.grad is not None
    assert model.decoder.implicit_duration_module.dur_head[-1].weight.grad.abs().sum() > 0
    assert model.span_score[-1].weight.grad is not None and model.span_score[-1].weight.grad.abs().sum() > 0

    # 3. Reload checkpoint & verify V4I packet carries ZERO duration bytes and decodes purely implicitly.
    model.eval()
    ckpt = tmp_path / f"implicit_{decoder_type}.pt"
    torch.save({"model": model.state_dict(), "model_config": model.model_config(), "step": 1}, ckpt)
    loaded, _ = load_v4_checkpoint(ckpt)
    assert loaded.implicit_duration is True

    mono = x[:1, :4513]
    for opts in ({}, {"target_hz": 12.5}, {"target_hz": 37.5}, {"max_hz": 37.5}):
        pkt = loaded.encode_packet(mono, **opts)
        assert isinstance(pkt, ImplicitContinuousPacket)
        wire = pkt.to_bytes()
        assert wire[:3] == b"V4I"
        parsed = ImplicitContinuousPacket.from_bytes(wire)
        assert parsed.durations is None  # zero duration bytes transmitted on wire
        k = parsed.latents.shape[0]
        assert len(wire) == 12 + k * 16 * 2
        decoded = loaded.decode_packet(wire)
        assert decoded.shape == mono.shape and torch.isfinite(decoded).all()

    # 4. Verify CLI encode/decode and timing.py uniform control compatibility.
    t = torch.linspace(0, 1.28, 20480)
    speech = 0.5 * torch.sin(2 * math.pi * 220 * t) + 0.2 * torch.randn_like(t)
    timing = compare_partition_order(loaded, speech[None], 0, 0, False, uniform=True, target_hz=37.5)
    assert "uniform" in timing and "snr_db" in timing["uniform"]
    wav_in = tmp_path / "in.wav"
    pkt_out = tmp_path / "out.v4i"
    wav_out = tmp_path / "out.wav"
    sf.write(wav_in, speech.numpy(), SAMPLE_RATE, subtype="FLOAT")
    cli_main(["encode", str(wav_in), str(pkt_out), "--checkpoint", str(ckpt)])
    cli_main(["decode", str(pkt_out), str(wav_out), "--checkpoint", str(ckpt)])
    decoded_cli, sr = sf.read(wav_out, dtype="float32")
    assert sr == SAMPLE_RATE and len(decoded_cli) == len(speech)
    assert pkt_out.read_bytes() == loaded.encode_packet(speech[None]).to_bytes()


def test_clean_complex_stft_latent_rd_router(tmp_path):
    torch.manual_seed(31)
    model = NeuralAdaptiveCodec(
        dim=64,
        base_channels=8,
        quantizer_kind="continuous",
        decoder_type="complex_dual_res",
        code_dim=16,
        window_radius=8,
        merge_tolerance=0.2,
        implicit_duration=True,
        enc_complex_stft=True,
        router_kind="latent_rd",
    )
    assert not hasattr(model, "mel_probe")
    x = 0.25 * torch.randn(2, 5120)
    sm = torch.ones_like(x, dtype=torch.bool)
    model.train()
    y, _, st = model(x, sm, return_stats=True, per_item_target_hz=[37.5, 25.0])
    assert y.shape == x.shape and float(st["probe_loss"]) == 0.0
    from .train_neural_adaptive import MRComplexSTFTLoss

    loss = MRComplexSTFTLoss()(y, x, sm)["total"] + st["dur_loss"]
    loss.backward()
    assert model.encoder.stem.weight.grad is not None
    assert model.decoder.istft_head.weight.grad is not None
    assert model.decoder.implicit_duration_module.dur_head[-1].weight.grad is not None

    model.eval()
    ckpt = tmp_path / "clean.pt"
    torch.save({"model": model.state_dict(), "model_config": model.model_config(), "step": 1}, ckpt)
    loaded, _ = load_v4_checkpoint(ckpt)
    assert loaded.enc_complex_stft is True and loaded.router_kind == "latent_rd"
    wire = loaded.encode_packet(x[:1]).to_bytes()
    assert wire[:3] == b"V4I"
    out = loaded.decode_packet(wire)
    assert out.shape == x[:1].shape and torch.isfinite(out).all()


def test_clean_dac_v4_training_and_evaluation(tmp_path):
    """Exercise the public recipe with the actual router and dual-resolution decoder."""
    import json

    from .evaluate import evaluate
    from .train_neural_adaptive import main as train

    pool = tmp_path / "pool"
    pool.mkdir()
    t = torch.arange(SAMPLE_RATE) / SAMPLE_RATE
    for i in range(6):
        samples = 0.3 * torch.sin(2 * math.pi * (180 + 20 * i) * t)
        sf.write(pool / f"{i}.wav", samples.numpy(), SAMPLE_RATE)
    (pool / "manifest.json").write_text(json.dumps({"rows": [{"wave": "0.wav"}]}))
    train(
        [
            "--wav-dir",
            str(pool),
            "--output-dir",
            str(tmp_path / "run"),
            "--device",
            "cpu",
            "--steps",
            "1",
            "--batch-size",
            "2",
            "--dim",
            "64",
            "--base-channels",
            "8",
            "--eval-every",
            "0",
            "--segment-sec",
            "0.32",
        ]
    )
    codec, state = load_v4_checkpoint(tmp_path / "run" / "deployment.pt")
    assert state["training_config"]["use_gan"]
    assert codec.implicit_duration and codec.enc_complex_stft and codec.router_kind == "latent_rd"
    assert codec.decoder_type == "dual_res_vocos"
    result = evaluate(codec, pool, uniform=True)
    assert result["count"] == 1
    report = result["summary"]
    assert 0 <= report["duration_accuracy"] <= 1
    assert report["wire_bps"] == 8 * (12 + 128 * report["token_hz"])
    assert "snr_db" in report["learned_minus_uniform"]
