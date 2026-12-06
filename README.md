# Variable-Rate Continuous Speech Compression via Semi-Markov Merging and Implicit Duration

[Project page and audio demos](https://blueyeoul.github.io/codac/) · [Pretrained model](https://github.com/BlueYeoul/codac/releases/tag/v4-step34000) · [Results](results/step34000.json)

This repository contains the 21.97M-parameter speech codec used on the project page. It converts 16 kHz mono speech into a sequence of 64-dimensional continuous tokens. Each token covers 20, 40, 60 or 80 ms. The decoder predicts those durations from the tokens, so the packet carries no per-token timing fields.

## Try the released model

Use [uv](https://docs.astral.sh/uv/) with Python 3.13 or 3.14. The CLI runs on CPU. The commands below use the Korean audio already in this repository.

```bash
git clone https://github.com/BlueYeoul/codac.git
cd codac
uv sync --locked
bash scripts/download_checkpoint.sh
ckpt=v4_codec/runs/neural_adaptive_clean_dac_v4/monitor/step34000/deployment.pt

uv run python -m v4_codec encode docs/audio/ko_test_source.mp3 demo.v4i --checkpoint "$ckpt"
uv run python -m v4_codec decode demo.v4i reconstructed.wav --checkpoint "$ckpt"
```

Listen to `reconstructed.wav` or replace the MP3 with a speech WAV of your own. The encoder averages channels and resamples to 16 kHz. For benchmark comparisons use the original uncompressed recordings. The web demos have already been encoded as MP3.

The [download script](scripts/download_checkpoint.sh) verifies the SHA-256 digest of [deployment.pt](https://github.com/BlueYeoul/codac/releases/download/v4-step34000/deployment.pt) before installing it. The 84 MiB file contains the EMA weights, model settings and training metadata at update 34,000.

### Control the rate

Automatic mode adapts to the utterance, with a ceiling of 37.5 tokens/s. Request a fixed average with `--target-hz` between 12.5 and 50, or lower the ceiling with `--max-hz`. The exact rate depends on the integer number of tokens and final partial frame.

```bash
uv run python -m v4_codec encode docs/audio/ko_test_source.mp3 low.v4i \
  --target-hz 12.5 --checkpoint "$ckpt"
uv run python -m v4_codec decode low.v4i low.wav --checkpoint "$ckpt"
```

Each **V4I** packet contains a 12-byte header followed by 128 bytes per token (64 little-endian float16 values). The header stores the magic bytes, level exponent, original sample count, token count and latent dimension. At 12.5 tokens/s, the payload costs 12.8 kbit/s before the header. Use the same checkpoint for encoding and decoding.

## How it works

1. A waveform encoder and a complex STFT front end produce a 50 Hz feature sequence.
2. The encoder scores spans of one to four frames by measuring the latent reconstruction error weighted by learned frame importance. Semi-Markov dynamic programming selects a complete partition of the utterance.
3. The decoder infers a width for every token, expands the sequence onto the frame grid and synthesizes speech with a dual-resolution Vocos decoder. The original sample count determines output length.

See the [codec](v4_codec/neural_adaptive.py), [partition search](v4_codec/active_boundary.py), [packet formats](v4_codec/adaptive.py) and [interactive segmentation demo](https://blueyeoul.github.io/codac/#method). The released checkpoint uses the continuous bottleneck, `latent_rd` routing and implicit duration. The model file also includes alternative decoders and quantizers used in ablations.

## Reported results

The table uses decoded packets and includes header bytes in the wire rate. CER is the character error rate from Whisper-small. On the uncompressed sources it was 5.14% for Korean and 1.58% for English.

| Evaluation panel | Mode | Tokens/s | kbit/s | eSTOI ↑ | PESQ-WB ↑ | SNR (dB) ↑ | CER ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Korean FLEURS test (24) | Auto | 31.67 | 32.44 | 0.8518 | 2.952 | 5.91 | 6.88% |
| Korean FLEURS test (24) | 12.5 Hz | 12.53 | 12.84 | 0.7832 | 2.472 | 4.24 | 9.36% |
| LibriSpeech test-clean (64) | Auto | 34.03 | 34.86 | 0.8751 | 2.688 | 3.72 | 2.12% |
| LibriSpeech test-clean (64) | 12.5 Hz | 12.56 | 12.88 | 0.8219 | 2.178 | 2.12 | 2.33% |

On a [separate 24-clip Korean panel](results/boundary_control.json), learned boundaries improved mean eSTOI by 0.0630 and PESQ-WB by 0.545 over uniformly spaced boundaries at the same token count. These are small evaluation panels. [Full aggregate measurements](results/step34000.json) include duration accuracy, pitch recovery and other rates.

## Evaluate a checkpoint

Put 16 kHz mono speech files and a `manifest.json` in a directory such as `data/test/`. Each row names a file relative to that directory. Only Whisper evaluation requires the reference `text`. Use clips of up to 30 seconds for Whisper.

```json
{
  "rows": [
    {"id": "example", "wave": "example.wav", "text": "안녕하세요."}
  ]
}
```

```bash
uv run python -m v4_codec.evaluate --checkpoint "$ckpt" --panel data/test \
  --uniform --output artifacts/quality.json

uv run --extra asr python -m v4_codec.evaluate --checkpoint "$ckpt" --panel data/test \
  --whisper ko --output artifacts/recognition.json
```

The first command also re-encodes each clip with uniform boundaries. The second downloads Whisper-small on first use. Use `--whisper en` for English. Add `--target-hz 12.5` for the minimum rate. The JSON reports CER and duration accuracy as fractions, and wire rate in bits/s.

The [Korean panel selections](results/fleurs_panels.json) record the FLEURS revision, Parquet rows, source hashes and expected WAV names. To reconstruct a panel, decode the selected audio to mono float WAV without changing its level, copy the corresponding panel object to `manifest.json` and add the source transcriptions for ASR. The audio corpora are separate from this release.

## Train

The [training script](v4_codec/train_neural_adaptive.py) combines a six-scale log-mel loss, multi-period and multi-resolution adversarial losses, feature matching and duration supervision. Whisper is only needed for the optional recognition evaluation.

For a short CPU check, point `--wav-dir` to a small folder with at least six WAV, FLAC or OGG files. The loader takes the first 2,000 files in sorted path order, assigns held-out splits by filename hash and uses parent directory names as speaker groups.

```bash
uv run python -m v4_codec.train_neural_adaptive --wav-dir data/pool \
  --output-dir runs/smoke --device cpu --steps 1 --batch-size 2 --eval-every 0
```

The [two-stage recipe](scripts/train.sh) expects a small Korean pool, a streaming LibriSpeech training directory, a validation panel in the format above and a new output directory.

```bash
bash scripts/train.sh data/pool data/LibriSpeech/train-clean-360 data/validation runs/v4
```

| Stage | Updates | Seed | Generator learning rate | Mel weight | Gradient clip |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial training | 20,000 | 49 | 0.0004 | 75 | 10 |
| Warm start | 14,000 | 61 | 0.00025 | 45 | 20 |

The original run sampled 75% of crops from LibriSpeech train-clean-360 (363.61 hours) and 25% from a Korean pool (314 training clips, 44.25 minutes) drawn from FLEURS and Korean Genshin dialogue. It used 12 crops of 1.28 seconds per batch, bfloat16 on Apple MPS and EMA decay 0.997.

The script uses the final implementation for both stages, including the stabilized mel loss and frozen 128-point head bias introduced during development. It uses the published merge tolerance of 1.70, calibrated on the Korean validation panel. Stage two loads the stage-one EMA weights with fresh optimizers and a new step counter. Its output is `runs/v4/stage2/deployment.pt`. This recipe documents the training setup. The original training pool and intermediate checkpoints are unavailable here, so retraining will yield different weights.

## Tests

```bash
uv run --locked python -m pytest -q
```

The tests use synthetic inputs and temporary checkpoints. They cover gradient flow, packet round trips, implicit duration prediction, mixed-corpus sampling, the CLI and a small training and evaluation run.

## Data and citation

The evaluation panel metadata is derived from [FLEURS](https://huggingface.co/datasets/google/fleurs) by Conneau et al. ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The selections omit audio and transcripts. Other source corpora include [LibriSpeech](https://www.openslr.org/12/) and [Genshin Voice](https://huggingface.co/datasets/simon3000/genshin-voice).

```bibtex
@misc{jangsan2026varrate,
  title  = {Variable-Rate Continuous Speech Compression via Semi-Markov Merging and Implicit Duration},
  author = {JangSan Research},
  year   = {2026},
  url    = {https://blueyeoul.github.io/codac/}
}
```
