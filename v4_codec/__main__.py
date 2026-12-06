"""Encode an audio file to a codec packet or reconstruct a WAV from a packet."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import soundfile as sf
import torch

from .eval_sources import packet_rate_options
from .model import SAMPLE_RATE, load_v4_checkpoint


@torch.inference_mode()
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    encode = actions.add_parser(
        "encode", help="Encode one audio file, using the learned token rate by default."
    )
    decode = actions.add_parser("decode", help="Decode a packet with its matching codec checkpoint.")
    for action in (encode, decode):
        action.add_argument("input", type=Path)
        action.add_argument("output", type=Path)
        action.add_argument("--checkpoint", type=Path, required=True)
    rate = encode.add_mutually_exclusive_group()
    rate.add_argument(
        "--target-hz", type=float, help="Request a specific average token rate from 12.5 to 50 Hz."
    )
    rate.add_argument(
        "--max-hz", type=float, help="Let the receiver-scored sender use up to this token rate."
    )
    encode.add_argument(
        "--normalize-level",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Encode relative to the recording peak and transmit its power-of-two scale.",
    )
    args = parser.parse_args(argv)
    if args.output.resolve() in {args.input.resolve(), args.checkpoint.resolve()}:
        parser.error("choose a different output path from the input and checkpoint")
    if args.action == "encode" and args.target_hz is not None and not 12.5 <= args.target_hz <= 50:
        parser.error("--target-hz must be between 12.5 and 50")

    torch.set_num_threads(min(torch.get_num_threads(), 4))
    model, _ = load_v4_checkpoint(args.checkpoint)
    if not hasattr(model, "decode_packet"):
        parser.error("this command requires a neural codec checkpoint")
    if args.action == "encode":
        audio, rate = sf.read(args.input, dtype="float32", always_2d=True)
        if not len(audio):
            parser.error("the audio file is empty")
        wave = torch.from_numpy(audio).mean(dim=1)
        if rate != SAMPLE_RATE:
            from torchaudio.functional import resample

            wave = resample(wave, rate, SAMPLE_RATE)
        try:
            options = packet_rate_options(model, args.target_hz, max_hz=args.max_hz)
        except ValueError as error:
            parser.error(str(error))
        packet = model.encode_packet(wave[None], normalize_level=args.normalize_level, **options)
    else:
        wave = model.decode_packet(args.input.read_bytes())

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as staging:
        temporary = Path(staging) / "output"
        if args.action == "encode":
            temporary.write_bytes(packet.to_bytes())
        else:
            sf.write(temporary, wave[0].numpy(), SAMPLE_RATE, format="WAV", subtype="FLOAT")
        temporary.replace(args.output)
    if args.action == "encode":
        print(
            f"{len(packet.indices)} tokens, {packet.token_hz:.2f} Hz, {packet.wire_bps:.1f} bit/s including header"
        )


if __name__ == "__main__":
    main()
