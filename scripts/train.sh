#!/usr/bin/env bash
# Two-stage recipe using the final implementation in both stages.
set -euo pipefail
if [[ $# -ne 4 ]]; then
  echo "Usage: $0 KOREAN_POOL LIBRISPEECH_TRAIN FLEURS_VALIDATION NEW_OUTPUT_DIR" >&2
  exit 2
fi
pool=$1
libri=$2
validation=$3
out=$4
[[ -d "$pool" && -d "$libri" && -f "$validation/manifest.json" ]] || {
  echo "Check both corpus directories and the validation manifest." >&2
  exit 2
}
if [[ -e "$out" ]]; then
  echo "Choose a new output directory to keep previous runs intact." >&2
  exit 2
fi
mkdir -p "$out"
common=(
  --wav-dir "$pool" --extra-flac-dir "$libri" --extra-mix-ratio 0.75
  --val-panel "$validation" --num-workers 4 --batch-size 12 --segment-sec 1.28
  --device auto --amp --quantizer continuous --code-dim 64 --dim 320
  --base-channels 32 --enc-n-fft 1024 --enc-complex-stft --router-kind latent_rd
  --implicit-duration --decoder-type dual_res_vocos --merge-tolerance 1.70
  --objective clean_dac --use-gan --gan-weight 1 --fm-weight 2 --dur-weight 1
  --disc-lr 2e-4 --ema-decay 0.997 --eval-every 1000 --eval-count 24
)
uv run --locked python -m v4_codec.train_neural_adaptive "${common[@]}" \
  --steps 20000 --seed 49 --lr 4e-4 --mel-weight 75 --grad-clip 10 \
  --output-dir "$out/stage1" | tee "$out/stage1.log"
uv run --locked python -m v4_codec.train_neural_adaptive "${common[@]}" \
  --resume "$out/stage1/deployment.pt" --steps 14000 --seed 61 \
  --lr 2.5e-4 --mel-weight 45 --grad-clip 20 --output-dir "$out/stage2" | tee "$out/stage2.log"
