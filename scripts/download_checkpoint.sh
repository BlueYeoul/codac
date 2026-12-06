#!/usr/bin/env bash
# Download into the path used by the project page, then verify before installation.
set -euo pipefail
cd "$(dirname "$0")/.."
dir=v4_codec/runs/neural_adaptive_clean_dac_v4/monitor/step34000
url=https://github.com/BlueYeoul/codac/releases/download/v4-step34000/deployment.pt
digest=e1fc4a173a95bbcbb1e2ca131d4b98fc221963b36b29e61eb804d41a747da381
mkdir -p "$dir"
verify() {
    if command -v sha256sum >/dev/null; then
        printf '%s  %s\n' "$digest" "$1" | sha256sum -c -
    else
        printf '%s  %s\n' "$digest" "$1" | shasum -a 256 -c -
    fi
}
if [[ -e "$dir/deployment.pt" ]]; then
    verify "$dir/deployment.pt"
    exit 0
fi
tmp="$(mktemp "$dir/.download.XXXXXX")"
trap 'rm -f "$tmp"' EXIT
curl --fail --location --retry 3 "$url" -o "$tmp"
verify "$tmp"
mv "$tmp" "$dir/deployment.pt"
echo "Installed $dir/deployment.pt"
