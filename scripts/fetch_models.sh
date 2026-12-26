#!/usr/bin/env bash
# Download upscaling weights into ./models (ignored by git), checked against known SHA-256s.
# Licences: 4x-UltraSharp is CC BY-NC-SA 4.0, NON-COMMERCIAL use only. RealESRGAN_x4plus is BSD-3-Clause.
set -euo pipefail
mkdir -p models

check() {  # file, sha256
  [ "$( (sha256sum "$1" 2>/dev/null || shasum -a 256 "$1") | cut -d' ' -f1)" = "$2" ]
}

get() {  # name, sha256, url
  if [ ! -e "models/$1" ]; then
    # a .part name until it is complete and correct, so a broken download is never mistaken for a model
    curl -fL -o "models/$1.part" "$3"
    if ! check "models/$1.part" "$2"; then
      echo "models/$1.part has the wrong SHA-256, so it was not installed" >&2; exit 1
    fi
    mv "models/$1.part" "models/$1"
  elif ! check "models/$1" "$2"; then
    echo "models/$1 has the wrong SHA-256 (an interrupted download?): delete it and run this again" >&2; exit 1
  fi
  echo "models/$1"
}

get 4x-UltraSharp.safetensors 36a340b5509b699d2c06cb445ddc1d3d39199ac734d889ed6d7915f60e05bcbc \
  https://huggingface.co/Kim2091/UltraSharp/resolve/920fe218c211f831b43cb30327f203e2b59f5dab/4x-UltraSharp.safetensors
get RealESRGAN_x4plus.pth 4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1 \
  https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth
