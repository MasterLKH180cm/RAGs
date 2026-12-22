#!/usr/bin/env bash
# Used only on GitHub's Ubuntu runners while building the upstream Pillow fix.
set -euo pipefail
if [[ ! -f /usr/include/jpeglib.h || ! -f /usr/include/webp/decode.h || ! -f /usr/include/zlib.h ]]; then
  sudo apt-get update
  sudo apt-get install -y --no-install-recommends libjpeg-dev zlib1g-dev libwebp-dev
fi
