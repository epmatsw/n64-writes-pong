#!/usr/bin/env bash
# Build + install libdragon and its host tools into $N64_INST (default: toolchain/).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export N64_INST="${N64_INST:-$ROOT/toolchain}"
export PATH="$N64_INST/bin:$PATH"
make -C "$ROOT/sdk/libdragon" -j"$(getconf _NPROCESSORS_ONLN)" install tools-install
