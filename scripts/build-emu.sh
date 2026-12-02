#!/usr/bin/env bash
# Build bin/gopher64-llm: gopher64 v1.2.1 with emu/gopher64-n64-llm.patch (SD card images, a timing
# model calibrated on a real console and SummerCart64, headless and unthrottled runs; README.md
# "The emulator"). Needs git and a Rust toolchain; the clone goes to build/gopher64.
# macOS: the binary looks for libMoltenVK.dylib beside itself (copy it from a gopher64 release).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$ROOT/build/gopher64"
if [[ ! -d "$SRC" ]]; then
  git clone --recursive --branch v1.2.1 https://github.com/gopher64/gopher64.git "$SRC"
  git -C "$SRC" apply "$ROOT/emu/gopher64-n64-llm.patch"
fi
(cd "$SRC" && cargo build --release)
mkdir -p "$ROOT/bin"
cp "$SRC/target/release/gopher64" "$ROOT/bin/gopher64-llm"
if [[ "$(uname)" == Darwin ]]; then
  install_name_tool -add_rpath @executable_path "$ROOT/bin/gopher64-llm" 2>/dev/null || true
  codesign -f -s - "$ROOT/bin/gopher64-llm"
fi
echo "built $ROOT/bin/gopher64-llm"
