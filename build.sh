#!/usr/bin/env bash
# Build script for microgpt.zig.
#
# Why not `zig build` / build.zig? On macOS 26.x (Tahoe), Zig 0.15.2's
# host-target autodetection produces `aarch64-macos.26.4.1-none` and fails to
# link against its bundled darwin libSystem stubs while compiling the
# build.zig build_runner itself. Invoking `zig build-exe` directly with
# `-target aarch64-macos-none` (no OS version) sidesteps the issue.
#
# Usage:
#   ./build.sh           # builds ./microgpt with ReleaseFast
#   ./build.sh debug     # builds ./microgpt-debug with Debug
#   ZIG=/path/to/zig ./build.sh

set -euo pipefail
cd "$(dirname "$0")"

ZIG="${ZIG:-zig}"
if ! command -v "$ZIG" >/dev/null 2>&1; then
  if [ -x "$HOME/sdk/zig-aarch64-macos-0.15.2/zig" ]; then
    ZIG="$HOME/sdk/zig-aarch64-macos-0.15.2/zig"
  else
    echo "error: zig not found. set ZIG=/path/to/zig" >&2
    exit 1
  fi
fi

MODE="${1:-release}"
case "$MODE" in
  release) OPT="-O ReleaseFast"; OUT="microgpt" ;;
  debug)   OPT="";               OUT="microgpt-debug" ;;
  *) echo "usage: $0 [release|debug]" >&2; exit 1 ;;
esac

"$ZIG" build-exe src/microgpt.zig \
  -target aarch64-macos-none \
  $OPT \
  -femit-bin="./$OUT"

echo "built ./$OUT"
