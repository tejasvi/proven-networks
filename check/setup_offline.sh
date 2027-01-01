#!/bin/bash
# One-time setup without network access, from a bundle that holds the Lean v4.35.0 toolchain and the compiled Mathlib packages
# (made from the same versions as setup.sh fetches); the published library (lean/PR) is then compiled here from its source.
# usage: setup_offline.sh BUNDLE.tar.zst
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
B=$1
mkdir -p "$HERE/offline"
tar -I zstd -xf "$B" -C "$HERE/offline"
echo "TOOLCHAIN=$HERE/offline/leanprover--lean4---v4.35.0" > "$HERE/paths.sh"; echo "PACKAGES=$HERE/offline/packages" >> "$HERE/paths.sh"
bash "$HERE/build_library.sh"
