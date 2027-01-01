#!/bin/bash
# One-time setup with network access: Lean v4.35.0 (through elan), Mathlib at the version the published library was built against,
# with its compiled files (lake exe cache get), and the published library (version 5, lean/PR) compiled here from its source.
# Needs: bash, curl, git, python3 (standard library only), about 12 GB of disk.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
command -v elan > /dev/null 2>&1 || curl -sSf https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh | sh -s -- -y --default-toolchain none
export PATH="$HOME/.elan/bin:$PATH"
cd "$HERE/lean"
lake update
lake exe cache get
TC=$(dirname "$(dirname "$(elan which lean)")")
PK=$HERE/lean/.lake/packages
echo "TOOLCHAIN=$TC" > "$HERE/paths.sh"; echo "PACKAGES=$PK" >> "$HERE/paths.sh"
bash "$HERE/build_library.sh"
