#!/bin/bash
# Compile the published library (version 5, lean/PR/*.lean) with the toolchain and packages named in paths.sh, and write env.sh
# for check_entry.sh.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/paths.sh"
L=$TOOLCHAIN/bin/lean
PKP=$(for p in mathlib batteries aesop Qq proofwidgets plausible LeanSearchClient importGraph Cli; do printf "%s:" "$PACKAGES/$p/.lake/build/lib/lean"; done)
LIB=$HERE/lib; mkdir -p "$LIB/PR"
cd "$HERE/lean"
for m in Engine Sem Val Layer NetSound Expr Claim Measure Strip Tree Prog Gen; do
  echo "== PR.$m"; LEAN_PATH="$LIB:$PKP" "$L" -o "$LIB/PR/$m.olean" "PR/$m.lean"
done
cat > "$HERE/env.sh" <<EOT
LEAN=$TOOLCHAIN/bin/lean
LEANCHECKER=$TOOLCHAIN/bin/leanchecker
LEAN_PATH_BASE=$LIB:$PKP
EOT
echo "library built in $LIB; env.sh written"
