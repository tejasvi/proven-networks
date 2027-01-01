#!/bin/bash
# Check one entry of the set: its proof file is tied to its network and program (bind.py), Lean v4.35.0 with the published library
# accepts it, its two theorems use only the standard axioms, and leanchecker replays the compiled module by name.
# usage: check_entry.sh ENTRY_DIR     (ENTRY_DIR holds card.json, network.safetensors, program.py, Proof.lean)
#    or: check_entry.sh SET_DIR ID    (SET_DIR holds cards_proven/ID.json or cards/ID.json, networks/ID.safetensors, programs/ID.py,
#                                      proofs/ID/Proof.lean)
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
[ -f "$HERE/env.sh" ] || { echo "run setup.sh (or setup_offline.sh) first"; exit 2; }
. "$HERE/env.sh"
if [ $# -eq 1 ]; then E=$1; CARD=$E/card.json; NET=$E/network.safetensors; PROG=$E/program.py; PROOF=$E/Proof.lean
else S=$1; I=$2; CARD=$S/cards/$I.json; [ -f "$S/cards_proven/$I.json" ] && CARD=$S/cards_proven/$I.json
  NET=$S/networks/$I.safetensors; PROG=$S/programs/$I.py; PROOF=$S/proofs/$I/Proof.lean; fi
for f in "$CARD" "$NET" "$PROG" "$PROOF"; do [ -f "$f" ] || { echo "missing: $f"; exit 2; }; done
t0=$(date +%s)
echo "== 1. the proof is about this network and this program"
python3 "$HERE/bind.py" "$CARD" "$NET" "$PROG" "$PROOF" || { echo "CHECK FAILED (binding)"; exit 1; }
W=$(mktemp -d); cp "$PROOF" "$W/Entry.lean"
echo "== 2. Lean v4.35.0 with the published library compiles the proof"
( cd "$W" && LEAN_PATH="$W:$LEAN_PATH_BASE" "$LEAN" -o Entry.olean Entry.lean > lean.out 2>&1 ); rc=$?
grep -v '^$' "$W/lean.out" | tail -4
[ $rc -eq 0 ] || { echo "CHECK FAILED (Lean rejected the proof)"; exit 1; }
echo "== 3. axioms of the two theorems"
python3 - "$W/lean.out" <<'PY' || { echo "CHECK FAILED (axioms)"; exit 1; }
import re, sys
found = re.findall(r"'([^']+)' depends on axioms: \[([^\]]*)\]", open(sys.argv[1]).read().replace('\n', ' '))
ok = len(found) == 2 and all({a.strip() for a in v.split(',')} <= {'propext', 'Classical.choice', 'Quot.sound'} for _, v in found)
for n, v in found: print(f'{n}: {v}')
sys.exit(0 if ok else 1)
PY
echo "== 4. leanchecker replays the compiled module (by name)"
( cd "$W" && PATH="$(dirname "$LEAN"):$PATH" LEAN_PATH="$W:$LEAN_PATH_BASE" "$LEANCHECKER" Entry > checker.out 2>&1 ); rc=$?
[ $rc -eq 0 ] || { tail -4 "$W/checker.out"; echo "CHECK FAILED (leanchecker replay)"; exit 1; }
echo "CHECK OK in $(( $(date +%s) - t0 )) s"
