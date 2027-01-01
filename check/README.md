# Checking one entry

Each entry has a network (`network.safetensors`), a program (`program.py`), a card (`card.json`) and a proof (`Proof.lean`, one
Lean file). `check_entry.sh` checks one entry in four steps:

1. the proof is about this network and this program: `bind.py` (Python standard library only) compares the sha256 of the three files
   with the card, recomputes the network's exact float32 weights as integers and the program's translation (the published
   translator, `translate.py`), and compares them character by character with the definitions `net`, `prog` and `program` inside
   the proof; it prints the bound the theorem states;
2. Lean v4.35.0 with the published library (version 5, `lean/PR`) and Mathlib compiles the proof;
3. the two theorems (`main`, every float32 evaluation of the network; `main_exact`, the network over the reals) use only the axioms
   propext, Classical.choice and Quot.sound;
4. leanchecker replays the compiled module by name.

## Setup (once)

With network access (Linux or macOS; bash, curl, git, python3; about 12 GB of disk):

    bash setup.sh

It installs Lean v4.35.0 through elan, fetches Mathlib at the pinned version with its compiled files (`lake exe cache get`), and
compiles the published library from its source (a few minutes).

Without network access, from the bundle of the Lean toolchain and the compiled Mathlib packages:

    bash setup_offline.sh bundle.tar.zst

## Check

    bash check_entry.sh path/to/entry            # a folder with card.json, network.safetensors, program.py, Proof.lean
    bash check_entry.sh path/to/set ENTRY_ID     # cards/, networks/, programs/, proofs/ENTRY_ID/Proof.lean

The last line is `CHECK OK in N s` or `CHECK FAILED (...)` with the reason.

## Files

`check_entry.sh`, `bind.py`, `translate.py` (the published translator, unchanged), `setup.sh`, `setup_offline.sh`,
`build_library.sh`, `lean/` (`lean-toolchain`, `lakefile.toml`, `PR/*.lean`: the published library, unchanged).
