# Proven Networks

Code for Proven Networks, a collection of 12,854 small trained ReLU networks (two to four inputs), each with a short program in
plain Python and a Lean 4 proof, checked by the kernel, that bounds how much the network and the program differ. For the test
parts the programs and proofs are withheld.

- The collection (networks, programs, cards, proofs): doi:[10.5281/zenodo.25858387](https://doi.org/10.5281/zenodo.25858387)
- The paper: doi:[10.5281/zenodo.25858389](https://doi.org/10.5281/zenodo.25858389)

## Start here

Download starter.tar.gz (62 MB: 100 entries with their proofs, the proof checker and the scorer) from the collection's record,
unpack it, and run in its folder:

    python3 score/test_inputs.py                       # run first: it must end with ALL PASS
    python3 score/score.py entries --reference         # the sampled check of the entries' own programs: 100 of 100 pass
    bash check/check_entry.sh entries g2_7050018510    # checks one entry's proof: CHECK OK

The proof checker needs a one-time setup with network access, bash check/setup.sh (Lean v4.35.0, Mathlib, then the published
library). Requirements: Linux with systemd and sudo (for the program sandbox) and Python 3 with numpy; for proofs, Lean v4.35.0
and Mathlib (about 12 GB of disk), and PyTorch for the prover.

## What is here

- check/: the proof checker (check_entry.sh, bind.py, translate.py, setup scripts) and the published Lean library (check/lean).
- score/: the scorers (score.py, planted_score.py) and test_inputs.py.
- prover/: the prover that made the proofs (prove6.py and its modules, unchanged from the earlier release,
  doi:[10.5281/zenodo.25787977](https://doi.org/10.5281/zenodo.25787977); the driver prove_pilot.py as it ran) and two small
  scripts, net_json.py and entry_folder.py, for proving a program of your own.
- code/: the generators, the leak checks and the packaging tools that made the collection.

The README of the collection's record describes the files of a part, the test parts, scoring a reader, the recipe for proving a
program, and the proof checker without network access.

## Licences

The code is under Apache-2.0 (LICENSE). The data, on Zenodo, is under CC BY 4.0 (LICENSE-DATA).

## Citation

Please cite the paper (see CITATION.cff): Tejasvi Singh Tomar, Ten thousand trained neural networks, each with a short program and
a proof of how well it fits, 2027, doi:10.5281/zenodo.25858389.
