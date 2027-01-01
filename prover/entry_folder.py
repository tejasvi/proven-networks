"""Complete an output folder of the set's prover driver (prove_pilot.py) for check/check_entry.sh ENTRY_DIR: it adds the network file,
the program as proven (record.json's program_proven: the program, or its loop form when the translator refused list.index) and a
card.json with the sha256 of network, program and proof, the kind, the clamp of a value network and the proven bound. The proof and
the record are only read.

    python3 entry_folder.py OUT_DIR NETWORK.safetensors
"""
import hashlib, json, os, shutil, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import net_json   # noqa: E402


def sha(path):
    with open(path, 'rb') as f: return hashlib.sha256(f.read()).hexdigest()


def main():
    if len(sys.argv) != 3: sys.exit(__doc__)
    out, net = sys.argv[1:3]
    r = json.load(open(os.path.join(out, 'record.json')))
    if not r.get('proof') or r.get('proven_bound') is None: sys.exit(f'{out}: the record holds no proof')
    assert sha(os.path.join(out, 'Proof.lean')) == r['proof']['sha256'], 'Proof.lean is not the proof the record names'
    shutil.copyfile(net, os.path.join(out, 'network.safetensors'))
    with open(os.path.join(out, 'program.py'), 'w') as f: f.write(r['program_proven'])
    assert sha(os.path.join(out, 'program.py')) == r['program_sha256'], 'the program written differs from the record'
    n = net_json.to_json(net, r.get('id', ''))
    card = dict(id=r.get('id'), kind=n['kind'], sha256=dict(network=sha(net), program=r['program_sha256']),
                proof=dict(sha256=r['proof']['sha256']), proven_bound=r['proven_bound'])
    if n['kind'] == 'value': card['clamp'] = n['clamp']
    with open(os.path.join(out, 'card.json'), 'w') as f: json.dump(card, f, indent=1)
    print(f"{out}: card.json, network.safetensors and program.py written (proven bound {r['proven_bound']}); next: bash check/check_entry.sh {out}")


if __name__ == '__main__':
    main()
