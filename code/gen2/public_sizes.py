"""Give every public short card of the main test part program_constants: the number of numeric constants of the entry's withheld
program, counted by the published program rules (check_rules2 of the published judge, the count the score curve uses), so that the
column "within the reference size" of the length curve can be computed outside. The count is taken from the private program and must
equal the count in the private card (sampled_check.constants). The public MANIFEST.sha256 is written again; MANIFEST.json is left as
it is. Cards that already carry the same count are left as they are.

    python3 public_sizes.py --public DIR --private DIR [--aside DIR]      (--aside: a copy of the public cards and manifest first)
"""
import argparse, hashlib, json, os, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'set', 'judge'))
import reading2   # noqa: E402  (the published rules)


def sha(path):
    with open(path, 'rb') as f: return hashlib.sha256(f.read()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description='program_constants on the public short cards of the main test part')
    ap.add_argument('--public', required=True); ap.add_argument('--private', required=True); ap.add_argument('--aside'); a = ap.parse_args()
    C = os.path.join(a.public, 'cards'); ids = sorted(f[:-5] for f in os.listdir(C) if f.endswith('.json'))
    assert ids == sorted(f[:-5] for f in os.listdir(os.path.join(a.private, 'cards')) if f.endswith('.json')), 'the two copies differ'
    if a.aside:
        os.makedirs(a.aside, exist_ok=False); shutil.copytree(C, os.path.join(a.aside, 'cards')); shutil.copyfile(os.path.join(a.public, 'MANIFEST.sha256'), os.path.join(a.aside, 'MANIFEST.sha256'))
    new, changed, counts = {}, 0, []
    for i in ids:
        short = json.load(open(os.path.join(C, i + '.json'))); full = json.load(open(os.path.join(a.private, 'cards', i + '.json')))
        raw = open(os.path.join(a.private, 'programs', i + '.py'), 'rb').read(); src = raw.decode()
        assert hashlib.sha256(raw).hexdigest() == full['sha256']['program'] == short['sha256']['program'], f'{i}: program'
        k = reading2.check_rules2(None, src)['constants']
        assert k == full['sampled_check']['constants'], f"{i}: {k} constants by the published rules, {full['sampled_check']['constants']} in the private card"
        counts.append(k)
        if short.get('program_constants') == k: continue
        out = {}
        for key, v in short.items():
            if key == 'program_constants': continue
            out[key] = v
            if key == 'sha256': out['program_constants'] = k          # right after the digests, before the proven bound
        assert set(out) - {'program_constants'} == set(short) - {'program_constants'}
        new[i] = json.dumps(out, indent=1); changed += 1
    for i, text in new.items():
        with open(os.path.join(C, i + '.json'), 'w') as f: f.write(text)
    files = sorted(os.path.relpath(os.path.join(d, f), a.public) for d, _, fs in os.walk(a.public) for f in fs if f != 'MANIFEST.sha256')
    with open(os.path.join(a.public, 'MANIFEST.sha256'), 'w') as f: f.write(''.join(f'{sha(os.path.join(a.public, x))}  {x}\n' for x in files))
    print(json.dumps(dict(public=a.public, cards=len(ids), changed=changed, program_constants_min=min(counts), program_constants_max=max(counts),
                          program_constants_mean=round(sum(counts) / len(counts), 2), manifest_sha256=sha(os.path.join(a.public, 'MANIFEST.sha256')))))


if __name__ == '__main__':
    main()
