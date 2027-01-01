"""T3 chosen from the kept make_t3 networks by the rule of select_t1 (imported unchanged: per shape the first 45 argmax and 5 value
networks in seed order, value networks 3 + 2 (or 5) over input dimensions, argmax swaps so that no (shape, d, kind) cell holds one
network). Writes t3_001.json ... t3_200.json, a manifest, the reference programs apart, and a sha256 list.

    python3 select_t3.py RUN_DIR OUT_DIR
"""
import collections, glob, hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import make, select_t1, make_t3   # noqa: E402


def main(run, out):
    recs = [json.loads(l) for f in sorted(glob.glob(os.path.join(run, 'test3_*.jsonl'))) for l in open(f)]
    recs = sorted((r for r in recs if r['kept'] and r['split'] == 'test3' and select_t1.valid(r)), key=lambda r: r['seed'])
    assert all(r['seed'] in make_t3.T3_SEEDS for r in recs)
    chosen = []
    for shape in make.SHAPE_ORDER:
        chosen += select_t1.choose_argmax([r for r in recs if r['shape'] == shape and r['kind'] == 'argmax'])
        chosen += select_t1.choose_value([r for r in recs if r['shape'] == shape and r['kind'] == 'value'])
    cells = collections.Counter((r['shape'], r['d'], r['kind']) for r in chosen)
    assert len(chosen) == 50 * len(make.SHAPE_ORDER) and min(cells.values()) >= 2, cells
    chosen.sort(key=lambda r: (make.SHAPE_ORDER.index(r['shape']), r['seed']))
    os.makedirs(os.path.join(out, 'T3'), exist_ok=True); sums, man, tgt = [], [], []
    for i, r in enumerate(chosen, 1):
        name = f't3_{i:03d}'; n = dict(r['net']); n['name'] = name
        path = os.path.join(out, 'T3', name + '.json'); text = json.dumps(n)
        with open(path, 'w') as f: f.write(text)
        sums.append(f'{hashlib.sha256(text.encode()).hexdigest()}  T3/{name}.json')
        man.append('\t'.join(str(x) for x in (name, r['seed'], r['shape'], r['d'], r['kind'], r['k'], r['family'])))
        tgt.append(json.dumps(dict(name=name, seed=r['seed'], program=r['program'], check=r.get('check'))))
    open(os.path.join(out, 'T3.sha256'), 'w').write('\n'.join(sums) + '\n')
    open(os.path.join(out, 'T3_manifest.tsv'), 'w').write('name\tseed\tshape\td\tkind\tk\tfamily\n' + '\n'.join(man) + '\n')
    open(os.path.join(out, 'T3_targets.jsonl'), 'w').write('\n'.join(tgt) + '\n')
    print(len(chosen), 'networks; cells', len(cells), 'smallest', min(cells.values()), 'seeds', min(r['seed'] for r in chosen), 'to', max(r['seed'] for r in chosen))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
