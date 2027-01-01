"""Coverage of the stage-2 pair sets: per set and shape, the number of networks for each (input dimension, kind, class count),
and the number of shards they come from.

    python3 coverage.py PAIRS_DIR      (writes COVERAGE.json and COVERAGE.md there; reads the program-only files, which carry the same networks)
"""
import collections, glob, json, os, re, sys


def main(folder):
    out = {}
    for path in sorted(glob.glob(os.path.join(folder, 'pairs_program_only_*.jsonl')), key=lambda p: int(re.findall(r'(\d+)\.jsonl$', p)[0])):
        size = int(re.findall(r'(\d+)\.jsonl$', path)[0]); cells = collections.defaultdict(collections.Counter); shards = collections.defaultdict(set)
        for line in open(path):
            e = json.loads(line); m = e['meta']; cells[m['shape']][f"d{m['d']} {m['kind']}" + (f" k{m['k']}" if m['kind'] == 'argmax' else '')] += 1; shards[m['shape']].add(e['shard'])
        out[size] = {s: dict(networks=sum(c.values()), shards=len(shards[s]), combinations=len(c), cells=dict(sorted(c.items()))) for s, c in sorted(cells.items())}
    json.dump(out, open(os.path.join(folder, 'COVERAGE.json'), 'w'), indent=1)
    cols = [f'd{d} argmax k{k}' for d in (2, 3, 4) for k in (2, 3, 4, 5, 6)] + [f'd{d} value' for d in (2, 3, 4)]
    L = ['# Coverage of the stage-2 pair sets (networks per shape and (input dimension, kind, class count))', '']
    for size, shapes in out.items():
        L += [f'## {size:,} pairs', '', '| shape | networks | shards | combinations | ' + ' | '.join(cols) + ' |', '|' + '---|' * (4 + len(cols))]
        for s, v in shapes.items(): L.append(f"| {s} | {v['networks']} | {v['shards']} | {v['combinations']} | " + ' | '.join(str(v['cells'].get(c, 0)) for c in cols) + ' |')
        L.append('')
    open(os.path.join(folder, 'COVERAGE.md'), 'w').write('\n'.join(L))
    print({size: {s: (v['shards'], v['combinations']) for s, v in shapes.items()} for size, shapes in out.items()})


if __name__ == '__main__':
    main(sys.argv[1])
