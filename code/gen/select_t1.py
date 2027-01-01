"""The fresh test set T1, chosen from the generator's kept test networks in test-seed order.

Rule, per shape (50 networks: 45 argmax and 5 value):
- only networks whose target program passes the published stage-two program rules (check_rules2) are candidates;
- value: 3 networks of one input dimension and 2 of another (or 5 of one), the earliest of each; among these splits the one
  whose last network has the smallest seed (then 3 + 2 before 5, then the smaller dimensions);
- argmax: the first 45 in seed order; then, while a cell (input dimension) holds exactly one network, the next network of that
  dimension comes in and the latest network of the largest cell goes out; then, while a cell (input dimension, class count)
  holds exactly one network and the pool has another network of that cell, it comes in and the latest network of a cell with the
  same input dimension and at least three networks goes out (so the input-dimension cells keep their sizes).
So no (shape, input dimension, kind) cell holds exactly one network, and the swapped control can pair within every cell.

Writes benchmark-format files t001.json ... t200.json (shapes in the order of make.SHAPE_ORDER, then seed), a manifest without
programs, the reference programs apart, and a sha256 list.

    python3 select_t1.py RUN_DIR OUT_DIR
"""
import collections, glob, hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'judge'))
import make, reading2   # noqa: E402

N_ARGMAX, N_VALUE = 45, 5


def valid(r):
    try: reading2.check_rules2(None, r['program']); return True
    except Exception: return False


def choose_value(c):
    by = collections.defaultdict(list)
    for r in c: by[r['d']].append(r)
    opts = []
    for da in sorted(by):
        if len(by[da]) >= N_VALUE: p = by[da][:N_VALUE]; opts.append((max(r['seed'] for r in p), 1, da, 0, p))
        for db in sorted(by):
            if db != da and len(by[da]) >= 3 and len(by[db]) >= 2: p = by[da][:3] + by[db][:2]; opts.append((max(r['seed'] for r in p), 0, da, db, p))
    if not opts: raise SystemExit('no stratified choice of value networks')
    return min(opts, key=lambda o: o[:4])[4]


def choose_argmax(c):
    pick, rest = list(c[:N_ARGMAX]), list(c[N_ARGMAX:])
    while True:
        cnt = collections.Counter(r['d'] for r in pick); lone = [d for d in sorted(cnt) if cnt[d] == 1]
        new = [r for r in rest if lone and r['d'] == lone[0]]
        if not lone or not new: break
        big = max(cnt, key=lambda d: (cnt[d], d)); out = max((r for r in pick if r['d'] == big), key=lambda r: r['seed'])
        pick.remove(out); pick.append(new[0]); rest.remove(new[0])
    while True:
        cnt = collections.Counter((r['d'], r['k']) for r in pick); done = True
        for cell in sorted(x for x in cnt if cnt[x] == 1):
            new = [r for r in rest if (r['d'], r['k']) == cell]
            donors = [r for r in pick if r['d'] == cell[0] and cnt[(r['d'], r['k'])] >= 3]
            if new and donors:
                out = max(donors, key=lambda r: r['seed']); pick.remove(out); pick.append(new[0]); rest.remove(new[0]); done = False; break
        if done: break
    return pick


def main(run, out):
    recs = [json.loads(l) for f in sorted(glob.glob(os.path.join(run, 'test_*.jsonl'))) for l in open(f)]
    recs = sorted((r for r in recs if r['kept'] and r['split'] == 'test' and valid(r)), key=lambda r: r['seed'])
    assert all(r['seed'] in make.TEST_SEEDS for r in recs)
    chosen = []
    for shape in make.SHAPE_ORDER:
        chosen += choose_argmax([r for r in recs if r['shape'] == shape and r['kind'] == 'argmax'])
        chosen += choose_value([r for r in recs if r['shape'] == shape and r['kind'] == 'value'])
    cells = collections.Counter((r['shape'], r['d'], r['kind']) for r in chosen)
    assert len(chosen) == 50 * len(make.SHAPE_ORDER) and min(cells.values()) >= 2, cells
    chosen.sort(key=lambda r: (make.SHAPE_ORDER.index(r['shape']), r['seed']))
    os.makedirs(os.path.join(out, 'T1'), exist_ok=True); sums, man, tgt = [], [], []
    for i, r in enumerate(chosen, 1):
        name = f't{i:03d}'; n = dict(r['net']); n['name'] = name
        path = os.path.join(out, 'T1', name + '.json'); text = json.dumps(n)
        with open(path, 'w') as f: f.write(text)
        sums.append(f'{hashlib.sha256(text.encode()).hexdigest()}  T1/{name}.json')
        man.append('\t'.join(str(x) for x in (name, r['seed'], r['shape'], r['d'], r['kind'], r['k'], r['family'])))
        tgt.append(json.dumps(dict(name=name, seed=r['seed'], program=r['program'], check=r.get('check'))))
    open(os.path.join(out, 'T1.sha256'), 'w').write('\n'.join(sums) + '\n')
    open(os.path.join(out, 'T1_manifest.tsv'), 'w').write('name\tseed\tshape\td\tkind\tk\tfamily\n' + '\n'.join(man) + '\n')
    open(os.path.join(out, 'T1_targets.jsonl'), 'w').write('\n'.join(tgt) + '\n')
    k_cells = collections.Counter((r['shape'], r['d'], r['kind'], r['k']) for r in chosen)
    print(len(chosen), 'networks; seeds', min(r['seed'] for r in chosen), 'to', max(r['seed'] for r in chosen),
          '; cells (shape, d, kind):', len(cells), 'smallest', min(cells.values()), '; single (shape, d, kind, k) cells:', sum(1 for v in k_cells.values() if v == 1), 'of', len(k_cells))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
