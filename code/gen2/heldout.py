"""Held-out networks of the modality route, made by gen2 from HELDOUT2_SEEDS (never used for training):

- gonogo: 500 networks of two hidden layers of 32, argmax, input dimension 2, 3, 4 (167, 167, 166), class counts by the
  training distribution of that shape;
- one ladder set per training shape (R0 ... R6): 200 networks, 180 argmax (60 per input dimension) and 20 value (7, 7, 6);
- U48: 200 networks of two hidden layers of 48, a shape that training never sees, made like a ladder set.

Within a set, each cell (input dimension, kind, class count) has a quota; its networks are the first kept ones in seed order of
batches made for that cell (seeds HELDOUT2_SEEDS.start + 20,000 * cell number + ...). Every set gets one benchmark-format file per
network, a manifest, the reference programs, and the network's answers at 10,000 fixed uniform points per input dimension
(points_d2.npy, points_d3.npy, points_d4.npy, from seed POINT_SEED + d).

    python3 heldout.py --out DIR --gpu 0
"""
import argparse, collections, hashlib, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import gen2   # noqa: E402
import fmt    # noqa: E402

POINT_SEED, N_POINTS = 7_000_000, 10000
CELL_SEEDS = 20000


def quotas(n, p, keys):
    q = {k: int(n * w) for k, w in zip(keys, p)}
    for k in sorted(keys, key=lambda k: -(n * p[keys.index(k)] - q[k]))[:n - sum(q.values())]: q[k] += 1
    return q


def plan():
    """[(set, shape, d, kind, k, quota)] in a fixed order"""
    cells = []
    for d, n in zip((2, 3, 4), (167, 167, 166)):
        for k, q in quotas(n, gen2.CLASS_P, gen2.CLASS_K).items(): cells.append(('gonogo', 'R4', d, 'argmax', k, q))
    for shape in list(gen2.RUNGS) + list(gen2.HELDOUT_ONLY):
        for d, nv in zip((2, 3, 4), (7, 7, 6)):
            for k, q in quotas(60, gen2.class_p(shape), gen2.CLASS_K).items(): cells.append((shape, shape, d, 'argmax', k, q))
            cells.append((shape, shape, d, 'value', 1, nv))
    return [c for c in cells if c[5] > 0]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--gpu', type=int, default=0); ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--cells', default=None, help='only these cell numbers, e.g. 0-9 (for several GPUs); the writing step needs all')
    ap.add_argument('--write', action='store_true', help='write the sets from the finished cells')
    a = ap.parse_args(); cells = plan(); work = os.path.join(a.out, 'cells'); os.makedirs(work, exist_ok=True)
    if not a.write:
        import multiprocessing as mp
        pool = mp.get_context('spawn').Pool(a.workers)
        import torch
        dev = torch.device(f'cuda:{a.gpu}')
        lo, hi = (0, len(cells)) if a.cells is None else tuple(int(v) for v in a.cells.split('-'))
        for j in range(lo, min(hi + (0 if a.cells is None else 1), len(cells))):
            st, shape, d, kind, k, q = cells[j]; kept, offset, part = 0, 0, 0
            while kept < q:
                n = min(gen2.BLOCK, max(256, 6 * q)); first = gen2.HELDOUT2_SEEDS.start + CELL_SEEDS * j + offset
                if offset + n > CELL_SEEDS: raise SystemExit(f'cell {j} needs more than {CELL_SEEDS} seeds')
                key = f'heldout_{j:03d}_{part}'
                if not os.path.exists(os.path.join(work, key + '.json')):
                    spec = dict(key=key, shape=shape, d=d, kind=kind, k=k, seeds=list(range(first, first + n)))
                    arrays, facts, lines = gen2.run_batch(torch, pool, spec, dev)
                    gen2.write_shard(work, arrays, facts, lines)
                kept += json.load(open(os.path.join(work, key + '.json')))['kept']; offset += n; part += 1
            print(j, st, shape, d, kind, k, q, 'kept', kept, flush=True)
        return
    write_sets(a.out, cells, work)


def write_sets(out, cells, work):
    P = {d: np.random.default_rng(POINT_SEED + d).uniform(-1, 1, (N_POINTS, d)) for d in (2, 3, 4)}
    for d in P: np.save(os.path.join(out, f'points_d{d}.npy'), P[d])
    by_set = collections.defaultdict(list)
    for j, (st, shape, d, kind, k, q) in enumerate(cells):
        got = []; part = 0
        while os.path.exists(os.path.join(work, f'heldout_{j:03d}_{part}.json')):
            facts, arrays, lines = gen2.read_shard(os.path.join(work, f'heldout_{j:03d}_{part}'))
            got += [(lines[i]['seed'], facts, arrays, i, lines[i]) for i in range(facts['kept'])]; part += 1
        got.sort(key=lambda g: g[0])
        if len(got) < q: raise SystemExit(f'cell {j} has {len(got)} of {q}')
        by_set[st] += got[:q]
    sums = []
    for st, items in by_set.items():
        items.sort(key=lambda g: (g[1]['d'], g[1]['kind'] != 'argmax', g[1]['k'], g[0]))
        folder = os.path.join(out, st); os.makedirs(os.path.join(folder, 'nets'), exist_ok=True)
        man, tg, ans_a, ans_v = [], [], [], []
        for i, (seed, facts, arrays, j, line) in enumerate(items, 1):
            name = f'{st}_{i:03d}'; n = gen2.net_dict(facts, arrays, j, name); text = json.dumps(n)
            open(os.path.join(folder, 'nets', name + '.json'), 'w').write(text)
            man.append('\t'.join(str(x) for x in (name, st, facts['shape'], facts['d'], facts['kind'], facts['k'], seed, line['family'], f"{line['score']:.5f}")))
            tg.append(json.dumps(dict(name=name, seed=seed, family=line['family'], program=line['program'], score=line['score'])))
            y = fmt.answer(n, P[facts['d']])
            (ans_a if facts['kind'] == 'argmax' else ans_v).append((name, y))
        open(os.path.join(folder, 'manifest.tsv'), 'w').write('name\tset\tshape\td\tkind\tk\tseed\tfamily\tscore\n' + '\n'.join(man) + '\n')
        open(os.path.join(folder, 'targets.jsonl'), 'w').write('\n'.join(tg) + '\n')
        if ans_a:
            np.save(os.path.join(folder, 'classes.npy'), np.stack([y for _, y in ans_a]).astype(np.int8))
            open(os.path.join(folder, 'classes_names.txt'), 'w').write('\n'.join(nm for nm, _ in ans_a) + '\n')
        if ans_v:
            np.save(os.path.join(folder, 'values.npy'), np.stack([y for _, y in ans_v]).astype(np.float32))
            open(os.path.join(folder, 'values_names.txt'), 'w').write('\n'.join(nm for nm, _ in ans_v) + '\n')
        print(st, len(items), collections.Counter((it[1]['d'], it[1]['kind']) for it in items))
    for root, _, files in os.walk(out):
        if os.path.relpath(root, out).startswith('cells'): continue
        for f in sorted(files):
            p = os.path.join(root, f); sums.append(f'{hashlib.sha256(open(p, "rb").read()).hexdigest()}  {os.path.relpath(p, out)}')
    open(os.path.join(out, 'HELDOUT.sha256'), 'w').write('\n'.join(sorted(sums, key=lambda s: s.split('  ')[1])) + '\n')


if __name__ == '__main__':
    main()
