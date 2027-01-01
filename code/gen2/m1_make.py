"""The nested 1,000,000-pair set: the 300,000 v3 pairs plus 700,000 new ones made by gen2 (unchanged) from M1_SEEDS, with the v3 rule.

    make    gen2 batches: batch i draws shape (gen2.TRAIN_RUNG_P), d, kind and class count exactly like gen2.train_spec, from seeds
            M1_SEEDS.start + 2,048 i; written as gen2 shards m1_NNNNNNN
    fill    one batch for each (shape, d, kind, class count) that the extension's pool lacks, from M1_FILL_BASE + 2,048 * number
    build   the 700,000 new pairs: per shape the share of gen2.TRAIN_RUNG_P; in batch order each clean shard gives at most 512 networks
            (its first by seed), fill shards for missing combinations; within a shape ordered by rank in the shard, then batch number;
            lines in the v3 format (build_pairs.lines_of). The 1M files are the 300,000 v3 lines followed by the 700,000 new lines.

    python3 m1_make.py make --out RAW --count C [--every 4 --slot g] [--gpu 0]
    python3 m1_make.py fill --clean CLEAN --raw RAW [--gpu 0]
    python3 m1_make.py build --clean CLEAN --v3 V3_DIR --out DIR
"""
import argparse, collections, glob, hashlib, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import gen2          # noqa: E402
import build_pairs   # noqa: E402
import fmt           # noqa: E402

M1_SEEDS = range(6_100_000_000, 6_190_000_000)
M1_FILL_BASE = 6_190_000_000
TAKEN = gen2.EARLIER_SEEDS + [gen2.TRAIN2_SEEDS, gen2.HELDOUT2_SEEDS, range(5_100_000_000, 5_201_000_000), range(5_300_000_000, 5_310_000_000),
                              range(6_000_000_000, 6_001_000_000)]
assert all(max(r.start, M1_SEEDS.start) >= min(r.stop, M1_FILL_BASE + 10_000_000) for r in TAKEN)
N_NEW = 700_000
V3 = {'primary': ('pairs_primary_300000.jsonl', '3e70f669f25bb76d4bccec7e980703e5c39c0066f80c1a871449cf574ebe9a88'),
      'program_only': ('pairs_program_only_300000.jsonl', 'eb807613c222013327529fe2256670a3175a65cd6e454f93e8ba426159806bb9')}
ALL = [(shape, d, kind, k) for shape in gen2.RUNGS for d, kind, k in build_pairs.combos(shape)]


def spec_m1(i):
    """gen2.train_spec's draws with this set's own seeds and key"""
    s = gen2.train_spec(i); first = M1_SEEDS.start + i * gen2.BLOCK; assert first + gen2.BLOCK <= M1_SEEDS.stop
    return dict(s, key=f'm1_{i:07d}', seeds=list(range(first, first + gen2.BLOCK)))


def fill_key(shape, d, kind, k): return f'm1fill_{shape}_d{d}_{kind}_k{k}'


def devices(a):
    import multiprocessing as mp
    pool = mp.get_context('spawn').Pool(a.workers)
    import torch
    return pool, torch, torch.device(f'cuda:{a.gpu}')


def make(a):
    pool, torch, dev = devices(a)
    for i in range(a.first + a.slot, a.first + a.count, a.every):
        spec = spec_m1(i)
        if os.path.exists(os.path.join(a.out, spec['key'] + '.json')): continue
        arrays, facts, lines = gen2.run_batch(torch, pool, spec, dev); gen2.write_shard(a.out, arrays, facts, lines)
        print(json.dumps({x: facts.get(x) for x in ('key', 'shape', 'd', 'kind', 'k', 'planted', 'kept', 'seconds_cpu', 'seconds_gpu')}), flush=True)


def pool_of(clean, per_shard):
    """the extension's pool from m1_ shards in batch order, as build_pairs.stream_pool does for the v3 stream"""
    keys = sorted(os.path.basename(f)[:-5] for f in glob.glob(os.path.join(clean, 'm1_*.json')))
    nums = [int(k.split('_')[1]) for k in keys]; qt = build_pairs.quotas(N_NEW); pool = collections.defaultdict(list); have = collections.defaultdict(set); last = -1
    for key, num in zip(keys, nums):
        if all(len(pool[s]) >= qt[s] for s in qt): break
        facts = json.load(open(os.path.join(clean, key + '.json')))
        if len(pool[facts['shape']]) >= qt[facts['shape']] or not facts['kept']: continue
        lines = [json.loads(l) for l in open(os.path.join(clean, key + '.jsonl'))]
        order = sorted(range(len(lines)), key=lambda j: lines[j]['seed'])[:per_shard]
        pool[facts['shape']] += [(r, num, lines[j]['seed'], key, j) for r, j in enumerate(order)]; last = num
        have[facts['shape']].add((facts['d'], facts['kind'], facts['k']))
    return qt, pool, have, last, nums


def fill(a):
    qt, pool, have, last, nums = pool_of(a.clean, a.per_shard)
    short = {s: (len(pool[s]), qt[s]) for s in qt if len(pool[s]) < qt[s]}
    if short: raise SystemExit(f'not enough networks yet (have, need): {short}')
    todo = [(s, *c) for s in qt for c in build_pairs.combos(s) if c not in have[s]]; print('missing combinations:', todo, flush=True)
    pl, torch, dev = devices(a)
    for shape, d, kind, k in todo:
        key = fill_key(shape, d, kind, k); first = M1_FILL_BASE + gen2.BLOCK * ALL.index((shape, d, kind, k))
        if os.path.exists(os.path.join(a.raw, key + '.json')): continue
        spec = dict(key=key, shape=shape, d=d, kind=kind, k=k, seeds=list(range(first, first + gen2.BLOCK)))
        arrays, facts, lines = gen2.run_batch(torch, pl, spec, dev); gen2.write_shard(a.raw, arrays, facts, lines); print(key, facts['kept'], flush=True)


def build(a):
    qt, pool, have, last, nums = pool_of(a.clean, a.per_shard)
    short = {s: (len(pool[s]), qt[s]) for s in qt if len(pool[s]) < qt[s]}
    if short: raise SystemExit(f'not enough networks yet (have, need): {short}')
    missing = sorted(set(range(last + 1)) - set(nums))
    if missing: raise SystemExit(f'{len(missing)} batches up to {last} are not in the clean folder yet, e.g. {missing[:5]}')
    for s in qt:
        for c in build_pairs.combos(s):
            if c in have[s]: continue
            key = fill_key(s, *c); base = os.path.join(a.clean, key)
            if not os.path.exists(base + '.json'): raise SystemExit(f'fill batch {key} is not in the clean folder yet')
            lines = [json.loads(l) for l in open(base + '.jsonl')]; order = sorted(range(len(lines)), key=lambda j: lines[j]['seed'])[:a.per_shard]
            pool[s] += [(r, build_pairs.FILL_NUM + ALL.index((s, *c)), lines[j]['seed'], key, j) for r, j in enumerate(order)]
            if order: have[s].add(c)
    lack = {s: [c for c in build_pairs.combos(s) if c not in have[s]] for s in qt}; lack = {s: v for s, v in lack.items() if v}
    if lack: raise SystemExit(f'combinations without networks: {lack}')
    chosen = sorted(x for s in qt for x in [(num, seed, key, j) for r, num, seed, key, j in sorted(pool[s])][:qt[s]])
    jobs = collections.defaultdict(list)
    for num, seed, key, j in chosen: jobs[key].append(j)
    import multiprocessing as mp
    with mp.get_context('spawn').Pool(a.workers) as p: done = dict(p.imap_unordered(build_pairs.lines_of, [(a.clean, k, v) for k, v in jobs.items()], chunksize=2))
    os.makedirs(a.out, exist_ok=True); man = dict(files=[], new=len(chosen), last_batch=last, per_shard=a.per_shard, shares=gen2.TRAIN_RUNG_P, v3=V3)
    for arm in fmt.ARMS:
        src, want = V3[arm]; h = hashlib.sha256()
        with open(os.path.join(a.v3, src), 'rb') as f:
            for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
        if h.hexdigest() != want: raise SystemExit(f'{src} does not have the v3 sha256')
        path = os.path.join(a.out, f'pairs_{arm}_1000000.jsonl')
        with open(path, 'wb') as out:
            with open(os.path.join(a.v3, src), 'rb') as f:
                for b in iter(lambda: f.read(1 << 24), b''): out.write(b)
            for num, seed, key, j in chosen: out.write((done[key][j][arm] + '\n').encode())
        g = hashlib.sha256()
        with open(path, 'rb') as f:
            for b in iter(lambda: f.read(1 << 24), b''): g.update(b)
        metas = [json.loads(done[key][j][arm])['meta'] for num, seed, key, j in chosen]
        man['files'].append(dict(file=os.path.basename(path), sha256=g.hexdigest(), examples=300000 + len(chosen), bytes=os.path.getsize(path),
                                 new_shards=sorted({key for _, _, key, _ in chosen}),
                                 new_shape=dict(collections.Counter(m['shape'] for m in metas)), new_kind=dict(collections.Counter(m['kind'] for m in metas)),
                                 new_d=dict(collections.Counter(str(m['d']) for m in metas)), new_k=dict(collections.Counter(str(m['k']) for m in metas))))
    json.dump(man, open(os.path.join(a.out, 'PAIRS_1M_MANIFEST.json'), 'w'), indent=1)
    open(os.path.join(a.out, 'PAIRS_1M.sha256'), 'w').write(''.join(f"{f['sha256']}  {f['file']}\n" for f in man['files']))
    print(json.dumps({f['file']: (f['examples'], f['sha256'][:16]) for f in man['files']}))


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='mode', required=True)
    m = sp.add_parser('make'); m.add_argument('--out', required=True); m.add_argument('--first', type=int, default=0); m.add_argument('--count', type=int, required=True)
    m.add_argument('--every', type=int, default=1); m.add_argument('--slot', type=int, default=0); m.add_argument('--gpu', type=int, default=0); m.add_argument('--workers', type=int, default=10)
    f = sp.add_parser('fill'); f.add_argument('--clean', required=True); f.add_argument('--raw', required=True); f.add_argument('--gpu', type=int, default=0)
    f.add_argument('--workers', type=int, default=10); f.add_argument('--per-shard', type=int, default=build_pairs.PER_SHARD)
    b = sp.add_parser('build'); b.add_argument('--clean', required=True); b.add_argument('--v3', required=True); b.add_argument('--out', required=True)
    b.add_argument('--workers', type=int, default=40); b.add_argument('--per-shard', type=int, default=build_pairs.PER_SHARD)
    a = ap.parse_args()
    {'make': make, 'fill': fill, 'build': build}[a.mode](a)


if __name__ == '__main__':
    main()
