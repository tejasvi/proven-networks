"""Fill batches: one batch for each (shape, input dimension, kind, class count) that the stream pool of the pair sets lacks, made by
the generator from training seeds that the stream never uses (FILL_BASE + 2,048 * number of the combination).

    python3 fill.py --clean CLEAN_DIR --raw RAW_DIR --gpu 0      (the leak screen then copies the fill shards to the clean folder)
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import gen2          # noqa: E402
import build_pairs   # noqa: E402

FILL_BASE = 4_990_000_000
ALL = [(shape, d, kind, k) for shape in gen2.RUNGS for d, kind, k in build_pairs.combos(shape)]
assert gen2.TRAIN2_SEEDS.start + 400_000 * gen2.BLOCK <= FILL_BASE and FILL_BASE + len(ALL) * gen2.BLOCK <= gen2.TRAIN2_SEEDS.stop


def number(shape, d, kind, k): return ALL.index((shape, d, kind, k))


def key_of(shape, d, kind, k): return f'fill_{shape}_d{d}_{kind}_k{k}'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--clean', required=True); ap.add_argument('--raw', required=True)
    ap.add_argument('--gpu', type=int, default=0); ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--sizes', nargs='+', type=int, default=[30000, 100000, 300000]); ap.add_argument('--per-shard', type=int, default=build_pairs.PER_SHARD)
    a = ap.parse_args()
    pool, last, have, nums = build_pairs.stream_pool(a.clean, max(a.sizes), a.per_shard)
    todo = [(s, *c) for s in build_pairs.quotas(max(a.sizes)) for c in build_pairs.combos(s) if c not in have[s]]
    print('missing combinations:', todo, flush=True)
    import multiprocessing as mp
    pool_cpu = mp.get_context('spawn').Pool(a.workers)
    import torch
    dev = torch.device(f'cuda:{a.gpu}')
    for shape, d, kind, k in todo:
        key = key_of(shape, d, kind, k); first = FILL_BASE + gen2.BLOCK * number(shape, d, kind, k)
        if os.path.exists(os.path.join(a.raw, key + '.json')): continue
        spec = dict(key=key, shape=shape, d=d, kind=kind, k=k, seeds=list(range(first, first + gen2.BLOCK)))
        arrays, facts, lines = gen2.run_batch(torch, pool_cpu, spec, dev)
        gen2.write_shard(a.raw, arrays, facts, lines); print(key, facts['kept'], flush=True)


if __name__ == '__main__':
    main()
