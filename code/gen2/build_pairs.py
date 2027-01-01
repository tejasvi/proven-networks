"""Stage-2 pair sets of the modality route: nested sets of networks (from the clean shards) with their replies, one file per arm
and size (pairs_<arm>_<size>.jsonl).

Each shape has the share of the training mix (gen2.TRAIN_RUNG_P) in every set. Every batch holds one (input dimension, kind, class
count), so a shape's pool is built from many batches: in stream order, each clean shard gives at most PER_SHARD networks (its first
ones by seed) until the pool covers the largest set. Combinations (input dimension, kind, class count) that no batch of the pool holds
are added from fill batches (fill.py: one batch per missing combination, training seeds from FILL_BASE on), so that every shape
holds every combination. Within a shape the networks are ordered by their rank within the shard, then by batch number (fill batches
after the stream), and a set takes the first ones in that order: the smaller sets are subsets of the larger ones and still span all
the pool's shards and combinations. One JSON object per line:
{"id", "messages", "shard", "index", "net_sha256", "prompt_sha256", "reply", "meta"}:
- messages: the prompt of the modality route, prompt_mod.messages_mod(n, arm);
- the network is entry `index` of the clean shard `shard` (gen2.read_shard, gen2.net_dict); net_sha256 = netid.net_sha256 of it;
- prompt_sha256 = prompt_mod.prompt_id_from(messages, net_sha256);
- reply: fmt.reply(n, program, arm), for the primary arm the network's answers at the probe points, then the program;
- meta: seed, family, shape, sizes, d, kind, k, score (agreement with the planted rule on 100,000 points, or the largest error),
  program lines and constants.

    python3 build_pairs.py --clean DIR --out DIR --sizes 30000 100000 300000
"""
import argparse, collections, glob, hashlib, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'train'))
import gen2         # noqa: E402
import fmt          # noqa: E402
import reading2     # noqa: E402
import netid        # noqa: E402
import prompt_mod   # noqa: E402


PER_SHARD = 512
FILL_NUM = 10 ** 6     # fill batches sort after the stream


def combos(shape):
    return [(d, 'argmax', k) for d in (2, 3, 4) for k in gen2.CLASS_K] + [(d, 'value', 1) for d in (2, 3, 4)]


def stream_pool(clean, top, per_shard):
    """(pool {shape: [(rank, batch number, seed, key, index)]}, last stream batch, combinations present {shape: set}, numbers of stream shards)"""
    keys = sorted(os.path.basename(f)[:-5] for f in glob.glob(os.path.join(clean, 'train_*.json')))
    nums = [int(k.split('_')[1]) for k in keys]; qt = quotas(top); pool = collections.defaultdict(list); have = collections.defaultdict(set); last = -1
    for key, num in zip(keys, nums):
        if all(len(pool[s]) >= qt[s] for s in qt): break
        facts = json.load(open(os.path.join(clean, key + '.json')))
        if len(pool[facts['shape']]) >= qt[facts['shape']] or not facts['kept']: continue
        lines = [json.loads(l) for l in open(os.path.join(clean, key + '.jsonl'))]
        order = sorted(range(len(lines)), key=lambda j: lines[j]['seed'])[:per_shard]
        pool[facts['shape']] += [(r, num, lines[j]['seed'], key, j) for r, j in enumerate(order)]; last = num
        have[facts['shape']].add((facts['d'], facts['kind'], facts['k']))
    return pool, last, have, nums


def quotas(size):
    q = {s: int(round(p * size)) for s, p in gen2.TRAIN_RUNG_P.items()}
    q[max(gen2.TRAIN_RUNG_P, key=gen2.TRAIN_RUNG_P.get)] += size - sum(q.values())
    return q


def lines_of(job):
    clean, key, idx = job
    facts, arrays, lines = gen2.read_shard(os.path.join(clean, key)); out = {}
    L = len(facts['sizes']) - 1
    for j in idx:
        nid = f"q{lines[j]['seed']}"; n = gen2.net_dict(facts, arrays, j, nid); h = netid.net_sha256(n)
        prog = lines[j]['program']; size = reading2.check_rules2(None, prog)
        meta = dict(seed=lines[j]['seed'], family=lines[j]['family'], shape=facts['shape'], sizes=facts['sizes'], d=facts['d'], kind=facts['kind'],
                    k=facts['k'], score=lines[j]['score'], program_lines=size['lines'], program_constants=size['constants'])
        out[j] = {}
        for arm in fmt.ARMS:
            msgs = prompt_mod.messages_mod(n, arm)
            out[j][arm] = json.dumps(dict(id=nid, messages=msgs, shard=key, index=j, net_sha256=h, prompt_sha256=prompt_mod.prompt_id_from(msgs, h),
                                          reply=fmt.reply(n, prog, arm), meta=meta))
    return key, out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--clean', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--sizes', nargs='+', type=int, default=[30000, 100000, 300000]); ap.add_argument('--workers', type=int, default=24)
    ap.add_argument('--per-shard', type=int, default=PER_SHARD)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    top = max(a.sizes); qt = quotas(top); pool, last, have, nums = stream_pool(a.clean, top, a.per_shard)
    short = {s: (len(pool[s]), qt[s]) for s in qt if len(pool[s]) < qt[s]}
    if short: raise SystemExit(f'not enough networks yet (have, need): {short}')
    import fill
    for shape in qt:
        for c in combos(shape):
            if c in have[shape]: continue
            key = fill.key_of(shape, *c); base = os.path.join(a.clean, key)
            if not os.path.exists(base + '.json'): raise SystemExit(f'fill batch {key} is not in the clean folder yet')
            facts = json.load(open(base + '.json')); lines = [json.loads(l) for l in open(base + '.jsonl')]
            order = sorted(range(len(lines)), key=lambda j: lines[j]['seed'])[:a.per_shard]
            pool[shape] += [(r, FILL_NUM + fill.number(shape, *c), lines[j]['seed'], key, j) for r, j in enumerate(order)]
            if order: have[shape].add(c)
    lack = {s: [c for c in combos(s) if c not in have[s]] for s in qt}; lack = {s: v for s, v in lack.items() if v}
    if lack: raise SystemExit(f'combinations without networks: {lack}')
    chosen = {s: [(num, seed, key, j) for r, num, seed, key, j in sorted(pool[s])][:qt[s]] for s in qt}   # rank first, then batch
    missing = sorted(set(range(0, last + 1)) - set(nums))
    if missing: raise SystemExit(f'{len(missing)} batches up to {last} are not in the clean folder yet, e.g. {missing[:5]}')
    jobs = collections.defaultdict(list)
    for s in qt:
        for num, seed, key, j in chosen[s]: jobs[key].append(j)
    import multiprocessing as mp
    with mp.get_context('spawn').Pool(a.workers) as p: done = dict(p.imap_unordered(lines_of, [(a.clean, k, v) for k, v in jobs.items()], chunksize=4))
    man = dict(files=[], shares=gen2.TRAIN_RUNG_P, last_batch=last, per_shard=a.per_shard, pool_shards={s: len({x[3] for x in pool[s]}) for s in qt})
    for size in sorted(a.sizes):
        q = quotas(size); members = sorted(x for s in q for x in chosen[s][:q[s]])
        for arm in fmt.ARMS:
            path = os.path.join(a.out, f'pairs_{arm}_{size}.jsonl')
            with open(path, 'w') as f:
                for num, seed, key, j in members: f.write(done[key][j][arm] + '\n')
            metas = [json.loads(done[key][j][arm])['meta'] for num, seed, key, j in members]
            man['files'].append(dict(file=os.path.basename(path), sha256=hashlib.sha256(open(path, 'rb').read()).hexdigest(), examples=len(members),
                                     bytes=os.path.getsize(path), shards=sorted({m[2] for m in members}),
                                     shape=dict(collections.Counter(m['shape'] for m in metas)), kind=dict(collections.Counter(m['kind'] for m in metas)),
                                     d=dict(collections.Counter(str(m['d']) for m in metas)), k=dict(collections.Counter(str(m['k']) for m in metas)),
                                     family=dict(collections.Counter(m['family'] for m in metas))))
    json.dump(man, open(os.path.join(a.out, 'PAIRS_MANIFEST.json'), 'w'), indent=1)
    open(os.path.join(a.out, 'PAIRS.sha256'), 'w').write(''.join(f"{f['sha256']}  {f['file']}\n" for f in man['files']))
    print(json.dumps({f['file']: (f['examples'], len(f['shards']), f['sha256'][:16]) for f in man['files']}))


if __name__ == '__main__':
    main()
