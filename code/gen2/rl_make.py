"""Networks for reinforcement learning (PLAN_ADD5): fresh gen2 networks from RL_SEEDS, with the shape and kind mix of the stage-2
pairs, screened like the training sets, delivered in one file.

    make    gen2 batches: batch i draws shape (gen2.TRAIN_RUNG_P), d, kind and class count like gen2.train_spec, from its own seeds
            RL_SEEDS.start + RL_BLOCK * i; written as gen2 shards (rl_NNNNNN)
    build   from the clean (screened) shards: per shape the share of the stage-2 pairs out of N_RL networks; each batch gives at most
            PER_BATCH networks (its first by seed), so every shape spans many (d, kind, class count) combinations; lines in a fixed
            shuffled order, so that consecutive groups of 32 mix shapes. One JSON object per line, in the stage-2 pair format
            (id, messages, shard, index, net_sha256, prompt_sha256, reply, meta) plus "net", the network in the benchmark format.

    python3 rl_make.py make --out RAW_DIR --count C [--every 4 --slot g] [--gpu 0]
    python3 rl_make.py build --clean CLEAN_DIR --out DIR
"""
import argparse, collections, glob, hashlib, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'train'))
import gen2      # noqa: E402
import fmt       # noqa: E402

RL_SEEDS = range(5_300_000_000, 5_310_000_000)
_TAKEN = gen2.EARLIER_SEEDS + [gen2.TRAIN2_SEEDS, gen2.HELDOUT2_SEEDS, range(5_100_000_000, 5_201_000_000)]   # gen2 and the planted sets
assert all(max(RL_SEEDS.start, b.start) >= min(RL_SEEDS.stop, b.stop) for b in _TAKEN)
RL_BLOCK = 64            # seeds per batch
PER_BATCH = 16           # networks a batch may give to the file
N_RL = 3840              # 120 steps of 32 networks
ORDER_SEED = 81


def rl_spec(i):
    rng = np.random.default_rng([i, 71])
    shape = str(rng.choice(list(gen2.TRAIN_RUNG_P), p=np.array(list(gen2.TRAIN_RUNG_P.values())) / sum(gen2.TRAIN_RUNG_P.values())))
    d = int(rng.choice(list(gen2.DIM_P), p=list(gen2.DIM_P.values()))); kind = 'value' if rng.random() < gen2.VALUE_SHARE else 'argmax'
    k = 1 if kind == 'value' else int(rng.choice(gen2.CLASS_K, p=gen2.class_p(shape)))
    first = RL_SEEDS.start + i * RL_BLOCK; assert first + RL_BLOCK <= RL_SEEDS.stop
    return dict(key=f'rl_{i:06d}', shape=shape, d=d, kind=kind, k=k, seeds=list(range(first, first + RL_BLOCK)))


def quotas(n):
    q = {s: int(round(p * n)) for s, p in gen2.TRAIN_RUNG_P.items()}; q[max(q, key=q.get)] += n - sum(q.values()); return q


def make(a):
    import multiprocessing as mp
    pool = mp.get_context('spawn').Pool(a.workers)
    import torch
    if a.cpu:
        torch.set_num_threads(a.threads)
        if a.steps: gen2.train_batch.__defaults__ = (a.steps, None, gen2.MINIBATCH)   # dry run only: shorter training
        dev = torch.device('cpu')
    else: dev = torch.device(f'cuda:{a.gpu}')
    for i in range(a.first + a.slot, a.first + a.count, a.every):
        spec = rl_spec(i)
        if os.path.exists(os.path.join(a.out, spec['key'] + '.json')): continue
        arrays, facts, lines = gen2.run_batch(torch, pool, spec, dev, n_jobs=4)
        gen2.write_shard(a.out, arrays, facts, lines)
        print(json.dumps({x: facts.get(x) for x in ('key', 'shape', 'd', 'kind', 'k', 'planted', 'kept')}), flush=True)


def build(a):
    import prompt_mod, netid, reading2
    keys = sorted(os.path.basename(f)[:-5] for f in glob.glob(os.path.join(a.clean, 'rl_*.json')))
    qt = quotas(a.n); chosen = collections.defaultdict(list); last = -1
    for key in keys:
        if all(len(chosen[s]) >= qt[s] for s in qt): break
        facts, arrays, lines = gen2.read_shard(os.path.join(a.clean, key)); s = facts['shape']
        if len(chosen[s]) >= qt[s] or not facts['kept']: continue
        order = sorted(range(len(lines)), key=lambda j: lines[j]['seed'])[:min(a.per_batch, qt[s] - len(chosen[s]))]
        chosen[s] += [(key, j) for j in order]; last = int(key.split('_')[1])
    short = {s: (len(chosen[s]), qt[s]) for s in qt if len(chosen[s]) < qt[s]}
    if short: raise SystemExit(f'not enough networks yet (have, need): {short}')
    nums = {int(k.split('_')[1]) for k in keys}; missing = sorted(set(range(last + 1)) - nums)
    if missing: raise SystemExit(f'{len(missing)} batches up to {last} are not in the clean folder yet, e.g. {missing[:5]}')
    items = [x for s in qt for x in chosen[s]]; np.random.default_rng(ORDER_SEED).shuffle(items)
    os.makedirs(a.out, exist_ok=True); path = os.path.join(a.out, f'rl_networks_{a.n}.jsonl'); cache = {}
    with open(path, 'w') as f:
        for key, j in items:
            if key not in cache: cache = {key: gen2.read_shard(os.path.join(a.clean, key))}
            facts, arrays, lines = cache[key]; n = gen2.net_dict(facts, arrays, j, f"r{lines[j]['seed']}"); h = netid.net_sha256(n)
            m = prompt_mod.messages_mod(n, 'primary'); size = reading2.check_rules2(None, lines[j]['program'])
            meta = dict(seed=lines[j]['seed'], family=lines[j]['family'], shape=facts['shape'], sizes=facts['sizes'], d=facts['d'], kind=facts['kind'], k=facts['k'],
                        score=lines[j]['score'], program_lines=size['lines'], program_constants=size['constants'], target_program=lines[j]['program'])
            f.write(json.dumps(dict(id=f"r{lines[j]['seed']}", messages=m, shard=key, index=j, net_sha256=h, prompt_sha256=prompt_mod.prompt_id_from(m, h),
                                    reply=fmt.reply(n, lines[j]['program'], 'primary'), meta=meta, net=n)) + '\n')
    metas = [json.loads(l)['meta'] for l in open(path)]
    man = dict(file=os.path.basename(path), sha256=hashlib.sha256(open(path, 'rb').read()).hexdigest(), networks=len(metas), unique_seeds=len({m['seed'] for m in metas}),
               shape=dict(collections.Counter(m['shape'] for m in metas)), kind=dict(collections.Counter(m['kind'] for m in metas)),
               d=dict(collections.Counter(str(m['d']) for m in metas)), k=dict(collections.Counter(str(m['k']) for m in metas)),
               batches=len({x[0] for x in items}), per_batch=a.per_batch, order_seed=ORDER_SEED, last_batch=last)
    json.dump(man, open(os.path.join(a.out, 'RL_MANIFEST.json'), 'w'), indent=1)
    open(os.path.join(a.out, 'RL.sha256'), 'w').write(f"{man['sha256']}  {man['file']}\n")
    print(json.dumps(man))


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='mode', required=True)
    m = sp.add_parser('make'); m.add_argument('--out', required=True); m.add_argument('--first', type=int, default=0); m.add_argument('--count', type=int, required=True)
    m.add_argument('--every', type=int, default=1); m.add_argument('--slot', type=int, default=0); m.add_argument('--gpu', type=int, default=0)
    m.add_argument('--workers', type=int, default=8); m.add_argument('--cpu', action='store_true'); m.add_argument('--threads', type=int, default=4); m.add_argument('--steps', type=int, default=0)
    b = sp.add_parser('build'); b.add_argument('--clean', required=True); b.add_argument('--out', required=True)
    b.add_argument('--n', type=int, default=N_RL); b.add_argument('--per-batch', type=int, default=PER_BATCH)
    a = ap.parse_args()
    make(a) if a.mode == 'make' else build(a)


if __name__ == '__main__':
    main()
