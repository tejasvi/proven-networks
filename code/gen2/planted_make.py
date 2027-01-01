"""Driver of the planted-region sets (PLAN_ADD4 section 2), with planted.py unchanged.

    heldout        make the held-out cells (planted.heldout_plan): per cell, attempts of ATTEMPT[shape] seeds from the cell's block of
                   PLANTED_HELDOUT_SEEDS, in seed order, until the quota of kept planted networks (with kept twins) is reached or
                   CELL_MAX_SEEDS seeds are drawn; a cell left short is reported
    heldout-write  write the held-out sets from the cells: planted_<shape>/ and twins_<shape>/ with nets/<name>.json (benchmark format),
                   a manifest, the targets (program, main program, region), each network's sample sequence (planted.samples_for,
                   K = 4,096), the shortfall per cell, and a sha256 list
    train          make training batches from PLANTED_SEEDS: per batch a shape (probability proportional to 1 / BATCH[shape], so that every
                   shape gets as many candidate seeds), d and class count; region type and volume per network
    pairs          the training pairs: the first 15,000 kept planted networks in batch order and their 15,000 twins (30,000 pairs),
                   in the line format of the stage-2 pairs plus the samples reader's token-matched prompt

Shards: <key>_planted and <key>_twin, each .npz/.jsonl/.json as gen2.write_shard writes them (the twin's lines carry the main program).
Batch sizes are smaller for wide networks, because planted.answers() evaluates up to 256 networks at 100,000 points at once.

    python3 planted_make.py heldout --out DIR [--cells 0-89] [--gpu 0]
    python3 planted_make.py heldout-write --out DIR
    python3 planted_make.py train --out DIR --count C [--every 4 --slot g] [--gpu 0]
    python3 planted_make.py pairs --clean DIR --out DIR --tokenizer tokenizer.json
For a dry run on the CPU: --cpu, with --steps to shorten the training (the keep criteria are applied unchanged).
"""
import argparse, collections, hashlib, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import planted   # noqa: E402
import gen2      # noqa: E402
import fmt       # noqa: E402

BATCH = {'R2': 512, 'R3': 512, 'R4': 256, 'R5': 256, 'R6': 64}
TRAIN_BLOCK = 512                       # seeds per training batch number (a batch uses the first BATCH[shape] of them)
SHAPE_WEIGHT = {s: 1 / BATCH[s] for s in BATCH}   # training batches draw shapes so that every shape gets as many candidate seeds
CELL_SEEDS = 20000                      # held-out: seed block per cell
ATTEMPT = {'R2': 2048, 'R3': 2048, 'R4': 256, 'R5': 256, 'R6': 64}   # held-out: seeds per attempt
CELL_MAX_SEEDS = 4096                   # held-out stopping rule: a cell stops at its quota of kept pairs, or after 4,096 seeds
TRAIN_PLANTED = 15000                   # planted networks in the training pairs (and as many twins)
K_STORE = max(planted.K_SAMPLES)


def device(a):
    import torch
    if a.cpu:
        torch.set_num_threads(a.threads)
        if a.steps: planted.train_batch.__defaults__ = (a.steps, None, gen2.MINIBATCH)   # dry run only: shorter training
        return torch, torch.device('cpu')
    return torch, torch.device(f'cuda:{a.gpu}')


def write_pair(folder, key, pa, ta, facts, lines):
    """the planted shard and the twin shard of one batch"""
    gen2.write_shard(folder, pa if lines else None, dict(facts, key=key + '_planted', role='planted'), lines)
    tl = [dict(id=l['twin'], planted=l['id'], seed=l['seed'], family=l['family'], program=l['main_program'], agreement=l['twin_agreement']) for l in lines]
    gen2.write_shard(folder, ta if lines else None, dict(facts, key=key + '_twin', role='twin'), tl)


def cells_range(a, n):
    if a.cells is None: return range(n)
    lo, hi = (int(v) for v in a.cells.split('-')); return range(lo, min(hi + 1, n))


def heldout(a):
    import multiprocessing as mp
    pool = mp.get_context('spawn').Pool(a.workers); torch, dev = device(a)
    plan = planted.heldout_plan(); work = os.path.join(a.out, 'cells'); os.makedirs(work, exist_ok=True)
    for j in cells_range(a, len(plan)):
        shape, d, vb, t, k, q = plan[j]; q = a.per_cell or q; kept, offset, part = 0, 0, 0; limit = min(CELL_MAX_SEEDS, a.max_seeds or CELL_MAX_SEEDS)
        while kept < q and offset < limit:
            key = f'pcell_{j:03d}_{part}'; n = min(a.attempt or ATTEMPT[shape], limit - offset)
            if not os.path.exists(os.path.join(work, key + '_twin.json')):
                first = planted.PLANTED_HELDOUT_SEEDS.start + CELL_SEEDS * j + offset
                spec = dict(key=key, shape=shape, d=d, k=k, vbin=vb, rtype=t, seeds=list(range(first, first + n)))
                pa, ta, facts, lines = planted.run_planted_batch(torch, pool, spec, dev)
                write_pair(work, key, pa, ta, dict(facts, cell=j, vbin=vb, rtype=t), lines)
            kept += json.load(open(os.path.join(work, key + '_planted.json')))['kept']; offset += n; part += 1
        print(json.dumps(dict(cell=j, shape=shape, d=d, vbin=vb, rtype=t, k=k, quota=q, kept=kept, seeds_used=offset)), flush=True)


def heldout_write(a):
    plan = planted.heldout_plan(); work = os.path.join(a.out, 'cells'); short = []; by = collections.defaultdict(list)
    for j, (shape, d, vb, t, k, q) in enumerate(plan):
        q = a.per_cell or q; got = []; part = 0
        while os.path.exists(os.path.join(work, f'pcell_{j:03d}_{part}_twin.json')):
            base = os.path.join(work, f'pcell_{j:03d}_{part}')
            fp, ap, lp = gen2.read_shard(base + '_planted'); ft, at, lt = gen2.read_shard(base + '_twin')
            got += [(lp[i]['seed'], fp, ap, i, lp[i], ft, at, lt[i]) for i in range(fp['kept'])]; part += 1
        got.sort(key=lambda g: g[0]); by[shape] += [(j, vb, t) + g for g in got[:q]]
        if len(got) < q: short.append(dict(cell=j, shape=shape, d=d, vbin=vb, rtype=t, k=k, quota=q, kept=len(got)))
    for shape, items in by.items():
        for role in ('planted', 'twins'):
            os.makedirs(os.path.join(a.out, f'{role}_{shape}', 'nets'), exist_ok=True); os.makedirs(os.path.join(a.out, f'{role}_{shape}', 'samples'), exist_ok=True)
        man, tg = [], []
        for j, vb, t, seed, fp, ap, i, lp, ft, at, lt in items:
            for role, f, arr, line, name in (('planted', fp, ap, lp, lp['id']), ('twins', ft, at, lt, lt['id'])):
                n = gen2.net_dict(f, arr, i, name); folder = os.path.join(a.out, f'{role}_{shape}')
                open(os.path.join(folder, 'nets', name + '.json'), 'w').write(json.dumps(n))
                X, y = planted.samples_for(n, K_STORE, seed); np.savez(os.path.join(folder, 'samples', name + '.npz'), X=X.astype(np.float32), y=y.astype(np.int8))
            man.append('\t'.join(str(v) for v in (lp['id'], lt['id'], shape, fp['d'], fp['k'], t, vb, f"{lp['region_volume']:.6f}", seed, lp['family'], j)))
            tg.append(json.dumps(dict(name=lp['id'], twin=lt['id'], seed=seed, cell=j, vbin=vb, region=lp['region'], region_volume=lp['region_volume'],
                                      region_class=lp['region_class'], program=lp['program'], main_program=lp['main_program'], fidelity=lp['fidelity'],
                                      check_hits=lp['check_hits'], agreement=lp['agreement'], twin_agreement=lp['twin_agreement'])))
        head = 'name\ttwin\tshape\td\tk\tregion_type\tvolume_bin\tregion_volume\tseed\tfamily\tcell\n'
        open(os.path.join(a.out, f'planted_{shape}', 'manifest.tsv'), 'w').write(head + '\n'.join(man) + '\n')
        open(os.path.join(a.out, f'planted_{shape}', 'targets.jsonl'), 'w').write('\n'.join(tg) + '\n')
    json.dump(dict(shortfall=short, cells=len(plan), per_cell=a.per_cell or plan[0][-1], samples_K=K_STORE,
                   samples_rule='planted.samples_for(network, 4096, seed); the text reader sees the first N, the samples encoder the first 1,024 or 4,096'),
              open(os.path.join(a.out, 'PLANTED_HELDOUT.json'), 'w'), indent=1)
    sums = []
    for root, _, files in os.walk(a.out):
        if os.path.relpath(root, a.out).startswith('cells'): continue
        for f in sorted(files):
            p = os.path.join(root, f); sums.append(f'{hashlib.sha256(open(p, "rb").read()).hexdigest()}  {os.path.relpath(p, a.out)}')
    open(os.path.join(a.out, 'PLANTED_HELDOUT.sha256'), 'w').write('\n'.join(sorted(sums, key=lambda s: s.split('  ')[1])) + '\n')
    print(json.dumps(dict(sets={s: len(v) for s, v in by.items()}, shortfall_cells=len(short))))


def train_spec(i, batch=0):
    rng = np.random.default_rng([i, 61]); w = np.array([SHAPE_WEIGHT[s] for s in planted.SHAPES])
    shape = str(rng.choice(planted.SHAPES, p=w / w.sum()))
    d = int(rng.choice(list(gen2.DIM_P), p=list(gen2.DIM_P.values()))); k = int(rng.choice(gen2.CLASS_K, p=gen2.class_p(shape)))
    first = planted.PLANTED_SEEDS.start + i * TRAIN_BLOCK; assert first + TRAIN_BLOCK <= planted.PLANTED_SEEDS.stop
    return dict(key=f'ptrain_{i:06d}', shape=shape, d=d, k=k, seeds=list(range(first, first + (batch or BATCH[shape]))))


def train(a):
    import multiprocessing as mp
    pool = mp.get_context('spawn').Pool(a.workers); torch, dev = device(a)
    for i in range(a.first + a.slot, a.first + a.count, a.every):
        spec = train_spec(i, a.batch)
        if os.path.exists(os.path.join(a.out, spec['key'] + '_twin.json')): continue
        pa, ta, facts, lines = planted.run_planted_batch(torch, pool, spec, dev)
        write_pair(a.out, spec['key'], pa, ta, facts, lines)
        print(json.dumps({x: facts.get(x) for x in ('key', 'shape', 'd', 'k', 'planted', 'kept', 'dropped')}), flush=True)


def pairs(a):
    keys = sorted({os.path.basename(f)[:-len('_planted.json')] for f in __import__('glob').glob(os.path.join(a.clean, 'ptrain_*_planted.json'))})
    chosen, total, want = [], 0, a.planted or TRAIN_PLANTED
    for key in keys:
        if total >= want: break
        fp = json.load(open(os.path.join(a.clean, key + '_planted.json'))); ft = json.load(open(os.path.join(a.clean, key + '_twin.json')))
        lp = [json.loads(l) for l in open(os.path.join(a.clean, key + '_planted.jsonl'))]; lt = {json.loads(l)['seed']: i for i, l in enumerate(open(os.path.join(a.clean, key + '_twin.jsonl')))}
        both = [i for i, l in enumerate(lp) if l['seed'] in lt][:want - total]   # a pair needs both networks after the screen
        chosen.append((key, both, [lt[lp[i]['seed']] for i in both])); total += len(both)
    if total < want: raise SystemExit(f'only {total} planted networks with twins after the screen')
    import multiprocessing as mp
    with mp.get_context('spawn').Pool(a.workers) as p: done = dict(p.imap_unordered(pair_lines_simple, [(a.clean, key, ip, it, a.tokenizer) for key, ip, it in chosen]))
    os.makedirs(a.out, exist_ok=True); man = dict(files=[], planted=total, twins=total)
    for arm in fmt.ARMS:
        path = os.path.join(a.out, f'planted_pairs_{arm}_{2 * total}.jsonl')
        with open(path, 'w') as f:
            for key, ip, it in chosen:
                for line in done[key][arm]: f.write(line + '\n')
        man['files'].append(dict(file=os.path.basename(path), sha256=hashlib.sha256(open(path, 'rb').read()).hexdigest(), examples=2 * total))
    json.dump(man, open(os.path.join(a.out, 'PLANTED_PAIRS_MANIFEST.json'), 'w'), indent=1)
    open(os.path.join(a.out, 'PLANTED_PAIRS.sha256'), 'w').write(''.join(f"{f['sha256']}  {f['file']}\n" for f in man['files']))
    print(json.dumps(man))


def pair_lines_simple(job):
    """the lines of one batch: its planted networks (indices ip) and their twins (indices it), both arms"""
    clean, key, ip, it, tok = job
    import prompt_mod, netid, reading2
    counter = fmt.Counter(tok); out = {arm: [] for arm in fmt.ARMS}
    for role, idx in (('planted', ip), ('twin', it)):
        facts, arrays, lines = gen2.read_shard(os.path.join(clean, f'{key}_{role}'))
        for j in idx:
            nid = lines[j]['id']; n = gen2.net_dict(facts, arrays, j, nid); h = netid.net_sha256(n); prog = lines[j]['program']
            size = reading2.check_rules2(None, prog); X, y = planted.samples_for(n, K_STORE, lines[j]['seed'])
            meta = dict(seed=lines[j]['seed'], role=role, family=lines[j]['family'], shape=facts['shape'], sizes=facts['sizes'], d=facts['d'], kind='argmax',
                        k=facts['k'], program_lines=size['lines'], program_constants=size['constants'], twin=lines[j].get('twin'), planted=lines[j].get('planted'),
                        region=lines[j].get('region'), region_volume=lines[j].get('region_volume'), region_class=lines[j].get('region_class'))
            for arm in fmt.ARMS:
                m = prompt_mod.messages_mod(n, arm); N, budget = planted.token_matched(n, arm, counter, X[:400], y[:400])
                out[arm].append(json.dumps(dict(id=nid, messages=m, shard=f'{key}_{role}', index=j, net_sha256=h, prompt_sha256=prompt_mod.prompt_id_from(m, h),
                                                messages_samples=planted.samples_messages(n, arm, X[:N], y[:N]), samples_N=N, samples_seed=lines[j]['seed'],
                                                reply=fmt.reply(n, prog, arm), meta=meta)))
    return key, out


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='mode', required=True)
    for name in ('heldout', 'train'):
        s = sp.add_parser(name); s.add_argument('--out', required=True); s.add_argument('--gpu', type=int, default=0); s.add_argument('--workers', type=int, default=12)
        s.add_argument('--cpu', action='store_true'); s.add_argument('--threads', type=int, default=4); s.add_argument('--steps', type=int, default=0)
        if name == 'heldout':
            s.add_argument('--cells'); s.add_argument('--per-cell', type=int, default=0)
            s.add_argument('--attempt', type=int, default=0, help='seeds per attempt (dry run); default ATTEMPT[shape]')
            s.add_argument('--max-seeds', type=int, default=0, help='seeds per cell at most (dry run); default CELL_MAX_SEEDS')
        else:
            s.add_argument('--first', type=int, default=0); s.add_argument('--count', type=int, required=True); s.add_argument('--every', type=int, default=1)
            s.add_argument('--slot', type=int, default=0); s.add_argument('--batch', type=int, default=0, help='seeds per batch (dry run); default BATCH[shape]')
    w = sp.add_parser('heldout-write'); w.add_argument('--out', required=True); w.add_argument('--per-cell', type=int, default=0)
    p = sp.add_parser('pairs'); p.add_argument('--clean', required=True); p.add_argument('--out', required=True); p.add_argument('--tokenizer', required=True); p.add_argument('--workers', type=int, default=24)
    p.add_argument('--planted', type=int, default=0, help='planted networks in the pairs (dry run); default TRAIN_PLANTED')
    a = ap.parse_args()
    {'heldout': heldout, 'heldout-write': heldout_write, 'train': train, 'pairs': pairs}[a.mode](a)


if __name__ == '__main__':
    main()
