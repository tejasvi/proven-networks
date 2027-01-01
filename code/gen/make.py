"""The generator: for each seed, a label source, a trained network and a target program that passes the sampled check
against the TRAINED network.

    python3 make.py --split train --start 0 --count 1000 --workers 8 --out DIR

Seeds of training pairs and of the fresh test set come from disjoint ranges (TRAIN_SEEDS, TEST_SEEDS); --start and --count
select seeds by position in the range of the split. Every seed fixes all random choices, so a run can be repeated.
One output file per worker: DIR/<split>_<first seed>.jsonl with one record per seed (kept or dropped, with the reason).
"""
import argparse, json, os, sys, time, traceback
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'judge'))
import rules, net as netmod   # noqa: E402
import fmt                     # noqa: E402

TRAIN_SEEDS = range(1_000_000_000, 1_100_000_000)
TEST_SEEDS = range(2_000_000_000, 2_001_000_000)
SPLITS = {'train': TRAIN_SEEDS, 'test': TEST_SEEDS}
SHAPE_ORDER = ['16', '32x32', '24x24x24', '100x100']
SHAPE_P = [0.36, 0.2, 0.24, 0.2]        # more draws of the small shape, whose networks reach the goals less often
DIMS, DIM_P = [2, 3, 4], [0.4, 0.3, 0.3]
CLASSES, CLASS_P = [2, 3, 4, 5, 6], [0.3, 0.3, 0.2, 0.1, 0.1]
CLASS_P_SMALL = [0.4, 0.35, 0.15, 0.05, 0.05]   # one hidden layer of 16: fewer classes
VALUE_SHARE = 0.1
N_TRAIN = {2: 8000, 3: 12000, 4: 16000}
N_REFINE = 100000
MIN_SHARE = 0.04           # every class covers at least this share of the box
AGREE_GATE = 0.992         # argmax: refined agreement needed before the sampled check is run
ERR_GATE = 0.085           # value: largest error on the refinement sample allowed before the sampled check is run


def spec(seed):
    rng = np.random.default_rng([seed, 1])
    shape = str(rng.choice(SHAPE_ORDER, p=SHAPE_P)); d = int(rng.choice(DIMS, p=DIM_P))
    kind = 'value' if rng.random() < VALUE_SHARE else 'argmax'
    k = 1 if kind == 'value' else int(rng.choice(CLASSES, p=CLASS_P_SMALL if shape == '16' else CLASS_P))
    fams = rules.VALUE if kind == 'value' else rules.ARGMAX
    family = str(rng.choice(list(fams), p=np.array(list(fams.values())) / sum(fams.values())))
    return dict(seed=seed, shape=shape, d=d, kind=kind, k=k, family=family)


def label_source(rng, s, Xc):
    """a label source whose classes all cover at least MIN_SHARE of the box (value: an output that varies and is not mostly clipped)"""
    for _ in range(60):
        try:
            src = rules.sample(rng, s['d'], s['k'], s['kind'], s['family'])
            if isinstance(src, rules.Rule): src.program()
        except rules.TooLong: continue
        y = src.label(Xc)
        if s['kind'] == 'argmax':
            if rules.shares(y, s['k']).min() >= MIN_SHARE and y.max() < s['k']: return src
        elif y.std() >= 0.2 and (np.abs(y) >= 0.999).mean() <= 0.6: return src
    return None


def judge_net(n):
    m = dict(n); m['W'] = [np.array(l['W'], np.float32) for l in n['layers']]; m['b'] = [np.array(l['b'], np.float32) for l in n['layers']]; return m


def score(rule, X, y, th, kind):
    p = rule.predict(X, th)
    if kind == 'argmax': return float(np.mean(p == y))
    e = np.abs(p - y); return -float(e.max() + 0.1 * e.mean())


def refine(rule, X, y, kind, rng, budget=700):
    """coordinate search over the free constants on the two-decimal grid, against the trained network's answers"""
    th = rule.th.copy(); free = np.flatnonzero(rule.free); best = score(rule, X, y, th, kind); n = 0
    for step in (0.08, 0.04, 0.02, 0.01):
        improved = True
        while improved and n < budget:
            improved = False
            for i in rng.permutation(free):
                for s in (step, -step):
                    t2 = th.copy(); t2[i] = round(th[i] + s, 2); v = score(rule, X, y, t2, kind); n += 1
                    if v > best + 1e-12: th, best, improved = t2, v, True; break
                if n >= budget: break
    return th, n


def make_one(seed, split, search=None):
    t0 = time.time(); s = spec(seed); rng = np.random.default_rng([seed, 2]); d, k, kind = s['d'], s['k'], s['kind']
    rec = dict(split=split, **s)
    src = label_source(rng, s, rng.uniform(-1, 1, (20000, d)))
    if src is None: return dict(rec, kept=False, reason='no label source with every class present')
    X = rng.uniform(-1, 1, (N_TRAIN[d], d)); y = src.label(X)
    Xv = rng.uniform(-1, 1, (5000, d)) if kind == 'value' else None; yv = src.label(Xv) if kind == 'value' else None
    hidden = netmod.SHAPES[s['shape']]
    model, facts = netmod.train(seed, d, hidden, k, kind, X, y, Xv, yv)
    n = netmod.export(model, f'g{seed}', d, list(hidden), k if kind == 'argmax' else 1, kind)
    if kind == 'argmax':
        acc = float(np.mean(fmt.answer(n, X) == y)); rec['train_accuracy'] = acc
        if acc < 0.995: return dict(rec, kept=False, reason=f'training accuracy {acc:.4f} below 0.995', epochs=facts['epochs'], seconds=round(time.time() - t0, 1))
    else:
        err = float(np.abs(fmt.answer(n, Xv) - yv).max()); rec['heldout_max_error'] = err
        if err >= 0.04: return dict(rec, kept=False, reason=f'held-out maximum error {err:.4f} not below 0.04', epochs=facts['epochs'], seconds=round(time.time() - t0, 1))
    rec['epochs'] = facts['epochs']
    Xr = rng.uniform(-1, 1, (N_REFINE, d)); yr = fmt.answer(n, Xr)
    try:
        if isinstance(src, rules.Smooth):
            rule = rules.fit_linmax(Xr[:40000], yr[:40000], d, k, cross=d <= 3) if kind == 'argmax' else rules.fit_vpoly(Xr[:40000], yr[:40000], d, cross=d <= 3)
        else: rule = src
        rec['start_score'] = score(rule, Xr, yr, rule.th, kind)
        th, evals = refine(rule, Xr[:50000], yr[:50000], kind, rng)
        program = rule.program(th)
    except rules.TooLong: return dict(rec, kept=False, reason='program line too long', seconds=round(time.time() - t0, 1))
    sc = score(rule, Xr, yr, th, kind); rec.update(refine_score=sc, refine_evals=evals)
    if kind == 'argmax' and sc < AGREE_GATE: return dict(rec, kept=False, reason=f'refined agreement {sc:.4f} below {AGREE_GATE}', seconds=round(time.time() - t0, 1))
    if kind == 'value':
        e = float(np.abs(rule.predict(Xr, th) - yr).max()); rec['refine_max_error'] = e
        if e > ERR_GATE: return dict(rec, kept=False, reason=f'refined maximum error {e:.4f} above {ERR_GATE}', seconds=round(time.time() - t0, 1))
    if search is not None:
        res = search(judge_net(n), program)
        rec['check'] = {kk: v for kk, v in res.items() if kk != 'examples'}
        if res['verdict'] != 'not refuted': return dict(rec, kept=False, reason=f"sampled check: {res['verdict']} ({res.get('detail', '')[:200]})", program=program, seconds=round(time.time() - t0, 1))
    return dict(rec, kept=True, net=n, program=program, seconds=round(time.time() - t0, 1))


def worker(args):
    split, seeds, out, use_check = args
    import reading
    search = reading.search if use_check else None
    path = os.path.join(out, f'{split}_{seeds[0]}.jsonl')
    done = set()
    if os.path.exists(path):
        for line in open(path):
            try: done.add(json.loads(line)['seed'])
            except Exception: pass
    with open(path, 'a') as f:
        for seed in seeds:
            if seed in done: continue
            try: r = make_one(seed, split, search)
            except Exception: r = dict(seed=seed, split=split, kept=False, reason='error: ' + traceback.format_exc()[-800:])
            f.write(json.dumps(r) + '\n'); f.flush()
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=list(SPLITS), required=True)
    ap.add_argument('--start', type=int, default=0); ap.add_argument('--count', type=int, required=True)
    ap.add_argument('--workers', type=int, default=1); ap.add_argument('--chunk', type=int, default=25)
    ap.add_argument('--out', required=True); ap.add_argument('--no-check', action='store_true')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    R = SPLITS[a.split]; seeds = [R[i] for i in range(a.start, a.start + a.count)]
    jobs = [(a.split, seeds[i:i + a.chunk], a.out, not a.no_check) for i in range(0, len(seeds), a.chunk)]
    if a.workers == 1:
        for j in jobs: worker(j)
    else:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(a.workers, maxtasksperchild=4) as p:
            for path in p.imap_unordered(worker, jobs): pass


if __name__ == '__main__':
    main()
