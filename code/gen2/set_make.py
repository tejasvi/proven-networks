"""The proven set's large run (PLAN_SET sections 2 to 4): candidates for the training, development and test splits from their
reserved seed ranges with both generators, d = 2 and 3, and for the hard part with d = 4 (split hard4, its own range, the same shapes
and rule kinds), on CPUs only. The published sampled check, the reference screen, the cards and the network files are the pilot's
(pilot_make.py, imported unchanged); added here are the split ranges, the selection of all splits with the near-copy screen between
them, and the public and private files of the test split.

    gen1    --split S --start P --count N       first generator (make.worker) on positions P to P+N-1 of the split's first half
    gen2    --split S --first B --count N       GPU generator (gen2.run_batch) on the CPU, batches B to B+N-1 (64 seeds each) of the
            [--every E --slot K]                split's second half; shape, d, kind and classes of a batch drawn as in the pilot;
            [--batches B1 B2 ..]                or the batches listed (chosen ahead for a stratum that needs more candidates)
    check   --split S --gen1 DIR.. --gen2 DIR.. the published sampled check (the loop form where the published translator refuses
                                                list.index) and the screen against the published networks, T1, T3 and the held-out sets
    select  --train FILE.. --dev FILE.. --test FILE.. --hard4 FILE.. --d-split 55/45|60/40 [--base SELECTION] --out FILE
            [--fixed-train FILE.. --fixed-manifest MANIFEST]  entries screened against but not counted (the pilot's part)
                                                the entries of all splits in the large run's mix (PLAN_SET_ADD2: shape weights, the d split
                                                inside every shape, value 10 to 13%, at most 25% from one rule kind); an entry of a later
                                                split that nearly copies an entry of another split is dropped and replaced until no such
                                                pair is left; --base: the selection of an earlier stage, kept and counted
    write   --split S --selection FILE --checked FILE.. --out DIR [--private DIR] [--exclude SELECTION..]
                                                the split's files as in the pilot; test: networks and short cards (no seed, rule kind,
                                                check numbers or program) in DIR, the full entries in the private folder

Seeds: each split's range is cut in halves, the first for the first generator and the second for the GPU generator, as in the pilot.
Training continues after the pilot (first generator from position 4,000, GPU generator from batch 56), and the pilot's 500 entries are
the first training entries. The test split starts at offsets inside its halves that are drawn once from the operating system and kept
apart (--secret), so that its networks cannot be drawn again from the public seed rule.
Sizes: 8,900 training, 1,120 development and 1,120 test entries are attempted, for 8,000, 1,000 and 1,000 proven at 90%; the hard
part attempts 1,000 (range 7,300,000,000 to 7,399,999,999), published with the share proven.
"""
import argparse, collections, glob, hashlib, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE)
for p in (HERE, os.path.join(CODE, 'gen'), CODE, os.path.join(CODE, 'leak')): sys.path.insert(0, p)
import pilot_make   # noqa: E402   (sets the generators' paths and imports gen2)
import fmt          # noqa: E402

SPLITS = {'train': pilot_make.SET_TRAIN, 'dev': pilot_make.SET_DEV, 'test': pilot_make.SET_TEST, 'hard4': range(7_300_000_000, 7_400_000_000)}
ORDER = list(SPLITS)
DIMS = {'train': (2, 3), 'dev': (2, 3), 'test': (2, 3), 'hard4': (4,)}     # the hard part: d = 4, the same shapes and rule kinds
PLANTED_SET_SEEDS = range(7_400_000_000, 7_500_000_000)                 # the planted-region part (planted_set.py), its own range
assert all(max(r.start, SPLITS['hard4'].start) >= min(r.stop, SPLITS['hard4'].stop) for r in pilot_make._TAKEN + [pilot_make.SET_TRAIN, pilot_make.SET_DEV, pilot_make.SET_TEST])
PILOT_GEN1, PILOT_GEN2 = 4000, 56          # first-generator positions and GPU-generator batches of the pilot
TARGET = {'train': 8600, 'dev': 1075, 'test': 1075, 'hard4': 1000}       # attempted entries (PLAN_SET_ADD2 section 4)
STAGE1 = 1000                                                            # the first training entries, proven before the rest
SHAPE_WEIGHT = {'none': 0.155, '4': 0.155, '8': 0.155, '16': 0.155, '32x32': 0.155, '100x100': 0.155, '24x24x24': 0.07}   # section 2
D_SPLITS = {'55/45': {2: 0.55, 3: 0.45}, '60/40': {2: 0.60, 3: 0.40}}     # d inside every shape, chosen by calibration test A
PUBLIC_TEST = ('id', 'split', 'shape', 'sizes', 'd', 'kind', 'classes', 'clamp', 'sha256', 'proven_bound', 'proof')


def halves(split):
    R = SPLITS[split]; mid = R.start + len(R) // 2
    return range(R.start, mid), range(mid, R.stop)


assert halves('train') == (pilot_make.GEN1_SEEDS, pilot_make.GEN2_SEEDS)


def secret(path, create=False):
    """the test split's offsets (positions of the first generator, batches of the GPU generator), drawn once by the operating system"""
    if not os.path.exists(path):
        if not create: raise SystemExit('the file of test offsets does not exist; pass --create-secret once')
        import secrets
        g1, g2 = halves('test')
        s = dict(gen1=secrets.randbelow(len(g1) - 10_000_000), gen2=secrets.randbelow(len(g2) // pilot_make.GEN2_BATCH - 100_000))
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'w') as f: json.dump(s, f)
    return json.load(open(path))


def offset(a, gen):
    if a.split != 'test': return 0
    if not a.secret: raise SystemExit('the test split needs --secret FILE (kept with the private files)')
    return secret(a.secret, a.create_secret)[gen]


# ---- generation -----------------------------------------------------------------------------------------------------
def gen1(a):
    import make, multiprocessing as mp
    assert a.split != 'train' or a.start >= PILOT_GEN1, 'training positions below 4,000 are the pilot'
    first = halves(a.split)[0]; off = offset(a, 'gen1'); seeds = [first[off + i] for i in range(a.start, a.start + a.count)]
    os.makedirs(a.out, exist_ok=True); jobs = [(f'set_{a.split}', seeds[i:i + 3], a.out, True) for i in range(0, len(seeds), 3)]
    with mp.get_context('fork').Pool(a.workers, maxtasksperchild=4) as p:
        for _ in p.imap_unordered(make.worker, jobs): pass


def gen2_spec(split, i):
    """batch i of a split: shape, d, kind and classes as batch i of the pilot (pilot_make.gen2_spec; d = 4 in the hard part), seeds
    from the split's second half"""
    s = pilot_make.gen2_spec(i); second = halves(split)[1]; first = second.start + pilot_make.GEN2_BATCH * i
    assert first + pilot_make.GEN2_BATCH <= second.stop
    key = s['key'] if split == 'train' and i < PILOT_GEN2 else f'set2_{split}_{i:07d}'
    return dict(s, key=key, seeds=list(range(first, first + pilot_make.GEN2_BATCH)), **({'d': 4} if split == 'hard4' else {}))


def gen2(a):
    import multiprocessing as mp
    pool = mp.get_context('spawn').Pool(a.workers)
    import torch, gen2 as G
    batches = a.batches or list(range(a.first, a.first + a.count))           # --batches: chosen batches, for example for a thin stratum
    assert a.split != 'train' or min(batches) >= PILOT_GEN2, 'training batches below 56 are the pilot'
    torch.set_num_threads(a.threads); dev = torch.device('cpu'); off = offset(a, 'gen2'); os.makedirs(a.out, exist_ok=True)
    for j in batches[a.slot::a.every]:
        spec = gen2_spec(a.split, off + j)
        if os.path.exists(os.path.join(a.out, spec['key'] + '.json')): continue
        arrays, facts, lines = G.run_batch(torch, pool, spec, dev, n_jobs=4); G.write_shard(a.out, arrays, facts, lines)
        print(json.dumps({x: facts.get(x) for x in ('key', 'shape', 'd', 'kind', 'k', 'planted', 'kept')}), flush=True)


# ---- candidates and the published check -----------------------------------------------------------------------------
def candidates(g1dirs, g2dirs, dims=(2, 3)):
    """pilot_make.candidates over several folders of any split: the kept networks with d in dims of each generator's rule kinds"""
    import make
    G = pilot_make.gen2; out = []
    for g1 in g1dirs:
        for f in sorted(glob.glob(os.path.join(g1, 'set_*.jsonl'))):
            for line in open(f):
                r = json.loads(line)
                if not r.get('kept') or r['d'] not in dims or r['family'] not in pilot_make.GEN1_KINDS: continue
                n = r['net']; steps_per_epoch = -(-make.N_TRAIN[r['d']] // 256)
                rec = dict(data_size=make.N_TRAIN[r['d']], epochs=r.get('epochs'), steps=(r.get('epochs') or 0) * steps_per_epoch, batch=256,
                           train_accuracy=r.get('train_accuracy'), heldout_max_error=r.get('heldout_max_error'), refine_score=r.get('refine_score'))
                out.append((f"g1_{r['seed']}", 'gen1', n, r['program'], dict(seed=r['seed'], shape=r['shape'], d=r['d'], kind=r['kind'], k=r['k'], family=r['family'], training=rec)))
    for g2 in g2dirs:
        for f in sorted(glob.glob(os.path.join(g2, '*.json'))):
            facts, arrays, lines = G.read_shard(f[:-5])
            for j, l in enumerate(lines):
                if l['family'] not in pilot_make.GEN2_KINDS or facts['d'] not in dims: continue
                n = G.net_dict(facts, arrays, j, f"g2_{l['seed']}")
                rec = dict(data_size=G.N_TRAIN[facts['d']], steps=G.STEPS, batch=G.MINIBATCH, learning_rate=G.LR[facts['shape']],
                           agreement_with_rule_100k=l['score'] if facts['kind'] == 'argmax' else None, max_error_vs_rule_100k=l['score'] if facts['kind'] == 'value' else None)
                shape = pilot_make.SHAPE_NAME[facts['shape']] or 'none'
                out.append((f"g2_{l['seed']}", 'gen2', n, l['program'], dict(seed=l['seed'], shape=shape, d=facts['d'], kind=facts['kind'], k=facts['k'], family=l['family'], training=rec)))
    return out


def arrays_of(n, seed):
    a = {f'W{i}': np.array([l['W']], np.float32) for i, l in enumerate(n['layers'])}; a.update({f'b{i}': np.array([l['b']], np.float32) for i, l in enumerate(n['layers'])})
    a['seed'] = np.array([seed]); return a


def check(a):
    done = {json.loads(l)['id'] for f in a.skip for l in open(f)}               # candidates checked in an earlier stage
    items = [x for x in candidates(a.gen1, a.gen2, DIMS[a.split]) if x[0] not in done]; pilot_make.published(a.eval_code, a.pub_code)
    import multiprocessing as mp
    with mp.get_context('fork').Pool(a.workers) as p: checked = dict(p.imap_unordered(pilot_make._check, items, chunksize=2))
    import torch, leak_check2
    refs = leak_check2.Refs(torch, torch.device('cpu'), leak_check2.reference_nets(a.bench, a.t1, a.heldout, a.extra)); c = collections.Counter()
    with open(a.out, 'w') as f:
        for cid, gen, n, prog, meta in items:
            near = refs.near(arrays_of(n, meta['seed']), n['sizes'], n['kind'])[0]; c[(checked[cid]['check']['verdict'], bool(near))] += 1
            f.write(json.dumps(dict(id=cid, generator=gen, meta=meta, net=n, near=near, **checked[cid])) + '\n')
    print(json.dumps(dict(split=a.split, candidates=len(items), verdict_and_near=[(k[0], k[1], v) for k, v in c.items()], references=dict(refs.count))))


# ---- near copies ----------------------------------------------------------------------------------------------------
def group_of(n): return (fmt.dim(n), n['kind'], n['sizes'][-1])


def answers(n):
    """the answers on the reference screen's fixed points (classes as small integers, values in float64)"""
    import leak_check
    y = fmt.answer(n, leak_check.points(fmt.dim(n)))
    return y.astype(np.int8) if n['kind'] == 'argmax' else y.astype(np.float64)


def onehot(Y, k):
    O = np.zeros((Y.shape[0], Y.shape[1] * k), np.float32); O[np.arange(Y.shape[0])[:, None], np.arange(Y.shape[1])[None, :] * k + Y] = 1
    return O


def near_pairs(A, B=None, blk=2048):
    """pairs (i, j, share) of items of A and B (of A among themselves when B is None, i < j) that nearly copy each other by the reference
    screen's rule (leak_check): argmax, the same class count and agreement >= 97% on the 20,000 fixed points; value, within 5% of the
    range on >= 99% of them. Items are (group_of(network), answers(network)). Computed in blocks of blk networks, one class at a time,
    so that the memory stays small whatever the number of networks."""
    import leak_check
    same = B is None; B = A if same else B; out = []
    ga, gb = collections.defaultdict(list), collections.defaultdict(list)
    for i, (g, _) in enumerate(A): ga[g].append(i)
    for j, (g, _) in enumerate(B): gb[g].append(j)
    for g, ia in ga.items():
        jb = gb.get(g)
        if not jb: continue
        YA = np.stack([A[i][1] for i in ia]); YB = YA if same else np.stack([B[j][1] for j in jb]); P = YA.shape[1]
        for x0 in range(0, len(ia), blk):
            ya = YA[x0:x0 + blk]
            for y0 in range(x0 if same else 0, len(jb), blk):
                yb = YB[y0:y0 + blk]
                if g[1] == 'argmax':
                    S = np.zeros((len(ya), len(yb)), np.float32)
                    for c in range(g[2]): S += (ya == c).astype(np.float32) @ (yb == c).astype(np.float32).T
                    S /= P; hit = S >= leak_check.AGREE
                else:
                    S = np.stack([(np.abs(yb - y) < 2 * leak_check.VALUE_TOL).mean(1) for y in ya]); hit = S >= leak_check.VALUE_SHARE
                if same and x0 == y0: hit = np.triu(hit, 1)
                out += [(ia[x0 + x], jb[y0 + y], float(S[x, y])) for x, y in np.argwhere(hit)]
    return out


_ANSWERS = {}


def cross_pairs(sel):
    """pairs of entries of different splits that nearly copy each other: (split, id, split, id, share)"""
    flat = [(s, r) for s in ORDER for r in sel.get(s, [])]
    for _, r in flat:
        if r['id'] not in _ANSWERS: _ANSWERS[r['id']] = (group_of(r['net']), answers(r['net']))
    pairs = near_pairs([_ANSWERS[r['id']] for _, r in flat])
    return [(flat[i][0], flat[i][1]['id'], flat[j][0], flat[j][1]['id'], v) for i, j, v in pairs if flat[i][0] != flat[j][0]]


# ---- selection ------------------------------------------------------------------------------------------------------
def caps(n):
    """caps of a split of n entries: per shape a seventh (rounded up), per rule kind 25%, value entries 10% to 13%"""
    return dict(shape=-(-n // 7), kind=n // 4, value_min=-(-n // 10), value_max=round(0.13 * n))


assert caps(500) == dict(shape=pilot_make.SHAPE_CAP, kind=pilot_make.KIND_CAP, value_min=pilot_make.VALUE_MIN, value_max=pilot_make.VALUE_MAX)


def usable(r): return r['check']['verdict'] == 'not refuted' and not r['near'] and r['loop_equal'] is not False


def select(rows, n, base=(), drop=frozenset()):
    """pilot_make.select for a split of n entries that already holds the entries in base (counted, not taken again), without the ids in
    drop; for n = 500 and no base it takes the pilot's entries"""
    c = caps(n); taken = {r['id'] for r in base} | set(drop); groups = collections.defaultdict(list)
    for r in sorted((r for r in rows if usable(r) and r['id'] not in taken), key=lambda r: hashlib.sha256(r['id'].encode()).hexdigest()):
        groups[(r['meta']['shape'], r['meta']['family'])].append(r)
    value = {g: v[0]['meta']['kind'] == 'value' for g, v in groups.items()}
    shape_n, kind_n, cell_n, value_n = collections.Counter(), collections.Counter(), collections.Counter(), 0
    for r in base:
        g = (r['meta']['shape'], r['meta']['family']); shape_n[g[0]] += 1; kind_n[g[1]] += 1; cell_n[g] += 1; value_n += r['meta']['kind'] == 'value'
    chosen = []
    while len(base) + len(chosen) < n:
        open_ = [g for g in groups if groups[g] and shape_n[g[0]] < c['shape'] and kind_n[g[1]] < c['kind'] and not (value[g] and value_n >= c['value_max'])]
        if not open_: break
        g = min(open_, key=lambda g: (shape_n[g[0]], cell_n[g], kind_n[g[1]], g)); r = groups[g].pop(0)
        chosen.append(r); shape_n[g[0]] += 1; kind_n[g[1]] += 1; cell_n[g] += 1; value_n += value[g]
    return chosen


def apportion(n, weights):
    """whole shares of n in proportion to the weights, the largest remainders rounded up (ties by key)"""
    total = sum(weights.values()); raw = {k: n * w / total for k, w in weights.items()}; out = {k: int(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: (out[k] - raw[k], str(k)))[:n - sum(out.values())]: out[k] += 1
    return out


def targets(n, d_split, dims=(2, 3)):
    """entries per (shape, d): shapes by SHAPE_WEIGHT, then d inside every shape by the split (the hard part has d = 4 only)"""
    out = {}
    for shape, m in apportion(n, SHAPE_WEIGHT).items():
        for d, k in (apportion(m, D_SPLITS[d_split]) if tuple(dims) == (2, 3) else {dims[0]: m}).items(): out[(shape, d)] = k
    return out


KIND_SHARE_MAX = 0.22     # attempted share per rule kind, below the plan's 25% so that a kind that proves better than the rest
                          # (linear pieces fill most of the shape without hidden layers, proven 100% in the pilot) stays under 25% proven


def mix_caps(n): return dict(caps(n), kind=int(KIND_SHARE_MAX * n))


def select_mix(rows, n, d_split, dims=(2, 3), base=(), drop=frozenset()):
    """the large run's selection (PLAN_SET_ADD2 section 2) for a split of n entries: every (shape, d) stratum is filled to its target,
    the stratum furthest below its target first; inside a stratum the rule kinds in turn (the cell with the fewest entries), then the
    rule kind with the fewest entries overall; caps per rule kind (KIND_SHARE_MAX) and for value entries (13%). A rule kind that
    is the only argmax kind of some stratum (linear pieces in the shape without hidden layers) keeps enough of its cap for the rest of
    that stratum. Entries in base count and are not taken again; ids in drop are left out. Candidates are taken in sha256 order."""
    T = targets(n, d_split, dims); c = mix_caps(n); taken = {r['id'] for r in base} | set(drop); groups = collections.defaultdict(list)
    for r in sorted((r for r in rows if usable(r) and r['id'] not in taken and (r['meta']['shape'], r['meta']['d']) in T),
                    key=lambda r: hashlib.sha256(r['id'].encode()).hexdigest()):
        groups[(r['meta']['shape'], r['meta']['d'], r['meta']['family'])].append(r)
    value = {g: v[0]['meta']['kind'] == 'value' for g, v in groups.items()}
    kinds_of = collections.defaultdict(set)
    for g in groups:
        if not value[g]: kinds_of[g[:2]].add(g[2])
    sole = collections.defaultdict(list)                                         # strata whose only argmax rule kind is the key
    for st, ks in kinds_of.items():
        if len(ks) == 1: sole[next(iter(ks))].append(st)
    st_n, kind_n, cell_n, value_n = collections.Counter(), collections.Counter(), collections.Counter(), 0
    for r in base:
        g = (r['meta']['shape'], r['meta']['d'], r['meta']['family']); st_n[g[:2]] += 1; kind_n[g[2]] += 1; cell_n[g] += 1; value_n += r['meta']['kind'] == 'value'
    room = lambda g: kind_n[g[2]] + sum(T[st] - st_n[st] for st in sole.get(g[2], ()) if st != g[:2]) < c['kind']
    chosen = []
    while len(base) + len(chosen) < n:
        open_ = [g for g in groups if groups[g] and st_n[g[:2]] < T[g[:2]] and room(g) and not (value[g] and value_n >= c['value_max'])]
        if not open_: break
        g = min(open_, key=lambda g: (st_n[g[:2]] / T[g[:2]], cell_n[g], kind_n[g[2]], g)); r = groups[g].pop(0)
        chosen.append(r); st_n[g[:2]] += 1; kind_n[g[2]] += 1; cell_n[g] += 1; value_n += value[g]
    return chosen


def select_all(pools, targets_, base, d_split, rounds=30, fixed=None):
    """the selection of every split (select_mix); an entry of a later split (training, development, test, hard part) that nearly
    copies an entry of another split is dropped and the split selected again, until no pair is left. fixed: entries of a split that
    take part in this screen without counting towards its target (the pilot's part of the training split)"""
    fixed = fixed or {}; drop = {s: set() for s in pools}; log = []
    kept = {sp: {r['id'] for r in base.get(sp, []) + fixed.get(sp, [])} for sp in ORDER}          # never dropped from their own split
    for it in range(rounds):
        sel = {s: list(base.get(s, [])) + select_mix(pools[s], targets_[s], d_split, DIMS[s], base.get(s, []), drop[s]) for s in ORDER if s in pools}
        pairs = cross_pairs({s: sel.get(s, []) + fixed.get(s, []) for s in ORDER})
        log.append(dict(round=it, sizes={s: len(v) for s, v in sel.items()}, pairs=len(pairs)))
        if not pairs: return sel, drop, log
        for s1, i1, s2, i2, share in pairs:
            s, i = (s2, i2) if ORDER.index(s2) > ORDER.index(s1) else (s1, i1)
            assert i not in kept[s]; drop[s].add(i)
    raise SystemExit('near copies between the splits remain after %d rounds' % rounds)


def composition(rows):
    m = [r['meta'] for r in rows]
    return dict(total=len(m), shape=dict(collections.Counter(x['shape'] for x in m)), rule_kind=dict(collections.Counter(x['family'] for x in m)),
                kind=dict(collections.Counter(x['kind'] for x in m)), d=dict(collections.Counter(str(x['d']) for x in m)),
                shape_d=dict(collections.Counter(f"{x['shape']} d{x['d']}" for x in m)),
                classes=dict(collections.Counter(str(x['k']) for x in m if x['kind'] == 'argmax')))


def read_rows(files, want=None):
    """rows of checked files; with want, only the rows whose id is in it (the id is read from the start of the line first)"""
    out = {}
    for f in files:
        for line in open(f):
            if want is not None and line.startswith('{"id": "') and line[8:line.index('"', 8)] not in want: continue
            r = json.loads(line)
            if want is None or r['id'] in want: out[r['id']] = r
    return out


def select_cmd(a):
    pools = {s: list(read_rows(getattr(a, s)).values()) for s in ORDER if getattr(a, s)}
    given = json.load(open(a.base))['entries'] if a.base else {}               # a selection file (entries per split) of an earlier stage
    given = {'train': given} if isinstance(given, list) else given; byid = {s: {r['id']: r for r in v} for s, v in pools.items()}
    base = {s: [byid[s][i] for i in ids] for s, ids in given.items() if ids}
    targets_ = {s: getattr(a, 'target_' + s) for s in pools}
    fixed = {}
    if a.fixed_train:                                                         # the pilot's entries: screened against, not counted
        ids = set(json.load(open(a.fixed_manifest))['entries']); fixed = {'train': list(read_rows(a.fixed_train, ids).values())}
        assert len(fixed['train']) == len(ids), 'every fixed entry must be in the fixed files'
    sel, drop, log = select_all(pools, targets_, base, a.d_split, fixed=fixed)
    short = {s: len(v) for s, v in sel.items() if len(v) < targets_[s]}
    nvalue = {s: sum(r['meta']['kind'] == 'value' for r in v) for s, v in sel.items()}
    value_low = {s: n for s, n in nvalue.items() if n < caps(targets_[s])['value_min']}
    strata = {s: {f'{k[0]} d{k[1]}': t for k, t in targets(targets_[s], a.d_split, DIMS[s]).items()} for s in pools}
    rep = dict(d_split=a.d_split, targets=targets_, strata_targets=strata, caps={s: mix_caps(t) for s, t in targets_.items()}, base={s: len(v) for s, v in base.items()},
               fixed={s: len(v) for s, v in fixed.items()},
               entries={s: sorted(r['id'] for r in v) for s, v in sel.items()},
               dropped_as_near_copies={s: sorted(v) for s, v in drop.items()}, rounds=log, short_of_target=short, value_below_min=value_low,
               candidates={s: len(v) for s, v in pools.items()}, usable={s: sum(usable(r) for r in v) for s, v in pools.items()},
               composition={s: composition(v) for s, v in sel.items()})
    json.dump(rep, open(a.out, 'w'), indent=1)
    print(json.dumps(dict(sizes={s: len(v) for s, v in sel.items()}, value=nvalue, rounds=len(log), dropped={s: len(v) for s, v in drop.items()},
                          short_of_target=short, value_below_min=value_low)))


# ---- files ----------------------------------------------------------------------------------------------------------
def sha(path): return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def gen_versions():
    return {os.path.relpath(p, CODE): sha(p) for p in [os.path.join(CODE, 'gen', f) for f in ('make.py', 'rules.py', 'net.py')] + [os.path.join(HERE, 'gen2.py')]}


def card_of(r, split, versions, npath, ppath, cid=None):
    """the pilot's card (pilot_make.write) with the split's name"""
    gen_files = ['gen/make.py', 'gen/rules.py', 'gen/net.py'] if r['generator'] == 'gen1' else ['gen2/gen2.py', 'gen/rules.py']
    return dict(id=cid or r['id'], split=split, seed=r['meta']['seed'], generator=r['generator'], generator_version={f: versions[f] for f in gen_files},
                rule_kind=r['meta']['family'], shape=r['meta']['shape'], sizes=r['net']['sizes'], d=r['meta']['d'], kind=r['meta']['kind'],
                classes=r['meta']['k'] if r['meta']['kind'] == 'argmax' else None, clamp=r['net'].get('clamp'), training=r['meta']['training'],
                sampled_check=r['check'], program_form='loop form of list.index (equal on 100,000 points and the grid)' if r['index_form'] else 'as generated',
                index_form_program=r['index_form'], near_copy_screen='none of the published networks, T1, T3 or the held-out sets within 97% agreement',
                sha256=dict(network=sha(npath), program=sha(ppath)), proven_bound=None, proof=None)


def manifest(out, info):
    json.dump(info, open(os.path.join(out, 'MANIFEST.json'), 'w'), indent=1)
    files = sorted(os.path.relpath(os.path.join(d, f), out) for d, _, fs in os.walk(out) for f in fs if f != 'MANIFEST.sha256')
    open(os.path.join(out, 'MANIFEST.sha256'), 'w').write(''.join(f'{sha(os.path.join(out, f))}  {f}\n' for f in files))
    return hashlib.sha256(open(os.path.join(out, 'MANIFEST.sha256'), 'rb').read()).hexdigest()


def new_folder(path, subs):
    assert not os.path.exists(path) or not os.listdir(path), f'{path} must be new or empty'
    for s in subs: os.makedirs(os.path.join(path, s), exist_ok=True)


def write(a):
    sel = json.load(open(a.selection)); want = set(sel['entries'][a.split])
    for f in a.exclude: want -= set(json.load(open(f))['entries'].get(a.split, []))   # entries written before (an earlier stage)
    rows = read_rows(a.checked, want)
    assert len(rows) == len(want), f'{len(want) - len(rows)} selected entries are not in the checked files'
    versions = gen_versions(); comp = composition(list(rows.values()))
    if a.split != 'test':
        new_folder(a.out, ('networks', 'cards', 'programs'))
        for cid in sorted(rows):
            r = rows[cid]; npath = os.path.join(a.out, 'networks', cid + '.safetensors'); ppath = os.path.join(a.out, 'programs', cid + '.py')
            pilot_make.safetensors(npath, r['net']); open(ppath, 'w').write(r['entry_program'])
            json.dump(card_of(r, a.split, versions, npath, ppath), open(os.path.join(a.out, 'cards', cid + '.json'), 'w'), indent=1)
        first, second = halves(a.split)
        m = manifest(a.out, dict(split=a.split, composition=comp, entries=sorted(rows), loop_form=sum(1 for r in rows.values() if r['index_form']),
                                 seeds=dict(gen1=[first.start, first.stop - 1], gen2=[second.start, second.stop - 1])))
        print(json.dumps(dict(split=a.split, entries=len(rows), manifest_sha256=m)))
        return
    assert a.private, 'the test split needs --private'
    new_folder(a.private, ('networks', 'cards', 'programs')); new_folder(a.out, ('networks', 'cards'))
    tmp = {cid: os.path.join(a.private, 'networks', cid + '.part') for cid in rows}
    for cid, p in tmp.items(): pilot_make.safetensors(p, rows[cid]['net'])
    order = sorted(rows, key=lambda c: sha(tmp[c])); tids = {c: f'test_{k + 1:05d}' for k, c in enumerate(order)}
    for cid in order:
        r, tid = rows[cid], tids[cid]; npath = os.path.join(a.private, 'networks', tid + '.safetensors'); os.replace(tmp[cid], npath)
        ppath = os.path.join(a.private, 'programs', tid + '.py'); open(ppath, 'w').write(r['entry_program'])
        card = dict(card_of(r, 'test', versions, npath, ppath, cid=tid), internal_id=cid)
        json.dump(card, open(os.path.join(a.private, 'cards', tid + '.json'), 'w'), indent=1)
        with open(npath, 'rb') as f, open(os.path.join(a.out, 'networks', tid + '.safetensors'), 'wb') as g: g.write(f.read())
        json.dump({k: card[k] for k in PUBLIC_TEST}, open(os.path.join(a.out, 'cards', tid + '.json'), 'w'), indent=1)
    entries = [tids[c] for c in order]
    mp_ = manifest(a.private, dict(split='test', composition=comp, entries=entries, internal_ids={tids[c]: c for c in order},
                                   loop_form=sum(1 for r in rows.values() if r['index_form'])))
    m = manifest(a.out, dict(split='test', composition=comp, entries=entries,
                             note='networks and short cards only; programs and proofs are kept back, their sha256 are in the cards'))
    print(json.dumps(dict(split='test', entries=len(rows), manifest_sha256=m, private_manifest_sha256=mp_)))


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='mode', required=True)
    for name in ('gen1', 'gen2'):
        g = sp.add_parser(name); g.add_argument('--split', choices=ORDER, required=True); g.add_argument('--out', required=True); g.add_argument('--count', type=int, required=True)
        g.add_argument('--workers', type=int, default=8); g.add_argument('--secret', default=''); g.add_argument('--create-secret', action='store_true')
        if name == 'gen1': g.add_argument('--start', type=int, required=True)
        else:
            g.add_argument('--first', type=int, default=0); g.add_argument('--every', type=int, default=1); g.add_argument('--slot', type=int, default=0)
            g.add_argument('--batches', type=int, nargs='*', default=[])
            g.add_argument('--threads', type=int, default=4)
    c = sp.add_parser('check'); c.add_argument('--split', choices=ORDER, required=True); c.add_argument('--gen1', nargs='*', default=[]); c.add_argument('--gen2', nargs='*', default=[])
    c.add_argument('--out', required=True); c.add_argument('--pub-code', required=True); c.add_argument('--eval-code', required=True); c.add_argument('--bench', required=True)
    c.add_argument('--t1', required=True); c.add_argument('--heldout', nargs='+', required=True); c.add_argument('--extra', nargs='*', default=[]); c.add_argument('--workers', type=int, default=48)
    c.add_argument('--skip', nargs='*', default=[])
    s = sp.add_parser('select'); s.add_argument('--out', required=True); s.add_argument('--base', default=''); s.add_argument('--d-split', choices=list(D_SPLITS), required=True)
    s.add_argument('--fixed-train', nargs='*', default=[]); s.add_argument('--fixed-manifest', default='')
    for name in ORDER: s.add_argument('--' + name, nargs='*', default=[]); s.add_argument('--target-' + name, type=int, default=TARGET[name])
    w = sp.add_parser('write'); w.add_argument('--split', choices=ORDER, required=True); w.add_argument('--selection', required=True); w.add_argument('--checked', nargs='+', required=True)
    w.add_argument('--out', required=True); w.add_argument('--private', default=''); w.add_argument('--exclude', nargs='*', default=[])
    a = ap.parse_args()
    {'gen1': gen1, 'gen2': gen2, 'check': check, 'select': select_cmd, 'write': write}[a.mode](a)


if __name__ == '__main__':
    main()
