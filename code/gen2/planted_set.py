"""The planted-region part of the proven set (PLAN_SET section 5, in the design of PLAN_ADD4 section 2 with d = 2 and 3): 1,000 planted
networks and their 1,000 twins, with planted.py and planted_make.py unchanged (imported).

    cells    --out DIR [--every N --slot S] [--workers W --threads T] [--max-seeds M]
             per cell (CELLS: 5 shapes x d 2, 3 x 4 volume bins x 3 region types x 2 class counts = 240), attempts of ATTEMPT[shape] seeds
             from the cell's block of PLANTED_SET_SEEDS in seed order (planted.run_planted_batch: the proposal's keep criteria), until
             the cell has its quota of kept planted networks with kept twins plus SPARE, or MAX_SEEDS seeds are drawn
    check    --out DIR --checked FILE ...    the published sampled check of both programs of the first kept pairs of each cell in seed
             order (quota + SPARE + CHECK_EXTRA; the loop form where the
             published translator refuses list.index) and the screen against the published networks, T1, T3 and the held-out sets
    select   --checked FILE --out FILE --cells-dir DIR --against SPLIT=DIR .. (and the check's options)
             per cell, the first pairs in seed order whose two networks pass (no refutation, no near copy); positions in the order of
             cells and seeds give the split (every tenth test, the fifth of every ten development, the rest training); a pair whose
             network nearly copies an entry of another split of the set is passed over for the next one of its cell; a cell short while
             kept pairs remain unchecked gets its next pairs checked in seed order, until quota + 2 pass or its kept pairs are used up
    write    --selection FILE --checked FILE --out DIR --private DIR
             DIR/planted_train, DIR/planted_dev, DIR/planted_test (networks and short cards only) and the full test copy in the private
             folder; cards as the set's, plus part, role, partner and, for planted networks, the region; a twin goes where its network goes

Seeds: PLANTED_SET_SEEDS = 7,400,000,000 to 7,499,999,999, a block of 20,000 per cell, disjoint from every earlier range.
"""
import argparse, collections, hashlib, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE); sys.path.insert(0, HERE)
import set_make       # noqa: E402  (pilot_make, gen2 and the set's ranges)
import planted        # noqa: E402
import planted_make   # noqa: E402
import pilot_make     # noqa: E402

gen2 = planted.gen2
PLANTED_SET_SEEDS = set_make.PLANTED_SET_SEEDS
_EARLIER = (planted._TAKEN + [planted.PLANTED_SEEDS, planted.PLANTED_HELDOUT_SEEDS] + pilot_make._TAKEN + list(set_make.SPLITS.values()))
assert all(max(r.start, PLANTED_SET_SEEDS.start) >= min(r.stop, PLANTED_SET_SEEDS.stop) for r in _EARLIER), 'the range overlaps an earlier one'
CELLS = [(shape, d, vb, t, k) for shape in planted.SHAPES for d in (2, 3) for vb in range(len(planted.VOLUME_BINS)) for t in planted.REGION_TYPES for k in (2, 4)]
QUOTA = [5 if j % 6 == 0 else 4 for j in range(len(CELLS))]           # 1,000 planted networks in all
assert len(CELLS) == 240 and sum(QUOTA) == 1000
SPARE = 2                                                               # kept pairs beyond the quota, for refutations and near copies
CELL_SEEDS, MAX_SEEDS = 20000, 1024
ATTEMPT = {'R2': 64, 'R3': 64, 'R4': 64, 'R5': 64, 'R6': 32}
SPLIT_OF = lambda pos: 'test' if pos % 10 == 0 else ('dev' if pos % 10 == 5 else 'train')
PUBLIC_TEST = set_make.PUBLIC_TEST


def cells(a):
    import multiprocessing as mp
    pool = mp.get_context('spawn').Pool(a.workers)
    import torch
    torch.set_num_threads(a.threads); dev = torch.device('cpu'); work = os.path.join(a.out, 'cells'); os.makedirs(work, exist_ok=True)
    for j in range(a.slot, len(CELLS), a.every):
        shape, d, vb, t, k = CELLS[j]; want = QUOTA[j] + SPARE; kept, offset, part = 0, 0, 0
        while kept < want and offset < a.max_seeds:
            key = f'pset_{j:03d}_{part}'; n = min(ATTEMPT[shape], a.max_seeds - offset)
            if not os.path.exists(os.path.join(work, key + '_twin.json')):
                first = PLANTED_SET_SEEDS.start + CELL_SEEDS * j + offset
                spec = dict(key=key, shape=shape, d=d, k=k, vbin=vb, rtype=t, seeds=list(range(first, first + n)))
                pa, ta, facts, lines = planted.run_planted_batch(torch, pool, spec, dev)
                planted_make.write_pair(work, key, pa, ta, dict(facts, cell=j, vbin=vb, rtype=t), lines)
            kept += json.load(open(os.path.join(work, key + '_planted.json')))['kept']; offset += n; part += 1
        print(json.dumps(dict(cell=j, shape=shape, d=d, vbin=vb, rtype=t, k=k, quota=QUOTA[j], kept=kept, seeds_used=offset)), flush=True)


def pairs_of(out):
    """[(cell, seed, planted item, twin item)] of every kept pair in the cells' shards; items as set_make.candidates gives them"""
    work = os.path.join(out, 'cells'); res = []
    for f in sorted(os.listdir(work)):
        if not f.endswith('_planted.json'): continue
        base = os.path.join(work, f[:-len('_planted.json')])
        if not json.load(open(base + '_planted.json')).get('kept'): continue      # an attempt that kept nothing has no arrays
        fp, ap, lp = gen2.read_shard(base + '_planted'); ft, at, lt = gen2.read_shard(base + '_twin')
        shape = pilot_make.SHAPE_NAME[fp['shape']] or 'none'
        rec = dict(data_size=gen2.N_TRAIN[fp['d']] * 4 // 3, steps=gen2.STEPS, batch=gen2.MINIBATCH, learning_rate=gen2.LR[fp['shape']])
        for i, (p, c) in enumerate(zip(lp, lt)):
            assert p['seed'] == c['seed']
            meta = dict(seed=p['seed'], shape=shape, d=fp['d'], kind='argmax', k=fp['k'], family=p['family'], cell=fp['cell'], vbin=fp['vbin'], rtype=fp['rtype'])
            mp_ = dict(meta, role='planted', partner=c['id'], region=dict(p['region'], volume=p['region_volume'], cls=p['region_class']),
                       training=dict(rec, agreement_with_rule_100k=p['agreement'], fidelity_in_region=p['fidelity'], check_hits_in_region=p['check_hits']))
            mt = dict(meta, role='twin', partner=p['id'], region=None, training=dict(rec, agreement_with_rule_100k=c['agreement']))
            res.append((fp['cell'], p['seed'], (p['id'], 'planted', gen2.net_dict(fp, ap, i, p['id']), p['program'], mp_),
                        (c['id'], 'planted', gen2.net_dict(ft, at, i, c['id']), c['program'], mt)))
    return res


CHECK_EXTRA = 6                                                         # pairs checked per cell beyond quota and spare


_REFS = []


def run_checks(items, a, path, mode):
    """the published sampled check and the reference screen of the given items, written to path (mode 'w' or 'a'); returns the rows"""
    if not pilot_make._PUBLISHED: pilot_make.published(a.eval_code, a.pub_code)
    import multiprocessing as mp
    with mp.get_context('fork').Pool(a.workers) as p: checked = dict(p.imap_unordered(pilot_make._check, items, chunksize=2))
    import torch, leak_check2
    if not _REFS: _REFS.append(leak_check2.Refs(torch, torch.device('cpu'), leak_check2.reference_nets(a.bench, a.t1, a.heldout, a.extra)))
    refs = _REFS[0]; out = {}
    with open(path, mode) as f:
        for cid, gen, n, prog, meta in items:
            near = refs.near(set_make.arrays_of(n, meta['seed']), n['sizes'], n['kind'])[0]
            out[cid] = dict(id=cid, generator=gen, meta=meta, net=n, near=near, **checked[cid]); f.write(json.dumps(out[cid]) + '\n')
    return out


def check(a):
    pairs, per = [], collections.Counter()
    for cell, seed, p, c in sorted(pairs_of(a.out), key=lambda x: (x[0], x[1])):     # the first pairs of each cell in seed order
        if per[cell] < QUOTA[cell] + SPARE + CHECK_EXTRA: pairs.append((cell, seed, p, c)); per[cell] += 1
    rows = run_checks([x for _, _, p, c in pairs for x in (p, c)], a, a.checked, 'w')
    c = collections.Counter((r['meta']['role'], r['check']['verdict'], bool(r['near'])) for r in rows.values())
    print(json.dumps(dict(pairs=len(pairs), role_verdict_near=[(k[0], k[1], k[2], v) for k, v in sorted(c.items())], references=dict(_REFS[0].count))))


def select(a):
    rows = set_make.read_rows([a.checked]); good = lambda i: i in rows and set_make.usable(rows[i])
    # entries of the set, by split, for the screen between splits
    import pilot_leak
    other = []
    for item in a.against:
        label, folder = item.split('=', 1)
        for f in sorted(os.listdir(os.path.join(folder, 'cards'))):
            card = json.load(open(os.path.join(folder, 'cards', f)))
            n = pilot_leak.network(os.path.join(folder, 'networks', card['id'] + '.safetensors')); other.append((card['split'], (set_make.group_of(n), set_make.answers(n))))
    kept = collections.defaultdict(list)                                       # every kept pair of the cells, in seed order
    for cell, seed, p, c in sorted(pairs_of(a.cells_dir), key=lambda x: (x[0], x[1])): kept[cell].append((seed, p, c))
    clash = collections.defaultdict(set); screened = set(); more = collections.Counter()   # candidate -> splits of the set it nearly copies
    ans = {}
    def A(i):                                                                 # a network's answers on the fixed points, computed once
        if i not in ans: ans[i] = (set_make.group_of(rows[i]['net']), set_make.answers(rows[i]['net']))
        return ans[i]
    def check_on(blocked):
        while True:
            new = [i for v in kept.values() for _, p, c in v for i in (p[0], c[0]) if good(p[0]) and good(c[0]) and i not in screened]
            items = [A(i) for i in new]
            for x, y, v in set_make.near_pairs(items, [o[1] for o in other]): clash[new[x]].add(other[y][0])
            screened.update(new); todo = []
            for j, v in kept.items():                                          # short only because the check stopped early: check on
                passing = sum(1 for _, p, c in v if good(p[0]) and good(c[0]) and not (clash[p[0]] | clash[c[0]]) and p[0] not in blocked)
                rest = [(p, c) for _, p, c in v if p[0] not in rows][:QUOTA[j] + SPARE - passing + 2]
                if passing < QUOTA[j] + SPARE and rest: todo += rest; more[j] += len(rest)
            if not todo: return
            rows.update(run_checks([x for p, c in todo for x in (p, c)], a, a.checked, 'a'))
    per_cell = collections.defaultdict(list)
    for r in rows.values():
        if r['meta']['role'] == 'planted': per_cell[r['meta']['cell']].append((r['meta']['seed'], r['id'], r['meta']['partner']))
    def assign(blocked):
        chosen, short, pos, passed_over = [], [], 0, 0
        for j in range(len(CELLS)):
            got = 0
            for seed, p, c in sorted(per_cell.get(j, [])):
                if got == QUOTA[j]: break
                if not (good(p) and good(c)) or p in blocked: continue
                split = SPLIT_OF(pos)
                if (clash[p] | clash[c]) - {split}: passed_over += 1; continue
                chosen.append(dict(cell=j, seed=seed, planted=p, twin=c, split=split)); got += 1; pos += 1
            if got < QUOTA[j]: short.append(dict(cell=j, shape=CELLS[j][0], d=CELLS[j][1], vbin=CELLS[j][2], rtype=CELLS[j][3], k=CELLS[j][4], quota=QUOTA[j], got=got))
        return chosen, short, passed_over
    order = {'train': 0, 'dev': 1, 'test': 2}; blocked = set(); rounds = []
    for it in range(30):                     # no near copy between the planted splits: the pair of the later split is passed over
        check_on(blocked); per_cell.clear()
        for r in rows.values():
            if r['meta']['role'] == 'planted': per_cell[r['meta']['cell']].append((r['meta']['seed'], r['id'], r['meta']['partner']))
        chosen, short, passed_over = assign(blocked)
        pair_of = {i: (e['planted'], e['split']) for e in chosen for i in (e['planted'], e['twin'])}
        ids = list(pair_of); flat = [A(i) for i in ids]
        inner = [(ids[x], ids[y]) for x, y, v in set_make.near_pairs(flat) if pair_of[ids[x]][1] != pair_of[ids[y]][1]]
        rounds.append(dict(round=it, pairs=len(chosen), inner_near_copies=len(inner)))
        if not inner: break
        for x, y in inner: blocked.add(max(pair_of[x], pair_of[y], key=lambda q: order[q[1]])[0])
    comp = collections.Counter(e['split'] for e in chosen)
    for e in short: e['kept_pairs'] = len(kept.get(e['cell'], [])); e['checked_pairs'] = sum(1 for _, p, c in kept.get(e['cell'], []) if p[0] in rows)
    rep = dict(pairs=chosen, shortfall=short, checked_beyond_the_limit=dict(more), passed_over_for_near_copies=passed_over, near_copies_between_planted_splits=inner,
               passed_over_between_planted_splits=sorted(blocked), rounds=rounds,
               counts=dict(comp), cells=len(CELLS), quota=sum(QUOTA), seeds=[PLANTED_SET_SEEDS.start, PLANTED_SET_SEEDS.stop - 1])
    json.dump(rep, open(a.out, 'w'), indent=1)
    print(json.dumps(dict(pairs=len(chosen), splits=dict(comp), shortfall_cells=len(short), passed_over=passed_over, inner_near_copies=len(inner))))


def card_of(r, split, versions, npath, ppath, cid=None, partner=None):
    m = r['meta']; c = set_make.card_of(r, split, versions, npath, ppath, cid)
    c.update(generator='gen2 planted', generator_version={f: versions[f] for f in ('gen2/gen2.py', 'gen2/planted.py', 'gen/rules.py')},
             part='planted', role=m['role'], partner=partner or m['partner'], region=m['region'], cell=dict(vbin=m['vbin'], region_type=m['rtype']))
    return c


def write(a):
    sel = json.load(open(a.selection)); want = {i for e in sel['pairs'] for i in (e['planted'], e['twin'])}; rows = set_make.read_rows([a.checked], want)
    assert len(rows) == len(want)
    versions = dict(set_make.gen_versions(), **{os.path.relpath(p, CODE): set_make.sha(p) for p in (os.path.join(HERE, 'planted.py'),)})
    by = collections.defaultdict(list)
    for e in sel['pairs']: by[e['split']].append(e)
    for split in ('train', 'dev'):
        out = os.path.join(a.out, f'planted_{split}'); set_make.new_folder(out, ('networks', 'cards', 'programs'))
        for e in by[split]:
            for i in (e['planted'], e['twin']):
                r = rows[i]; npath = os.path.join(out, 'networks', i + '.safetensors'); ppath = os.path.join(out, 'programs', i + '.py')
                pilot_make.safetensors(npath, r['net']); open(ppath, 'w').write(r['entry_program'])
                json.dump(card_of(r, split, versions, npath, ppath), open(os.path.join(out, 'cards', i + '.json'), 'w'), indent=1)
        ids = sorted(i for e in by[split] for i in (e['planted'], e['twin']))
        m = set_make.manifest(out, dict(part='planted', split=split, pairs=len(by[split]), entries=ids, seeds=[PLANTED_SET_SEEDS.start, PLANTED_SET_SEEDS.stop - 1],
                                        composition=composition([rows[i] for i in ids])))
        print(json.dumps(dict(split=split, entries=len(ids), manifest_sha256=m)))
    out, priv = os.path.join(a.out, 'planted_test'), a.private
    set_make.new_folder(priv, ('networks', 'cards', 'programs')); set_make.new_folder(out, ('networks', 'cards'))
    ids = [i for e in by['test'] for i in (e['planted'], e['twin'])]; tmp = {i: os.path.join(priv, 'networks', i + '.part') for i in ids}
    for i, p in tmp.items(): pilot_make.safetensors(p, rows[i]['net'])
    order = sorted(ids, key=lambda i: set_make.sha(tmp[i])); tid = {i: f'planted_test_{k + 1:05d}' for k, i in enumerate(order)}
    for i in order:
        r = rows[i]; npath = os.path.join(priv, 'networks', tid[i] + '.safetensors'); os.replace(tmp[i], npath)
        ppath = os.path.join(priv, 'programs', tid[i] + '.py'); open(ppath, 'w').write(r['entry_program'])
        card = dict(card_of(r, 'test', versions, npath, ppath, cid=tid[i], partner=tid[r['meta']['partner']]), internal_id=i)
        json.dump(card, open(os.path.join(priv, 'cards', tid[i] + '.json'), 'w'), indent=1)
        with open(npath, 'rb') as f, open(os.path.join(out, 'networks', tid[i] + '.safetensors'), 'wb') as g: g.write(f.read())
        json.dump({k: card[k] for k in PUBLIC_TEST}, open(os.path.join(out, 'cards', tid[i] + '.json'), 'w'), indent=1)
    comp = composition([rows[i] for i in order]); entries = [tid[i] for i in order]
    mp_ = set_make.manifest(priv, dict(part='planted', split='test', entries=entries, internal_ids={tid[i]: i for i in order}, composition=comp))
    m = set_make.manifest(out, dict(part='planted', split='test', entries=entries, composition=dict(total=comp['total'], shape=comp['shape'], d=comp['d']),
                                    note='networks and short cards only; whether a network is planted or a twin, its partner, its region and its program are kept back'))
    print(json.dumps(dict(split='test', entries=len(order), manifest_sha256=m, private_manifest_sha256=mp_)))


def composition(rows):
    m = [r['meta'] for r in rows]
    return dict(total=len(m), role=dict(collections.Counter(x['role'] for x in m)), shape=dict(collections.Counter(x['shape'] for x in m)),
                d=dict(collections.Counter(str(x['d']) for x in m)), volume_bin=dict(collections.Counter(str(x['vbin']) for x in m if x['role'] == 'planted')),
                region_type=dict(collections.Counter(x['rtype'] for x in m if x['role'] == 'planted')), rule_kind=dict(collections.Counter(x['family'] for x in m)),
                classes=dict(collections.Counter(str(x['k']) for x in m)))


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='mode', required=True)
    c = sp.add_parser('cells'); c.add_argument('--out', required=True); c.add_argument('--every', type=int, default=1); c.add_argument('--slot', type=int, default=0)
    c.add_argument('--workers', type=int, default=2); c.add_argument('--threads', type=int, default=4)
    c.add_argument('--max-seeds', type=int, default=MAX_SEEDS, help='seeds per cell at most; 4,096 is the stopping rule of the PLAN_ADD4 design')
    k = sp.add_parser('check'); k.add_argument('--out', required=True); k.add_argument('--checked', required=True); k.add_argument('--pub-code', required=True)
    k.add_argument('--eval-code', required=True); k.add_argument('--bench', required=True); k.add_argument('--t1', required=True); k.add_argument('--heldout', nargs='+', required=True)
    k.add_argument('--extra', nargs='*', default=[]); k.add_argument('--workers', type=int, default=48)
    s = sp.add_parser('select'); s.add_argument('--checked', required=True); s.add_argument('--out', required=True); s.add_argument('--against', nargs='*', default=[])
    s.add_argument('--cells-dir', required=True, help='the folder given to cells and check as --out'); s.add_argument('--pub-code', required=True)
    s.add_argument('--eval-code', required=True); s.add_argument('--bench', required=True); s.add_argument('--t1', required=True)
    s.add_argument('--heldout', nargs='+', required=True); s.add_argument('--extra', nargs='*', default=[]); s.add_argument('--workers', type=int, default=48)
    w = sp.add_parser('write'); w.add_argument('--selection', required=True); w.add_argument('--checked', required=True); w.add_argument('--out', required=True)
    w.add_argument('--private', required=True)
    a = ap.parse_args()
    {'cells': cells, 'check': check, 'select': select, 'write': write}[a.mode](a)


if __name__ == '__main__':
    main()
