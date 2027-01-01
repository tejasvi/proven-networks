"""Pilot of the proven set (PLAN_SET section 8): 500 candidate entries with d = 2 and 3, from both generators, unchanged.

    gen1    the first generator (code/gen, make.make_one as for T1 and T3: label source, training, refinement against the trained
            network, the stage-one sampled check), seeds GEN1_SEEDS; only smooth formulas, synthetic control policies and synthetic
            tables (smooth, policy, table, vsmooth, vpolicy) with d = 2 or 3 become candidates
    gen2    the GPU generator (code/gen2.run_batch, here on the CPU), batches of 64 seeds from GEN2_SEEDS, shapes R0 to R6 in turn,
            d = 2 or 3, value with probability 0.13; only its planted kinds (cascade, polytope, linmax, quad, vclip, vmaxmin)
    check   for every candidate: the entry's program (the loop form where the published translator refuses list.index, equal on
            100,000 points and the grid), the published sampled check (the judge's reading2 on reading, numpy-only sandbox), and
            the near-copy screen against the published networks, T1, T3 and the held-out sets (leak_check2)
    select  500 entries, least filled first: the shape with the fewest entries, then the rule kind with the fewest; at most 72 per
            shape (to keep them even) and 125 per rule kind (25%), value entries 50 to 65 (10 to 13%)
    write   data_set/pilot/: networks/<id>.safetensors, cards/<id>.json, programs/<id>.py, MANIFEST.json and MANIFEST.sha256

Seeds: the set's training range 7,000,000,000 to 7,099,999,999 (GEN1_SEEDS in its first half, GEN2_SEEDS in its second);
development 7,100,000,000 and test 7,200,000,000 are not used by the pilot.
"""
import argparse, collections, glob, hashlib, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE)
for p in (HERE, os.path.join(CODE, 'gen'), CODE, os.path.join(CODE, 'judge'), os.path.join(CODE, 'leak')): sys.path.insert(0, p)
import gen2   # noqa: E402

SET_TRAIN, SET_DEV, SET_TEST = range(7_000_000_000, 7_100_000_000), range(7_100_000_000, 7_200_000_000), range(7_200_000_000, 7_300_000_000)
GEN1_SEEDS, GEN2_SEEDS = range(7_000_000_000, 7_050_000_000), range(7_050_000_000, 7_100_000_000)
_TAKEN = gen2.EARLIER_SEEDS + [gen2.TRAIN2_SEEDS, gen2.HELDOUT2_SEEDS, range(5_100_000_000, 5_201_000_000), range(5_300_000_000, 5_310_000_000),
                               range(6_000_000_000, 6_001_000_000), range(6_100_000_000, 6_200_000_000)]
assert all(max(r.start, SET_TRAIN.start) >= min(r.stop, SET_TEST.stop) for r in _TAKEN)
GEN1_KINDS = {'smooth', 'policy', 'table', 'vsmooth', 'vpolicy'}
GEN2_KINDS = {'cascade', 'polytope', 'linmax', 'quad', 'vclip', 'vmaxmin'}
SHAPE_NAME = {'R0': '', 'R1': '4', 'R2': '8', 'R3': '16', 'R4': '32x32', 'R5': '24x24x24', 'R6': '100x100'}
N_PILOT, SHAPE_CAP, KIND_CAP, VALUE_MIN, VALUE_MAX = 500, 72, 125, 50, 65    # value entries: 13%, inside 10 to 15%
GEN2_BATCH, GEN2_VALUE_P = 64, 0.13


# ---- generation -----------------------------------------------------------------------------------------------------
def gen1(a):
    import make
    os.makedirs(a.out, exist_ok=True); seeds = [GEN1_SEEDS[i] for i in range(a.start, a.start + a.count)]
    jobs = [('set_train', seeds[i:i + 3], a.out, True) for i in range(0, len(seeds), 3)]
    import multiprocessing as mp
    with mp.get_context('fork').Pool(a.workers, maxtasksperchild=4) as p:
        for _ in p.imap_unordered(make.worker, jobs): pass


def gen2_spec(i):
    rng = np.random.default_rng([i, 91]); shape = list(SHAPE_NAME)[i % 7]; d = int(rng.choice([2, 3], p=[0.55, 0.45]))
    kind = 'value' if rng.random() < GEN2_VALUE_P else 'argmax'; k = 1 if kind == 'value' else int(rng.choice(gen2.CLASS_K, p=gen2.class_p(shape)))
    first = GEN2_SEEDS.start + GEN2_BATCH * i; assert first + GEN2_BATCH <= GEN2_SEEDS.stop
    return dict(key=f'pilot2_{i:05d}', shape=shape, d=d, kind=kind, k=k, seeds=list(range(first, first + GEN2_BATCH)))


def gen2_run(a):
    import multiprocessing as mp
    pool = mp.get_context('spawn').Pool(a.workers)
    import torch
    torch.set_num_threads(a.threads); dev = torch.device('cpu')
    for i in range(a.first + a.slot, a.first + a.count, a.every):
        spec = gen2_spec(i)
        if os.path.exists(os.path.join(a.out, spec['key'] + '.json')): continue
        arrays, facts, lines = gen2.run_batch(torch, pool, spec, dev, n_jobs=4); gen2.write_shard(a.out, arrays, facts, lines)
        print(json.dumps({x: facts.get(x) for x in ('key', 'shape', 'd', 'kind', 'k', 'planted', 'kept')}), flush=True)


# ---- candidates -----------------------------------------------------------------------------------------------------
def candidates(g1dir, g2dir):
    """[(id, generator, network dict, program, record)] for d = 2 and 3 and the kinds of each generator"""
    import make, fmt
    out = []
    for f in sorted(glob.glob(os.path.join(g1dir, 'set_train_*.jsonl'))):
        for line in open(f):
            r = json.loads(line)
            if not r.get('kept') or r['d'] not in (2, 3) or r['family'] not in GEN1_KINDS: continue
            n = r['net']; steps_per_epoch = -(-make.N_TRAIN[r['d']] // 256)
            rec = dict(data_size=make.N_TRAIN[r['d']], epochs=r.get('epochs'), steps=(r.get('epochs') or 0) * steps_per_epoch, batch=256,
                       train_accuracy=r.get('train_accuracy'), heldout_max_error=r.get('heldout_max_error'), refine_score=r.get('refine_score'))
            out.append((f"g1_{r['seed']}", 'gen1', n, r['program'], dict(seed=r['seed'], shape=r['shape'], d=r['d'], kind=r['kind'], k=r['k'], family=r['family'], training=rec)))
    for f in sorted(glob.glob(os.path.join(g2dir, 'pilot2_*.json'))):
        base = f[:-5]; facts, arrays, lines = gen2.read_shard(base)
        for j, l in enumerate(lines):
            if l['family'] not in GEN2_KINDS or facts['d'] not in (2, 3): continue
            n = gen2.net_dict(facts, arrays, j, f"g2_{l['seed']}")
            rec = dict(data_size=gen2.N_TRAIN[facts['d']], steps=gen2.STEPS, batch=gen2.MINIBATCH, learning_rate=gen2.LR[facts['shape']],
                       agreement_with_rule_100k=l['score'] if facts['kind'] == 'argmax' else None, max_error_vs_rule_100k=l['score'] if facts['kind'] == 'value' else None)
            shape = SHAPE_NAME[facts['shape']] or 'none'
            out.append((f"g2_{l['seed']}", 'gen2', n, l['program'], dict(seed=l['seed'], shape=shape, d=facts['d'], kind=facts['kind'], k=facts['k'], family=l['family'], training=rec)))
    return out


_PUBLISHED = {}


def published(eval_code, pub_code):
    """the published stage-two check (reading2 of the evaluation folder with its own reading module) and the loop-form rewrite;
    the generators import shortened copies under the same module names, so those are dropped from the module table first"""
    for m in ('reading', 'reading2'): sys.modules.pop(m, None)
    sys.path.insert(0, pub_code); sys.path.insert(0, eval_code)
    import reading2, rewrite_index
    assert os.path.samefile(os.path.dirname(reading2.__file__), eval_code) and os.path.samefile(os.path.dirname(sys.modules['reading'].__file__), eval_code)
    assert sys.modules['reading'].check_rules is reading2.check_rules2 and os.environ.get('PR_SANDBOX_PY') == reading2.PYBIND
    _PUBLISHED.update(search=reading2.search, rewrite=rewrite_index)


def _check(item):
    """entry program (loop form if needed), equivalence, the published sampled check"""
    cid, gen, n, prog, meta = item; rewrite_index = _PUBLISHED['rewrite']
    loop = rewrite_index.rewrite(prog); equal = None
    if loop is not None: equal, npts = rewrite_index.equivalent(prog, loop, n['sizes'][0])
    entry = loop if loop is not None else prog
    m = dict(n); m['W'] = [np.array(l['W'], np.float32) for l in n['layers']]; m['b'] = [np.array(l['b'], np.float32) for l in n['layers']]
    s = _PUBLISHED['search'](m, entry)
    chk = {k: s[k] for k in ('verdict', 'disagree', 'points', 'lower', 'max_error', 'tolerance', 'share_above', 'lines', 'constants', 'nodes', 'digits', 'detail') if k in s}
    return cid, dict(entry_program=entry, index_form=prog if loop is not None else None, loop_equal=equal, check=chk)


def check(a):
    items = candidates(a.gen1, a.gen2); published(a.eval_code, a.pub_code)
    if a.limit: items = items[:a.limit]
    import multiprocessing as mp
    with mp.get_context('fork').Pool(a.workers) as p: checked = dict(p.imap_unordered(_check, items, chunksize=2))
    import torch, leak_check2
    refs = leak_check2.Refs(torch, torch.device('cpu'), leak_check2.reference_nets(a.bench, a.t1, a.heldout, a.extra))
    near = {}
    for cid, gen, n, prog, meta in items:
        arrays = {f'W{i}': np.array([l['W']], np.float32) for i, l in enumerate(n['layers'])}; arrays.update({f'b{i}': np.array([l['b']], np.float32) for i, l in enumerate(n['layers'])})
        arrays['seed'] = np.array([meta['seed']]); near[cid] = refs.near(arrays, n['sizes'], n['kind'])[0]
    with open(a.out, 'w') as f:
        for cid, gen, n, prog, meta in items:
            f.write(json.dumps(dict(id=cid, generator=gen, meta=meta, net=n, near=near[cid], **checked[cid])) + '\n')
    c = collections.Counter((json.loads(l)['check']['verdict'], bool(json.loads(l)['near'])) for l in open(a.out))
    print(json.dumps(dict(candidates=len(items), verdict_and_near=[(k[0], k[1], v) for k, v in c.items()], references=dict(refs.count))))


# ---- selection and files --------------------------------------------------------------------------------------------
def select(rows):
    """least filled first: each step takes the next entry (in sha256 order of its id) of the (shape, rule kind) cell whose shape has
    the fewest entries so far, then the cell with the fewest entries within that shape (the rule kinds of a shape in turn), then the
    rule kind with the fewest entries overall; caps per shape, per rule kind and for value entries"""
    ok = [r for r in rows if r['check']['verdict'] == 'not refuted' and not r['near'] and r['loop_equal'] is not False]
    groups = collections.defaultdict(list)
    for r in sorted(ok, key=lambda r: hashlib.sha256(r['id'].encode()).hexdigest()): groups[(r['meta']['shape'], r['meta']['family'])].append(r)
    value = {g: v[0]['meta']['kind'] == 'value' for g, v in groups.items()}
    chosen, shape_n, kind_n, cell_n, value_n = [], collections.Counter(), collections.Counter(), collections.Counter(), 0
    while len(chosen) < N_PILOT:
        open_ = [g for g in groups if groups[g] and shape_n[g[0]] < SHAPE_CAP and kind_n[g[1]] < KIND_CAP and not (value[g] and value_n >= VALUE_MAX)]
        if not open_: break
        g = min(open_, key=lambda g: (shape_n[g[0]], cell_n[g], kind_n[g[1]], g)); r = groups[g].pop(0)
        chosen.append(r); shape_n[g[0]] += 1; kind_n[g[1]] += 1; cell_n[g] += 1; value_n += value[g]
    return chosen


def safetensors(path, n):
    """the network as safetensors (layers.<i>.weight [out, in], layers.<i>.bias [out], float32, little endian)"""
    header, blobs, off = {}, [], 0
    for i, l in enumerate(n['layers']):
        for name, arr in ((f'layers.{i}.weight', np.array(l['W'], '<f4')), (f'layers.{i}.bias', np.array(l['b'], '<f4'))):
            b = np.ascontiguousarray(arr).tobytes(); header[name] = dict(dtype='F32', shape=list(arr.shape), data_offsets=[off, off + len(b)]); off += len(b); blobs.append(b)
    meta = dict(sizes=json.dumps(n['sizes']), kind=n['kind'], domain=json.dumps(n['domain']))
    if 'clamp' in n: meta['clamp'] = json.dumps(n['clamp'])
    header['__metadata__'] = meta; h = json.dumps(header, separators=(',', ':')).encode(); h += b' ' * ((8 - len(h) % 8) % 8)
    with open(path, 'wb') as f:
        f.write(len(h).to_bytes(8, 'little')); f.write(h)
        for b in blobs: f.write(b)


def sha(path): return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def write(a):
    assert not os.path.exists(a.out) or not os.listdir(a.out), 'the output folder must be new or empty'
    rows = [json.loads(l) for l in open(a.checked)]; chosen = select(rows)
    value_n = sum(r['meta']['kind'] == 'value' for r in chosen); assert len(chosen) == N_PILOT and VALUE_MIN <= value_n <= VALUE_MAX, (len(chosen), value_n)
    for sub in ('networks', 'cards', 'programs'): os.makedirs(os.path.join(a.out, sub), exist_ok=True)
    versions = {os.path.relpath(p, CODE): sha(p) for p in [os.path.join(CODE, 'gen', f) for f in ('make.py', 'rules.py', 'net.py')] + [os.path.join(HERE, 'gen2.py'), os.path.join(HERE, 'pilot_make.py')]}
    entries = []
    for r in sorted(chosen, key=lambda r: r['id']):
        cid = r['id']; npath = os.path.join(a.out, 'networks', cid + '.safetensors'); ppath = os.path.join(a.out, 'programs', cid + '.py')
        safetensors(npath, r['net']); open(ppath, 'w').write(r['entry_program'])
        gen_files = ['gen/make.py', 'gen/rules.py', 'gen/net.py'] if r['generator'] == 'gen1' else ['gen2/gen2.py', 'gen/rules.py']
        card = dict(id=cid, split='train', seed=r['meta']['seed'], generator=r['generator'], generator_version={f: versions[f] for f in gen_files},
                    rule_kind=r['meta']['family'], shape=r['meta']['shape'], sizes=r['net']['sizes'], d=r['meta']['d'], kind=r['meta']['kind'],
                    classes=r['meta']['k'] if r['meta']['kind'] == 'argmax' else None, clamp=r['net'].get('clamp'), training=r['meta']['training'],
                    sampled_check=r['check'], program_form='loop form of list.index (equal on 100,000 points and the grid)' if r['index_form'] else 'as generated',
                    index_form_program=r['index_form'], near_copy_screen='none of the published networks, T1, T3 or the held-out sets within 97% agreement',
                    sha256=dict(network=sha(npath), program=sha(ppath)), proven_bound=None, proof=None)
        json.dump(card, open(os.path.join(a.out, 'cards', cid + '.json'), 'w'), indent=1); entries.append(card)
    comp = dict(total=len(entries), shape=dict(collections.Counter(e['shape'] for e in entries)), rule_kind=dict(collections.Counter(e['rule_kind'] for e in entries)),
                generator=dict(collections.Counter(e['generator'] for e in entries)), kind=dict(collections.Counter(e['kind'] for e in entries)),
                d=dict(collections.Counter(str(e['d']) for e in entries)), classes=dict(collections.Counter(str(e['classes']) for e in entries)),
                loop_form=sum(1 for e in entries if e['index_form_program']))
    json.dump(dict(composition=comp, candidates=len(rows), entries=[e['id'] for e in entries], seeds=dict(train=[SET_TRAIN.start, SET_TRAIN.stop - 1],
              gen1=[GEN1_SEEDS.start, GEN1_SEEDS.stop - 1], gen2=[GEN2_SEEDS.start, GEN2_SEEDS.stop - 1], dev=[SET_DEV.start, SET_DEV.stop - 1], test=[SET_TEST.start, SET_TEST.stop - 1])),
              open(os.path.join(a.out, 'MANIFEST.json'), 'w'), indent=1)
    files = sorted(os.path.relpath(os.path.join(d, f), a.out) for d, _, fs in os.walk(a.out) for f in fs if f != 'MANIFEST.sha256')
    open(os.path.join(a.out, 'MANIFEST.sha256'), 'w').write(''.join(f'{sha(os.path.join(a.out, f))}  {f}\n' for f in files))
    print(json.dumps(comp))


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='mode', required=True)
    g = sp.add_parser('gen1'); g.add_argument('--out', required=True); g.add_argument('--start', type=int, default=0); g.add_argument('--count', type=int, required=True); g.add_argument('--workers', type=int, default=8)
    h = sp.add_parser('gen2'); h.add_argument('--out', required=True); h.add_argument('--first', type=int, default=0); h.add_argument('--count', type=int, required=True)
    h.add_argument('--every', type=int, default=1); h.add_argument('--slot', type=int, default=0); h.add_argument('--workers', type=int, default=4); h.add_argument('--threads', type=int, default=4)
    c = sp.add_parser('check'); c.add_argument('--gen1', required=True); c.add_argument('--gen2', required=True); c.add_argument('--out', required=True)
    c.add_argument('--pub-code', required=True); c.add_argument('--eval-code', required=True); c.add_argument('--bench', required=True); c.add_argument('--t1', required=True)
    c.add_argument('--heldout', nargs='+', required=True); c.add_argument('--extra', nargs='*', default=[]); c.add_argument('--workers', type=int, default=48); c.add_argument('--limit', type=int, default=0)
    w = sp.add_parser('write'); w.add_argument('--checked', required=True); w.add_argument('--out', required=True)
    a = ap.parse_args()
    {'gen1': gen1, 'gen2': gen2_run, 'check': check, 'write': write}[a.mode](a)


if __name__ == '__main__':
    main()
