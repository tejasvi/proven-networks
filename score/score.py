"""Score a reader's replies on a split of the proven set with the published judge, unchanged.

Usage:
  python3 score.py SPLIT REPLIES.jsonl [--private PRIVATE_SPLIT] [--out VERDICTS.jsonl] [--workers N]
  python3 score.py SPLIT --reference [--out VERDICTS.jsonl]      (the entries' own programs as replies: all must pass)

SPLIT is a folder of the set: networks/<id>.safetensors (tensors layers.<i>.weight [out, in] and layers.<i>.bias; the
metadata holds sizes, kind, domain and, for value networks, clamp), cards/<id>.json, and for the parts that publish
them programs/<id>.py. For the test part, whose public cards hold neither the kind of rule nor the size of the
reference program, --private names the private copy whose cards hold both. (Also read, for tests of this command: a
folder of files <id>.json in the benchmark's format, or of folders <id>/ with card.json and network.json or
network.safetensors.)

REPLIES holds one JSON object per line with the entry's id ("entry", "name", "id" or "prompt_id"; an id like
"set/name/0" gives its middle part) and the reply ("reply", "answer" or "text"; the program is the last python block,
as in the published judge) or the program itself ("program"). An entry without a reply counts as failed.

Each program is judged by search() of the published check (reading.py, with the program rules and the sandbox of
reading2.py; copies in judge/, unchanged): 400,000 uniform points of the box plus the grid, more points near the line,
seed 1; an argmax program passes unless the 99.9% lower bound of its disagreement exceeds 1%, a value program unless an
error above 5% of the output range is found. Programs run only inside the sandbox (systemd-run with a dynamic user, no
network, a folder that holds numpy alone), which needs Linux with systemd and sudo. Before scoring, a known right and a
known wrong program are judged; if either comes out otherwise, nothing is scored.

The score is a curve (PLAN_SET_ADD1): the share of entries whose reply passes with a program of at most 5, 10, 20, 40
and 80 constants, the constants counted as the published rules count them; and the share that passes with at most the
size of the entry's reference program (from its card) and with at most twice it. This command gives the sampled
check's curve; the proven curve comes from the published prover, run separately. Printed with 95% Wilson intervals,
for all entries and by shape, input dimension, output kind and kind of rule; with --out, one verdict per entry,
written as it comes.
"""
import argparse, collections, concurrent.futures as cf, json, math, os, re, shutil, struct, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'judge'))
import numpy as np

SIZES = (5, 10, 20, 40, 80)
R = None


def sandbox_folder():
    """a folder that holds numpy alone, made once from the numpy this Python uses"""
    p = os.environ.get('PR_SANDBOX_PY') or os.path.join(os.path.expanduser('~'), '.cache', 'proven_set', 'sandbox_py')
    if not os.path.isdir(os.path.join(p, 'numpy')):
        src = os.path.dirname(np.__file__); os.makedirs(p, exist_ok=True)
        shutil.copytree(src, os.path.join(p, 'numpy'), symlinks=True)
        libs = os.path.join(os.path.dirname(src), 'numpy.libs')
        if os.path.isdir(libs): shutil.copytree(libs, os.path.join(p, 'numpy.libs'), symlinks=True)
    return p


def setup():
    global R
    os.environ['PR_SANDBOX_PY'] = sandbox_folder()
    import reading2
    R = reading2


# ---- entries --------------------------------------------------------------------------------------------------------
def read_safetensors(path):
    """(tensors, metadata) with numpy alone"""
    with open(path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]; head = json.loads(f.read(n)); data = f.read()
    kinds = {'F32': '<f4', 'F64': '<f8', 'F16': '<f2'}
    out = {}
    for k, v in head.items():
        if k == '__metadata__': continue
        if v['dtype'] not in kinds: raise ValueError(f'{path}: tensor {k} of type {v["dtype"]} is not supported')
        a, b = v['data_offsets']; out[k] = np.frombuffer(data[a:b], dtype=kinds[v['dtype']]).reshape(v['shape'])
    return out, head.get('__metadata__', {})


def layers_from_tensors(t):
    """[(W, b)] in layer order from tensor names layers.<i>.weight / layers.<i>.bias (or <i>.W / <i>.b)"""
    byl = collections.defaultdict(dict)
    for k, v in t.items():
        m = re.search(r'(\d+)', k)
        if not m: raise ValueError(f'tensor {k} names no layer')
        low = k.lower(); kind = 'b' if ('bias' in low or re.search(r'(^|[._])b\d*($|[._])', low)) else 'W'
        byl[int(m.group(1))][kind] = v
    return [(byl[i]['W'], byl[i]['b']) for i in sorted(byl)]


def network(desc):
    """the network as netlib.load gives it"""
    p = desc['network']
    if p.endswith('.json'): n = json.load(open(p))
    else:
        t, meta = read_safetensors(p); card = desc['card']
        jm = lambda k: json.loads(meta[k]) if isinstance(meta.get(k), str) and meta[k][:1] in '[{' else meta.get(k)
        n = dict(sizes=jm('sizes') or card['sizes'], kind=meta.get('kind') or card['kind'],
                 layers=[dict(W=np.asarray(W).tolist(), b=np.asarray(b).tolist()) for W, b in layers_from_tensors(t)])
        dom = jm('domain'); clamp = jm('clamp') or card.get('clamp')
        if dom: n['domain'] = dom
        if clamp: n['clamp'] = clamp
    n.setdefault('domain', [[-1, 1]] * n['sizes'][0])
    n['W'] = [np.array(l['W'], np.float32) for l in n['layers']]; n['b'] = [np.array(l['b'], np.float32) for l in n['layers']]
    return n


def entries(split, private=None):
    """[dict(id, network, program, card)] for every entry of the split"""
    out = []
    if os.path.isdir(os.path.join(split, 'networks')):
        for f in sorted(os.listdir(os.path.join(split, 'networks'))):
            if not (f.endswith('.safetensors') or f.endswith('.json')): continue
            i = f.rsplit('.', 1)[0]; card = {}
            for base in (split, private):
                c = os.path.join(base, 'cards', i + '.json') if base else None
                if c and os.path.exists(c): card.update(json.load(open(c)))
            prog = None
            for base in (split, private):
                pp = os.path.join(base, 'programs', i + '.py') if base else None
                if pp and os.path.exists(pp): prog = pp; break
            out.append(dict(id=i, network=os.path.join(split, 'networks', f), program=prog, card=card))
        return out
    for f in sorted(os.listdir(split)):
        p = os.path.join(split, f)
        if os.path.isfile(p) and f.endswith('.json'):
            n = json.load(open(p)); out.append(dict(id=f[:-5], network=p, program=None, card=dict(rule_kind=n.get('family'), program_text=n.get('program'))))
        elif os.path.isdir(p) and os.path.exists(os.path.join(p, 'card.json')):
            card = json.load(open(os.path.join(p, 'card.json'))); card.setdefault('rule_kind', card.get('rule')); card['program_text'] = card.get('program')
            net = os.path.join(p, 'network.json') if os.path.exists(os.path.join(p, 'network.json')) else os.path.join(p, 'network.safetensors')
            out.append(dict(id=f, network=net, program=os.path.join(p, 'program.py') if os.path.exists(os.path.join(p, 'program.py')) else None, card=card))
    return out


def reference_program(desc):
    if desc['program']: return open(desc['program']).read()
    return desc['card'].get('program_text')


def reference_size(card):
    s = card.get('sampled_check')
    if isinstance(s, dict) and isinstance(s.get('constants'), int): return s['constants']
    return card.get('reference_constants')


def reply_program(r):
    if r.get('program'): return r['program']
    t = r.get('reply') or r.get('answer') or r.get('text') or ''
    if '</think>' in t: t = t.rsplit('</think>', 1)[1]
    elif '<think>' in t: t = ''
    m = re.findall(r'```python\s*\n([\s\S]*?)```', t)
    return m[-1] if m else None


def reply_id(r):
    for k in ('entry', 'name', 'id', 'prompt_id'):
        if r.get(k):
            v = str(r[k]); parts = v.split('/')
            return parts[1] if len(parts) == 3 else v
    return None


# ---- judging --------------------------------------------------------------------------------------------------------
def judge_one(job):
    desc, src = job
    n = network(desc); card = desc['card']
    v = dict(entry=desc['id'], shape='x'.join(str(h) for h in n['sizes'][1:-1]) or 'none', d=n['sizes'][0], kind=n['kind'],
             rule=card.get('rule_kind') or 'unknown', reference_constants=reference_size(card))
    if not src: return dict(v, passed=False, verdict='invalid', detail='no program', constants=None)
    try: s = R.search(n, src)
    except Exception as e: return dict(v, passed=False, verdict='invalid', detail=f'the search stopped with an error: {e!r}'[:300], constants=None)
    return dict(v, passed=s.get('verdict') == 'not refuted', verdict=s.get('verdict'), detail=s.get('detail'), constants=s.get('constants'),
                **{k: s[k] for k in ('disagree', 'lower', 'max_error', 'lines', 'digits') if k in s})


def canary():
    W1 = np.zeros((4, 2), np.float32); W1[0, 0], W1[1, 0] = 1, -1
    W2 = np.zeros((2, 4), np.float32); W2[1, 0], W2[1, 1] = 1, -1
    n = dict(sizes=[2, 4, 2], kind='argmax', domain=[[-1, 1]] * 2, W=[W1, W2], b=[np.zeros(4, np.float32), np.zeros(2, np.float32)])
    right = R.search(n, 'def program(x):\n    return 1 if x[0] > 0 else 0\n').get('verdict')
    wrong = R.search(n, 'def program(x):\n    return 1 if x[1] > 0 else 0\n').get('verdict')
    return right == 'not refuted' and wrong == 'refuted', (right, wrong)


def wilson(k, n, z=1.959964):
    if n == 0: return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def curve(vs):
    """[(label, k, n)]: passing with at most 5, 10, 20, 40, 80 constants, at most the reference size, at most twice it"""
    n = len(vs); ok = [v for v in vs if v['passed'] and v.get('constants') is not None]
    rows = [(f'<= {s}', sum(1 for v in ok if v['constants'] <= s), n) for s in SIZES]
    withref = [v for v in vs if v.get('reference_constants') is not None]
    if len(withref) == n:
        rows += [('<= reference', sum(1 for v in ok if v['constants'] <= v['reference_constants']), n),
                 ('<= 2 x reference', sum(1 for v in ok if v['constants'] <= 2 * v['reference_constants']), n)]
    return rows


def cell(k, n):
    lo, hi = wilson(k, n); return f'{100 * k / n:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]' if n else '-'


def main():
    ap = argparse.ArgumentParser(description='score replies on a split of the proven set with the published judge')
    ap.add_argument('split'); ap.add_argument('replies', nargs='?'); ap.add_argument('--reference', action='store_true')
    ap.add_argument('--private'); ap.add_argument('--out'); ap.add_argument('--workers', type=int, default=os.cpu_count())
    a = ap.parse_args(); t0 = time.time(); setup()
    ok, got = canary()
    if not ok: sys.exit(f'the sandbox does not judge as published (a right and a wrong program gave {got}); nothing was scored')
    descs = entries(a.split, a.private); byid = {d['id']: d for d in descs}
    if a.reference: progs = {i: reference_program(d) for i, d in byid.items()}
    elif a.replies:
        progs = {}
        for l in open(a.replies):
            if l.strip():
                r = json.loads(l); i = reply_id(r)
                if i in byid and i not in progs: progs[i] = reply_program(r)
    else: ap.error('REPLIES or --reference is needed')
    res = []; fo = open(a.out, 'w') if a.out else None
    with cf.ProcessPoolExecutor(max(1, a.workers), initializer=setup) as ex:
        for v in ex.map(judge_one, [(byid[i], progs.get(i)) for i in sorted(byid)]):
            res.append(v)
            if fo: fo.write(json.dumps(v) + '\n'); fo.flush()
    if fo: fo.close()
    n = len(res); k = sum(v['passed'] for v in res); lo, hi = wilson(k, n)
    print(f'{n} entries; passing the sampled check at any size: {k} = {100 * k / max(n, 1):.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]; '
          f'{time.time() - t0:.0f} s with {a.workers} processes')
    print('score curve (sampled check; share of all entries passing with at most that many constants, 95% interval):')
    for label, kk, nn in curve(res): print(f'  {label:18s} {kk:5d} of {nn}  {cell(kk, nn)}')
    if all(v.get('reference_constants') is None for v in res): print('  (no reference sizes in the cards: give --private for the test part)')
    for key in ('shape', 'd', 'kind', 'rule'):
        g = collections.defaultdict(list)
        for v in res: g[str(v[key])].append(v)
        labels = [lab for lab, _, _ in curve(res)]
        print(f'by {key}:  ' + ' | '.join(labels))
        for q in sorted(g): print(f'  {q:10s} n={len(g[q]):4d}  ' + ' | '.join(cell(kk, nn) for _, kk, nn in curve(g[q])))
    bad = collections.Counter(v['verdict'] for v in res if not v['passed'])
    print('not passed: ' + (', '.join(f'{q} {c}' for q, c in bad.most_common()) or 'none'))


if __name__ == '__main__':
    main()
